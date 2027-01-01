//! OpenAI-compatible HTTP server: /v1/models, /v1/chat/completions, /health, /metrics; and
//! the Anthropic Messages API (/v1/messages, /v1/messages/count_tokens) on the same pipeline (anthropic.rs).
//!
//! Requests are rendered with the publisher's chat encoding the way the kit's SGLang does it (tools
//! hosted on a leading system message, effort tiers from chat_template_kwargs or reasoning_effort),
//! matched to a session for prefix reuse, sent to rank 0, and the streamed ids are decoded, checked
//! for stop strings and loops, and parsed into reasoning, content and tool calls.

use crate::encoding::{
    api_tool_name, encode_messages_prompt, ControlMarker, Delta, EncodeOptions, EncodedPrompt, Encoding, StreamParser,
    ThinkingMode, DSML, EOS, THINK_END,
};
use crate::engine::{EngineClient, Event as EngineEvent};
use crate::gate::{Gate, Pass, Refused, RETRY_AFTER_S};
use crate::guard::{LoopGuard, StopMatcher, LINE_WINDOW_TOKENS};
use crate::protocol::{DoneReason, Submit, FLAG_EXACT, FLAG_IMAGES, FLAG_KEEP, FLAG_LOGPROBS, FLAG_PROMPT_LOGPROBS, FLAG_SEED};
use crate::pyjson::truthy;
use crate::session::SessionTable;
use crate::tokenizer::{StreamDecoder, Tokenizer};
use axum::body::Bytes;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::Router;
use serde_json::{json, Map, Value};
use std::convert::Infallible;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::mpsc;

#[derive(Clone, Debug)]
pub struct ServerConfig {
    pub model_name: String,
    pub api_key: Option<String>,
    /// Default and cap for max_tokens (the kit's DSV41_MAX_NEW_TOKENS).
    pub max_tokens_cap: u32,
    /// Copy drafts (`--prediction`): pass a request's `prediction` text to the engine as token ids (drafts
    /// only: the engine verifies every token, so the reply is the same with or without it). Off: the
    /// field is ignored, as it always was.
    pub prediction: bool,
    /// The most prediction tokens sent (`--prediction-max`); a longer one is cut there.
    pub prediction_max: usize,
    /// Reasoning effort budget when the request names none.
    pub default_effort: i64,
    /// The chat encoding: the weights' own encoding.py (V4.1, or 1017's).
    pub encoding: Encoding,
    pub default_thinking: bool,
    pub default_temperature: f32,
    pub default_top_p: f32,
    pub loop_guard: Option<LoopGuard>,
    /// Reserve at least this many output tokens for the final answer/tool-call when max_tokens >= 4096
    /// by pivoting once cleanly to `</think>\n` if the model is still inside `<think>`.
    pub thinking_reserve_min: u32,
    // W41_RESERVE_TOOLS_CFG: higher minimum reserve for tool-calling requests (e.g. 4096 at 16K cap)
    pub thinking_reserve_tools_min: u32,
    pub tokenize_threads: usize,
    /// Write each request, its prompt and its ids here, and at its end the output's ids (debugging and
    /// bench traces; holds conversation text).
    pub dump_dir: Option<std::path::PathBuf>,
    /// How long a request waits while the engine is down (the ring lent, or a restart) before it is
    /// answered 503 with Retry-After.
    pub hold: Duration,
    /// vision: the image encoder's address (host:port); None: image input is refused as before
    pub vision_addr: Option<String>,
    /// vision: the most rows (image tokens) the images of one request may take together
    /// (--max-image-rows); memory on rank 0's box follows rows, not the number of images
    pub max_image_rows: usize,
    /// The largest request body taken, in bytes (--max-body-mb); a larger one is answered 413.
    pub max_body_bytes: usize,
    /// vision: the most rows the image requests being answered may take together
    /// (--max-image-rows-in-flight); a request that does not fit is answered 429 with Retry-After
    pub max_image_rows_in_flight: usize,
    /// Maximum sessions tracked in the frontend prefix-reuse table (--table-sessions).
    pub table_max_sessions: usize,
    /// Maximum aggregate token IDs held across the frontend prefix-reuse table (--table-tokens).
    pub table_max_tokens: usize,
}

/// The default body limit: 64 MiB, which holds a 1M-token prompt several times over. Image and video
/// requests may need more (--max-body-mb); see docs/vision.md for what a large body costs in memory.
pub const DEFAULT_MAX_BODY_BYTES: usize = 64 << 20;

/// Scrapes read completed-request counters together so their deltas cover the same requests.
#[derive(Clone, Copy, Default)]
struct CompletionMetrics {
    prompt_tokens: u64,
    cached_tokens: u64,
    ttft: Duration,
    prefill: Duration,
    /// engine time between receiving the submit and starting it (`Done.queue_us`): waiting for a slot
    queue: Duration,
    /// engine time from the first token to the end (`Done.decode_us`)
    decode: Duration,
    count: u64,
}

/// A request's share of the `context_tokens` gauge: its prompt, plus each token the engine sends,
/// held from the start until DONE or until the request is dropped, whichever comes first.
struct ContextShare {
    gauge: Arc<AtomicU64>,
    held: u64,
}

impl ContextShare {
    fn new(gauge: &Arc<AtomicU64>, prompt: usize) -> ContextShare {
        gauge.fetch_add(prompt as u64, Ordering::Relaxed);
        ContextShare { gauge: gauge.clone(), held: prompt as u64 }
    }

    fn grow(&mut self, n: usize) {
        self.gauge.fetch_add(n as u64, Ordering::Relaxed);
        self.held += n as u64;
    }
}

impl Drop for ContextShare {
    fn drop(&mut self) {
        self.gauge.fetch_sub(self.held, Ordering::Relaxed);
    }
}

pub struct App {
    pub cfg: ServerConfig,
    pub tok: Arc<Tokenizer>,
    pub engine: EngineClient,
    pub gate: Arc<Gate>,
    pub pressure: crate::pressure::PressureMonitor,
    /// vision: the rows held by the image requests in flight (text requests never touch it)
    pub image_rows: Arc<crate::vision::RowsInFlight>,
    /// Anthropic route: the arguments of the tool calls answered, as the model wrote them (anthropic.rs)
    pub tool_memory: crate::anthropic::ToolMemory,
    sessions: Mutex<SessionTable>,
    think_end_id: Option<u32>,
    eos_id: Option<u32>,
    dsml_id: Option<u32>,
    counter: AtomicU64,
    completion_metrics: Mutex<CompletionMetrics>,
    /// prompt plus tokens so far, summed over the requests in flight (see `ContextShare`)
    context_tokens: Arc<AtomicU64>,
}

impl App {
    pub fn new(cfg: ServerConfig, tok: Arc<Tokenizer>, engine: EngineClient) -> Arc<App> {
        let think_end_id = tok.token_id(THINK_END);
        let eos_id = tok.token_id(EOS);
        let dsml_id = tok.token_id(DSML);
        let gate = Gate::new(cfg.hold);
        let image_rows = crate::vision::RowsInFlight::new(cfg.max_image_rows_in_flight);
        let max_sessions = cfg.table_max_sessions.max(1);
        let max_tokens = cfg.table_max_tokens.max(1);
        let pressure_on = std::env::var("DSGB10_MEMORY_GUARD").map(|v| v != "0").unwrap_or(true);
        Arc::new(App {
            cfg,
            tok,
            engine,
            gate,
            pressure: crate::pressure::PressureMonitor::new(pressure_on),
            image_rows,
            tool_memory: crate::anthropic::ToolMemory::new(16384, 64 << 20),
            sessions: Mutex::new(SessionTable::new(max_sessions, max_tokens)),
            think_end_id,
            eos_id,
            dsml_id,
            counter: AtomicU64::new(0),
            completion_metrics: Mutex::default(),
            context_tokens: Arc::default(),
        })
    }

    /// The session table an earlier run saved (session.rs `load`), for the next turns of its
    /// conversations: what happened, for the log.
    pub fn load_sessions(&self, path: &std::path::Path, max_age_s: u64) -> String {
        match self.sessions.lock().unwrap().load(path, &self.tok, max_age_s) {
            Ok(n) => format!("session table: {n} sessions from {}", path.display()),
            Err(e) if e.is_empty() => format!("session table: none saved at {}", path.display()),
            Err(e) => format!("session table: none taken ({e})"),
        }
    }

    /// The session table for the next start (session.rs `save`): what happened, for the log.
    pub fn save_sessions(&self, path: &std::path::Path, max_age_s: u64) -> String {
        match self.sessions.lock().unwrap().save(path, max_age_s) {
            Ok(n) => format!("session table: {n} sessions saved to {}", path.display()),
            Err(e) => format!("session table: NOT saved: {e}"),
        }
    }

    pub(crate) fn random_hex(&self, n: usize) -> String {
        // splitmix64 over time and a counter: ids only need to be unique
        let mut x = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos() as u64
            ^ self.counter.fetch_add(1, Ordering::Relaxed).wrapping_mul(0x9E3779B97F4A7C15);
        let mut s = String::new();
        while s.len() < n {
            x = x.wrapping_add(0x9E3779B97F4A7C15);
            let mut z = x;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
            z ^= z >> 31;
            s.push_str(&format!("{z:016x}"));
        }
        s.truncate(n);
        s
    }
}

pub fn router(app: Arc<App>) -> Router {
    let max_body = app.cfg.max_body_bytes;
    let routes = Router::new()
        .route("/health", get(health))
        .route("/metrics", get(metrics))
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(chat))
        .route("/v1/completions", post(completions))
        .route("/tokenize", post(tokenize))
        .route("/v1/tokenize", post(tokenize))
        .route("/detokenize", post(detokenize))
        .route("/v1/detokenize", post(detokenize))
        .route("/v1/messages", post(crate::anthropic::messages))
        .route("/v1/messages/count_tokens", post(crate::anthropic::count_tokens));
    body_limit(routes, max_body).with_state(app)
}

/// Bodies over `max` bytes are answered 413 before a handler runs.
fn body_limit<S: Clone + Send + Sync + 'static>(routes: Router<S>, max: usize) -> Router<S> {
    routes.layer(axum::extract::DefaultBodyLimit::max(max))
}

fn now_secs() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs()
}

fn error(status: StatusCode, kind: &str, msg: impl Into<String>) -> Response {
    ApiError::new(status, kind, msg).response()
}

/// The API a request came in through, which its answer and its errors are written in.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Flavor {
    OpenAi,
    Anthropic,
}

/// A request's failure: its status, error type and message, and for a refusal that may pass later
/// the Retry-After. The answer, or once a stream has started (a stream that waited at the gate), its
/// error event.
pub(crate) struct ApiError {
    pub(crate) status: StatusCode,
    pub(crate) kind: String,
    pub(crate) message: String,
    pub(crate) retry_after: Option<u64>,
}

impl ApiError {
    pub(crate) fn new(status: StatusCode, kind: &str, message: impl Into<String>) -> Self {
        ApiError { status, kind: kind.to_string(), message: message.into(), retry_after: None }
    }
    pub(crate) fn bad_request(message: impl Into<String>) -> Self {
        Self::new(StatusCode::BAD_REQUEST, "invalid_request_error", message)
    }
    pub(crate) fn json(&self) -> Value {
        json!({"error": {"message": self.message, "type": self.kind, "param": null, "code": self.status.as_u16()}})
    }
    /// The Anthropic error body: its error types follow the status, as Anthropic's own do.
    pub(crate) fn anthropic_json(&self) -> Value {
        let kind = match self.status.as_u16() {
            400 => "invalid_request_error",
            401 => "authentication_error",
            403 => "permission_error",
            404 => "not_found_error",
            413 => "request_too_large",
            429 => "rate_limit_error",
            503 | 529 => "overloaded_error",
            _ => "api_error",
        };
        json!({"type": "error", "error": {"type": kind, "message": self.message}})
    }
    pub(crate) fn response_as(&self, flavor: Flavor) -> Response {
        let body = match flavor {
            Flavor::OpenAi => self.json(),
            Flavor::Anthropic => self.anthropic_json(),
        };
        let mut resp = (self.status, [("content-type", "application/json")], body.to_string()).into_response();
        if let Some(s) = self.retry_after {
            resp.headers_mut().insert("retry-after", s.into());
        }
        resp
    }
    fn response(&self) -> Response {
        self.response_as(Flavor::OpenAi)
    }
}

/// Refused at the gate: 503, with Retry-After as an answer.
fn refused(r: Refused) -> ApiError {
    let msg = match r {
        Refused::Held(t) => format!("the engine has been down for the {} s this request waited (the ring is lent to a development job, or the engine restarts); try again later", t.as_secs()),
        Refused::Closing => "the server is shutting down".into(),
    };
    ApiError { retry_after: Some(RETRY_AFTER_S), ..ApiError::new(StatusCode::SERVICE_UNAVAILABLE, "server_error", msg) }
}

/// What a request refused for the image rows in flight is told to wait before it tries again: image
/// requests take seconds (about half a second per full-size image to encode, then the prefill).
const IMAGE_RETRY_AFTER_S: u64 = 5;

/// The limit on image work in flight (--max-image-rows-in-flight). The cap on one request's rows
/// (--max-image-rows) bounds one request; several at once multiply it, on a box where running out of
/// memory hangs rank 0. So a request with images takes its share of a budget of rows before anything
/// is done for it (before the encoder, the read of the rows and the engine), and gives it back when
/// it ends: answered, failed or abandoned by its client. What it will take is not known until the
/// encoder has answered, so it first holds the most its images can take (1100 rows each, at most the
/// request cap), and from the encoder's answer on what they do take. A clip's frames are image parts
/// by the time a request gets here (video.rs), so they are counted like any other image; the decoding
/// before that is one clip at a time in the encoder.
///
/// A request that does not fit is refused at once: 429 with Retry-After. It is not queued, because a
/// waiting request is its body held in memory (megabytes of inline images each) for as long as the
/// ones ahead of it take, and that queue would need a bound and a time limit of its own; the clients'
/// SDKs retry a 429 after Retry-After by themselves. A text request has no images and is never
/// counted, delayed or refused here.
#[cfg(test)]
pub(crate) fn hold_image_rows(cfg: &ServerConfig, budget: &Arc<crate::vision::RowsInFlight>, p: &mut Prepared) -> Result<(), Response> {
    hold_image_rows_or(cfg, budget, p).map_err(|e| e.response())
}

/// hold_image_rows, its refusal still to be written in the request's API.
pub(crate) fn hold_image_rows_or(cfg: &ServerConfig, budget: &Arc<crate::vision::RowsInFlight>, p: &mut Prepared) -> Result<(), ApiError> {
    if p.images.is_empty() {
        return Ok(());
    }
    let rows = crate::vision::rows_estimate(p.images.len(), cfg.max_image_rows);
    match budget.reserve(rows) {
        Ok(held) => {
            p.rows_held = Some(held);
            Ok(())
        }
        Err(in_flight) => {
            eprintln!("image rows in flight: {in_flight} of {}; a request with {} images and video frames (up to {rows} rows) is answered 429", budget.max(), p.images.len());
            let msg = format!(
                "too much image work in flight: the image requests being answered hold {in_flight} of {} image tokens (--max-image-rows-in-flight) and this request's {} images and video frames may take up to {rows}; try again in a few seconds",
                budget.max(),
                p.images.len()
            );
            Err(ApiError { retry_after: Some(IMAGE_RETRY_AFTER_S), ..ApiError::new(StatusCode::TOO_MANY_REQUESTS, "rate_limit_error", msg) })
        }
    }
}

/// A stream that waits for the engine carries an SSE comment this often, so that a client's idle
/// timeout sees bytes (and so does a long prefill's wait for its first token).
pub(crate) const KEEP_ALIVE: Duration = Duration::from_secs(5);

fn bad_request(msg: impl Into<String>) -> Response {
    error(StatusCode::BAD_REQUEST, "invalid_request_error", msg)
}

/// The key in `Authorization: Bearer` (OpenAI clients, and Anthropic ones given an auth token) or in
/// `x-api-key` (Anthropic clients given an API key); either one that matches will do.
pub(crate) fn check_auth(app: &App, headers: &HeaderMap) -> Result<(), ApiError> {
    let Some(key) = &app.cfg.api_key else { return Ok(()) };
    let bearer = headers
        .get("authorization")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer ").or_else(|| v.strip_prefix("bearer ")))
        .map(str::trim);
    let x_api_key = headers.get("x-api-key").and_then(|v| v.to_str().ok()).map(str::trim);
    // constant-time comparison
    let matches = |got: &str| got.len() == key.len() && got.bytes().zip(key.bytes()).fold(0u8, |acc, (a, b)| acc | (a ^ b)) == 0;
    if [bearer, x_api_key].into_iter().flatten().any(matches) {
        Ok(())
    } else {
        Err(ApiError::new(StatusCode::UNAUTHORIZED, "authentication_error", "invalid API key"))
    }
}

async fn health(State(app): State<Arc<App>>) -> Response {
    if app.gate.held() {
        let msg = format!("the ring is lent to a development job: requests wait up to {} s\n", app.gate.hold_limit().as_secs());
        (StatusCode::SERVICE_UNAVAILABLE, msg).into_response()
    } else if app.engine.info().is_some() {
        (StatusCode::OK, "ok\n").into_response()
    } else {
        (StatusCode::SERVICE_UNAVAILABLE, "engine not connected\n").into_response()
    }
}

/// Prometheus exposition with the TensorFold names consumed by sparkDash.
async fn metrics(State(app): State<Arc<App>>) -> Response {
    let (running, waiting) = app.gate.load();
    let generated = app.engine.generation_tokens();
    let completed = *app.completion_metrics.lock().unwrap();
    let context = app.context_tokens.load(Ordering::Relaxed);
    let (table_sessions, table_tokens) = {
        let t = app.sessions.lock().unwrap();
        (t.len(), t.total_tokens())
    };
    let mut body = format!(
        "# TYPE tensorfold:requests_running gauge\ntensorfold:requests_running {running}\n\
# TYPE tensorfold:requests_waiting gauge\ntensorfold:requests_waiting {waiting}\n\
# TYPE tensorfold:generation_tokens_total counter\ntensorfold:generation_tokens_total {generated}\n\
# TYPE tensorfold:prompt_tokens_total counter\ntensorfold:prompt_tokens_total {}\n\
# TYPE tensorfold:prompt_tokens_cached_total counter\ntensorfold:prompt_tokens_cached_total {}\n\
# TYPE tensorfold:time_to_first_token_seconds summary\ntensorfold:time_to_first_token_seconds_sum {}\n\
tensorfold:time_to_first_token_seconds_count {}\n\
# TYPE tensorfold:request_prefill_seconds summary\ntensorfold:request_prefill_seconds_sum {}\n\
tensorfold:request_prefill_seconds_count {}\n\
# TYPE tensorfold:request_queue_seconds summary\ntensorfold:request_queue_seconds_sum {}\n\
tensorfold:request_queue_seconds_count {}\n\
# TYPE tensorfold:request_decode_seconds summary\ntensorfold:request_decode_seconds_sum {}\n\
tensorfold:request_decode_seconds_count {}\n\
# TYPE tensorfold:context_tokens gauge\ntensorfold:context_tokens {context}\n\
# TYPE tensorfold:session_table_sessions gauge\ntensorfold:session_table_sessions {table_sessions}\n\
# TYPE tensorfold:session_table_tokens gauge\ntensorfold:session_table_tokens {table_tokens}\n",
        completed.prompt_tokens,
        completed.cached_tokens,
        completed.ttft.as_secs_f64(),
        completed.count,
        completed.prefill.as_secs_f64(),
        completed.count,
        completed.queue.as_secs_f64(),
        completed.count,
        completed.decode.as_secs_f64(),
        completed.count,
    );
    // the context window from the engine's HELLO: absent while it is not connected, so a scraper
    // shows no value rather than a zero denominator
    if let Some(info) = app.engine.info() {
        body.push_str(&format!(
            "# TYPE tensorfold:max_context_tokens gauge\ntensorfold:max_context_tokens {}\n",
            info.max_context
        ));
    }
    (StatusCode::OK, [("content-type", "text/plain; version=0.0.4")], body).into_response()
}

async fn models(State(app): State<Arc<App>>, headers: HeaderMap) -> Response {
    if let Err(e) = check_auth(&app, &headers) {
        return e.response();
    }
    let max_len = app.engine.info().map(|i| i.max_context);
    // OpenAI's list, with the fields of Anthropic's beside them (type, display_name, created_at; has_more,
    // first_id, last_id), so that either kind of client reads it
    let name = &app.cfg.model_name;
    let body = json!({"object": "list", "data": [{
        "id": name, "object": "model", "created": 0, "owned_by": "dsgb10",
        "root": name, "max_model_len": max_len,
        "type": "model", "display_name": name, "created_at": "1970-01-01T00:00:00Z"}],
        "has_more": false, "first_id": name, "last_id": name});
    (StatusCode::OK, [("content-type", "application/json")], body.to_string()).into_response()
}

// ------------------------------------------------------------------ request → prompt

/// What the request asks for, with the prompt rendered.
pub struct Prepared {
    pub prompt: String,
    pub special_spans: Option<Vec<(usize, usize)>>,
    pub mode: ThinkingMode,
    pub tools: bool,
    pub named_tool: Option<String>,
    required_tools: Vec<String>,
    pub json_mode: bool,
    pub stream: bool,
    pub include_usage: bool,
    pub max_tokens: u32,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub seed: Option<u64>,
    pub logprobs: bool,
    pub top_logprobs: u32,
    /// Wave 35: request per-token prompt logprobs during prefill (uncached, no FLAG_KEEP)
    pub prompt_logprobs: bool,
    pub stops: Vec<String>,
    /// besides EOS, unless ignore_eos
    pub stop_ids: Vec<u32>,
    pub ignore_eos: bool,
    /// vision: the image records in prompt order (encoding.py's), one per placeholder; empty for text
    pub images: Vec<Value>,
    /// vision: this request's share of the image rows in flight (`hold_image_rows`), given back when
    /// the request ends, however it ends; None for text
    pub rows_held: Option<crate::vision::RowsHeld>,
    /// copy drafts: the texts of the request's `prediction` (OpenAI's predicted outputs), in order; empty
    /// for none or for a shape this server does not know
    pub prediction: Vec<String>,
    /// DSFRONT_COMPLETIONS_V1: raw token ids (/v1/completions); None renders `prompt`
    pub prompt_ids: Option<Vec<u32>>,
    /// Wave 36A: optional `cache_salt` isolating prefix matches across tenants/experiments.
    pub cache_salt: Option<String>,
}

/// The request's `prediction` as texts: `{"type": "content", "content": "text"}` or `"content": [{"type":
/// "text", "text": "..."}, ...]` (OpenAI's predicted-outputs shape). It only ever drafts, so anything else
/// (another type, wrong value types, empty or oversized text) is no prediction rather than an error.
pub fn prediction_texts(v: Option<&Value>) -> Vec<String> {
    const MAX_BYTES: usize = 4 << 20;
    let Some(p) = v.and_then(Value::as_object) else { return Vec::new() };
    if p.get("type").and_then(Value::as_str) != Some("content") {
        return Vec::new();
    }
    let mut out = Vec::new();
    match p.get("content") {
        Some(Value::String(s)) => out.push(s.clone()),
        Some(Value::Array(a)) => {
            for part in a {
                match (part.get("type").and_then(Value::as_str), part.get("text").and_then(Value::as_str)) {
                    (Some("text"), Some(t)) => out.push(t.to_string()),
                    _ => return Vec::new(),
                }
            }
        }
        _ => {}
    }
    out.retain(|s| !s.is_empty());
    if out.iter().map(String::len).sum::<usize>() > MAX_BYTES {
        out.clear();
    }
    out
}

fn num_f64(v: &Value) -> Option<f64> {
    v.as_number().and_then(|n| n.to_string().parse::<f64>().ok())
}

fn num_i64(v: &Value) -> Option<i64> {
    let s = v.as_number()?.to_string();
    if s.contains(['.', 'e', 'E']) {
        let f: f64 = s.parse().ok()?;
        return (f.fract() == 0.0 && f.abs() < 9e15).then_some(f as i64);
    }
    s.parse().ok()
}

/// API effort names mapped to the publisher's 1-100 prompt hint. Zero selects chat mode; None is the
/// server's default effort (--effort, 75). These hints guide reasoning; they do not impose a
/// reasoning-token limit.
///
/// A name this server already took keeps the value it had, so a client that sends it gets the same
/// prompt as before: low 50, high and xhigh 75, max 100 (the publisher's tiers), and medium the
/// default effort. `none`, `minimal` and `ultra` are the new names.
const EFFORT_LEVELS: &[(&str, Option<i64>)] = &[
    ("none", Some(0)), ("minimal", Some(1)), ("low", Some(50)), ("medium", None),
    ("high", Some(75)), ("xhigh", Some(75)), ("ultra", Some(95)), ("max", Some(100)),
];

fn invalid_effort(v: &Value) -> String {
    format!("invalid reasoning_effort {v}; allowed values: none, minimal, low, medium, high, xhigh, ultra, max, or a number from 1 to 100")
}

/// A request's own `thinking` field, the on/off switch other OpenAI-compatible servers take:
/// `{"type": "enabled"}` or `{"type": "disabled"}` (other keys, such as budget_tokens, are ignored), or
/// a plain boolean. `auto` and `adaptive` leave the choice to the server default. Anything else is an
/// error rather than a switch that is silently ignored.
fn thinking_switch(v: &Value) -> Result<Option<bool>, String> {
    let kind = match v {
        Value::Bool(b) => return Ok(Some(*b)),
        Value::Object(o) => match o.get("type") {
            None | Some(Value::Null) => return Ok(None),
            Some(t) => t,
        },
        other => other,
    };
    match kind.as_str() {
        Some("enabled") => Ok(Some(true)),
        Some("disabled") => Ok(Some(false)),
        Some("auto" | "adaptive") => Ok(None),
        _ => Err(format!("invalid thinking type {kind}; allowed values: enabled, disabled, auto")),
    }
}

/// The effort a request names, wherever it names it (the top-level field or an alias): one of the
/// names above (case and surrounding spaces do not matter, as before), an integer 1-100 as it is, an
/// OpenAI fraction in [0, 1] times 100, or such a number in a string ("40"). Anything else is an error:
/// a typo no longer falls back to the default silently.
pub fn effort_budget(v: Option<&Value>, default: i64) -> Result<i64, String> {
    match v {
        None | Some(Value::Null) => Ok(default),
        Some(Value::String(s)) => {
            let t = s.trim().to_ascii_lowercase();
            if let Some((_, budget)) = EFFORT_LEVELS.iter().find(|(name, _)| *name == t) {
                return Ok(budget.unwrap_or(default));
            }
            // a number in a string is read the way it always was, as a float: "40" is 40, "0.5" is 50
            // and "1" is the fraction 1.0, so 100
            match t.parse::<f64>() {
                Ok(f) if f.is_finite() && f != 0.0 => effort_budget(Some(&json!(f)), default).map_err(|_| invalid_effort(v.unwrap())),
                _ => Err(invalid_effort(v.unwrap())),
            }
        }
        Some(n @ Value::Number(_)) => {
            let s = n.as_number().unwrap().to_string();
            let f = num_f64(n).unwrap_or(f64::NAN);
            if !s.contains(['.', 'e', 'E']) && (1.0..=100.0).contains(&f) {
                Ok(f as i64)
            } else if s.contains(['.', 'e', 'E']) && (0.0..=1.0).contains(&f) {
                Ok(((f * 100.0).round() as i64).clamp(1, 100))
            } else if (1.0..=100.0).contains(&f) {
                Ok(f.round() as i64)
            } else {
                Err(invalid_effort(n))
            }
        }
        Some(v) => Err(invalid_effort(v)),
    }
}

/// The tool payload the kit's SGLang renders: the function's name, description, parameters and
/// strict, in that order, and only those the client sent.
fn tool_payload(t: &Value) -> Result<Value, String> {
    let f = t.get("function").and_then(Value::as_object).ok_or("each tool needs a function object")?;
    if !f.get("name").map_or(false, Value::is_string) {
        return Err("each tool function needs a name".into());
    }
    let mut out = Map::new();
    for k in ["name", "description", "parameters", "strict", "namespace"] {
        if let Some(v) = f.get(k) {
            if !v.is_null() {
                out.insert(k.into(), v.clone());
            }
        }
    }
    let mut tool = json!({"type": "function", "function": Value::Object(out)});
    if let Some(ns) = t.get("namespace").filter(|v| !v.is_null()) {
        tool["namespace"] = ns.clone(); // 1017's encoding qualifies the name with it; V4.1's ignores it
    }
    Ok(tool)
}

/// A tool call for the API, as 1017's tool_calls_to_openai_format makes it: a `namespace::name` the
/// model wrote is the bare name, with the namespace beside the function (api_tool_name).
fn tool_call_json(enc: Encoding, index: Option<usize>, id_hex: String, name: &str, args: String) -> Value {
    let (ns, name) = api_tool_name(enc, name);
    let mut call = json!({"id": format!("call_{id_hex}"), "type": "function", "function": {"name": name, "arguments": args}});
    if let Some(i) = index {
        call["index"] = json!(i);
    }
    if let Some(ns) = ns {
        call["namespace"] = json!(ns);
    }
    call
}

/// Parse optional `"cache_salt"` (vLLM / Bonelli Wave 6): null/empty -> None, string <= 1024 B -> Some.
fn parse_cache_salt(v: Option<&Value>) -> Result<Option<String>, String> {
    match v {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => {
            if s.is_empty() {
                Ok(None)
            } else if s.len() > 1024 {
                Err("cache_salt must be at most 1024 bytes".into())
            } else {
                Ok(Some(s.clone()))
            }
        }
        Some(_) => Err("cache_salt must be a string".into()),
    }
}

fn has_nested_image_or_video_block(parts: &[Value], include_video: bool) -> bool {
    for p in parts {
        match p.get("type").and_then(Value::as_str) {
            Some("image_url" | "image") => return true,
            Some("video_url" | "video" | "input_video") if include_video => return true,
            _ => {}
        }
        if let Some(nested) = p.get("content").and_then(Value::as_array) {
            if has_nested_image_or_video_block(nested, include_video) {
                return true;
            }
        }
    }
    false
}

/// Messages for the encoder: OpenAI fields only, developer → system, null content → "".
/// Knapcio-5 #6: reject `image_url`/`image` blocks in non-`user` roles (`system`, `developer`,
/// `assistant`, `latest_reminder`) upfront with HTTP 400 before wasting vision-encoder RPC budget.
fn convert_messages(msgs: &[Value], vision: bool) -> Result<Vec<Value>, String> {
    let mut out = Vec::with_capacity(msgs.len());
    for (i, m) in msgs.iter().enumerate() {
        let o = m.as_object().ok_or(format!("messages[{i}] is not an object"))?;
        let orig_role = o.get("role").and_then(Value::as_str).ok_or(format!("messages[{i}] has no role"))?;
        let role = match orig_role {
            "developer" => "system",
            r @ ("system" | "user" | "assistant" | "tool") => r,
            r => return Err(format!("messages[{i}]: unsupported role {r:?}")),
        };
        let mut n = Map::new();
        n.insert("role".into(), json!(role));
        let content = match o.get("content") {
            None | Some(Value::Null) => json!(""),
            Some(Value::Array(parts)) => {
                if role != "user" && role != "tool" && has_nested_image_or_video_block(parts, false) {
                    return Err(format!(
                        "messages[{i}]: image content blocks are only supported in user or tool messages, not role {orig_role:?}"
                    ));
                }
                for p in parts {
                    match p.get("type").and_then(Value::as_str) {
                        Some("image_url" | "image") if vision => {}
                        Some("input_image" | "video_url" | "input_audio" | "audio_url") if vision => {
                            return Err("audio and video input are not supported; images go in image_url parts".into())
                        }
                        Some("image_url" | "image" | "input_image" | "video_url" | "input_audio" | "audio_url") => {
                            return Err("image, audio and video input are not supported".into())
                        }
                        _ => {}
                    }
                }
                Value::Array(parts.clone())
            }
            Some(c) => c.clone(),
        };
        n.insert("content".into(), content);
        for k in ["name", "tool_calls", "tool_call_id", "reasoning_content"] {
            if let Some(v) = o.get(k) {
                if !v.is_null() {
                    n.insert(k.into(), v.clone());
                }
            }
        }
        if !n.contains_key("reasoning_content") {
            if let Some(Value::String(r)) = o.get("reasoning") {
                n.insert("reasoning_content".into(), json!(r));
            }
        }
        out.push(Value::Object(n));
    }
    Ok(out)
}

pub fn prepare(cfg: &ServerConfig, req: &Value) -> Result<Prepared, String> {
    let r = req.as_object().ok_or("the request body must be a JSON object")?;
    let msgs = r.get("messages").and_then(Value::as_array).ok_or("messages must be a list")?;
    if msgs.is_empty() {
        return Err("messages must not be empty".into());
    }
    if let Some(n) = r.get("n").filter(|v| !v.is_null()) {
        if num_i64(n) != Some(1) {
            return Err("only n = 1 is supported".into());
        }
    }
    let mut messages = convert_messages(msgs, cfg.vision_addr.is_some())?;
    messages.iter_mut().for_each(crate::encoding::neutralize_image_placeholder);

    // tools, hosted on a leading system message
    let choice = &req["tool_choice"];
    let mut tools: Vec<Value> = match r.get("tools") {
        Some(Value::Array(ts)) if choice != "none" => ts.iter().map(tool_payload).collect::<Result<_, _>>()?,
        _ => Vec::new(),
    };
    let mut required_tools = Vec::new();
    if choice == "required" {
        if tools.is_empty() || req["tools"].as_array().is_none_or(|ts| ts.iter().any(|t| t["type"] != "function")) {
            return Err("required tool_choice needs at least one declared function".into());
        }
        for t in crate::encoding::tools_from_openai_format(&Value::Array(tools.clone()), cfg.encoding).map_err(|e| e.to_string())? {
            required_tools.push(t["name"].as_str().filter(|s| !s.trim().is_empty())
                .ok_or("required tool_choice needs named functions")?.to_owned());
        }
        messages.insert(0, json!({"role":"system", "content":"You must call at least one of the provided tools. Do not answer with text instead of calling a tool."}));
    } else if !choice.is_null() && choice != "none" && choice != "auto" {
        let name = choice["function"]["name"].as_str().ok_or("expected tool_choice none, auto, required or a named function")?;
        if choice["type"] != "function" || name.is_empty() || name.len() > 64
            || !name.bytes().all(|c| c.is_ascii_alphanumeric() || matches!(c, b'_' | b'-'))
            || choice != &json!({"type":"function","function":{"name":name}})
        {
            return Err("invalid named function tool_choice".into());
        }
        tools.retain(|t| t["function"]["name"] == name);
        if tools.len() != 1 || !tools[0]["namespace"].is_null() || !tools[0]["function"]["namespace"].is_null()
            || req["tools"].as_array().is_none_or(|ts| ts.iter().any(|t| t["type"] != "function"))
        {
            return Err("tool_choice must identify one declared, non-namespaced function".into());
        }
        messages.insert(0, json!({"role":"system", "content":format!("You must call {name} exactly once. Do not answer with text.")}));
    }
    if !tools.is_empty() {
        if messages[0]["role"] != "system" {
            messages.insert(0, json!({"role": "system", "content": ""}));
        }
        messages[0].as_object_mut().unwrap().insert("tools".into(), Value::Array(tools.clone()));
    }

    // fast-quality compat: response_format ("text" | "json_object" | "json_schema")
    let mut json_mode = false;
    if let Some(rf) = r.get("response_format").filter(|v| !v.is_null()) {
        let rf_obj = rf.as_object().ok_or("response_format must be an object")?;
        let ensure_sys = |msgs: &mut Vec<Value>| {
            if msgs[0]["role"] != "system" {
                msgs.insert(0, json!({"role": "system", "content": ""}));
            }
        };
        match rf_obj.get("type").and_then(Value::as_str) {
            Some("text") => {}
            Some("json_object") => {
                json_mode = true;
                ensure_sys(&mut messages);
                messages[0].as_object_mut().unwrap().insert("response_format".into(), json!({"type": "object"}));
            }
            Some("json_schema") => {
                let js = rf_obj.get("json_schema").and_then(Value::as_object)
                    .ok_or("response_format type 'json_schema' requires a json_schema object")?;
                if !js.get("name").and_then(Value::as_str).map_or(false, |s| !s.is_empty()) {
                    return Err("response_format.json_schema requires a non-empty string name".into());
                }
                let schema_obj = js.get("schema").filter(|v| v.is_object())
                    .ok_or("response_format.json_schema requires a schema object")?;
                json_mode = true;
                ensure_sys(&mut messages);
                messages[0].as_object_mut().unwrap().insert("response_format".into(), schema_obj.clone());
            }
            Some(other) => return Err(format!("unsupported response_format type {other:?}")),
            None => return Err("response_format must specify a string 'type'".into()),
        }
    }

    // Thinking and effort. A request that sends what it sent before is answered as before:
    //   - on: `chat_template_kwargs.thinking` / `.enable_thinking`, a top-level `reasoning_effort`,
    //     `reasoning.effort` or `reasoning.enabled`; otherwise the server default (--thinking). An
    //     effort inside chat_template_kwargs only says how much: alone it does not switch thinking on.
    //   - how much: the effort in chat_template_kwargs, else the top-level one, else `reasoning`'s.
    // Two things are new. The request's own `thinking` field is a switch too. And every explicit
    // off-switch wins: any of the switches set to off, or any effort field saying `none`, gives chat
    // mode whatever else the request carries, so a request never thinks against an off-switch it sent.
    // Every effort field is validated, also one that another field shadows.
    let ctk = r.get("chat_template_kwargs").and_then(Value::as_object);
    let reasoning = r.get("reasoning").and_then(Value::as_object);
    let given = |v: Option<&'_ Value>| v.filter(|v| !v.is_null()).cloned();
    let top_effort = given(r.get("reasoning_effort"));
    let template_effort = given(ctk.and_then(|c| c.get("reasoning_effort")));
    let nested_effort = given(reasoning.and_then(|c| c.get("effort")));
    let nested_reasoning_effort = given(reasoning.and_then(|c| c.get("reasoning_effort")));
    let mut effort_off = false;
    for effort in [&top_effort, &template_effort, &nested_effort, &nested_reasoning_effort].into_iter().flatten() {
        effort_off |= effort_budget(Some(effort), cfg.default_effort)? == 0;
    }
    let switch = |v: Option<&'_ Value>| v.filter(|v| !v.is_null()).map(|v| truthy(Some(v)));
    let switches = [
        r.get("thinking").filter(|v| !v.is_null()).map(thinking_switch).transpose()?.flatten(),
        switch(ctk.and_then(|c| c.get("thinking"))),
        switch(ctk.and_then(|c| c.get("enable_thinking"))),
        switch(reasoning.and_then(|c| c.get("enabled"))),
    ];
    let off = effort_off || switches.contains(&Some(false));
    let asked = switches.contains(&Some(true)) || top_effort.is_some() || nested_effort.is_some();
    let thinking = !off && (asked || cfg.default_thinking);
    // `reasoning.effort`, when the key is there at all, hides `reasoning.reasoning_effort` (as before)
    let nested = given(reasoning.and_then(|c| c.get("effort").or_else(|| c.get("reasoning_effort"))));
    let effort = effort_budget(template_effort.as_ref().or(top_effort.as_ref()).or(nested.as_ref()), cfg.default_effort)?;
    // The encoder accepts 1-100 even in chat mode, where it omits the effort prefix.
    let budget = json!(if effort == 0 { cfg.default_effort } else { effort });
    let mode = if thinking { ThinkingMode::Thinking } else { ThinkingMode::Chat };
    let mut o = EncodeOptions::new(mode);
    o.reasoning_effort = Some(&budget);
    o.encoding = cfg.encoding;
    let (encoded, images) = encode_messages_prompt(&messages, &o).map_err(|e| format!("cannot encode messages: {e}"))?;
    let prompt = encoded.text;
    let special_spans = encoded.special_spans;
    if images.len() > crate::vision::MAX_IMAGES {
        return Err(format!("at most {} images per request", crate::vision::MAX_IMAGES));
    }

    // sampling and limits
    let max_tokens = match r.get("max_completion_tokens").filter(|v| !v.is_null()).or(r.get("max_tokens").filter(|v| !v.is_null())) {
        None => cfg.max_tokens_cap,
        Some(v) => match num_i64(v) {
            Some(n) if n >= 1 => (n as u64).min(cfg.max_tokens_cap as u64) as u32,
            _ => return Err("max_tokens must be a positive integer".into()),
        },
    };
    let fnum = |k: &str| r.get(k).filter(|v| !v.is_null()).map(|v| num_f64(v).ok_or(format!("{k} must be a number"))).transpose();
    let mut temperature = fnum("temperature")?.map_or(cfg.default_temperature, |t| t as f32);
    let mut top_p = fnum("top_p")?.map_or(cfg.default_top_p, |t| t as f32);
    if !(0.0..=100.0).contains(&temperature) || !(0.0..=1.0).contains(&top_p) {
        return Err("temperature must be >= 0 and top_p in [0, 1]".into());
    }
    if top_p == 0.0 {
        temperature = 0.0;
        top_p = 1.0;
    }
    let top_k = fnum("top_k")?.map_or(0, |k| if k > 0.0 { k as u32 } else { 0 });
    let seed = r.get("seed").filter(|v| !v.is_null()).map(|v| num_i64(v).map(|s| s as u64).ok_or("seed must be an integer")).transpose()?;
    let logprobs = truthy(r.get("logprobs"));
    let top_logprobs = match r.get("top_logprobs").filter(|v| !v.is_null()) {
        None => 0u32,
        Some(v) => match num_i64(v) {
            Some(n) if (0..=20).contains(&n) => {
                if !logprobs {
                    return Err("top_logprobs requires logprobs: true".into());
                }
                n as u32
            }
            _ => return Err("top_logprobs must be an integer in 0..=20".into()),
        },
    };
    let stops = match r.get("stop") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(a)) => a.iter().map(|s| s.as_str().map(str::to_string).ok_or("stop must be strings")).collect::<Result<_, _>>()?,
        _ => return Err("stop must be a string or a list of strings".into()),
    };
    let stop_ids: Vec<u32> = match r.get("stop_token_ids") {
        Some(Value::Array(a)) => a.iter().filter_map(|v| num_i64(v).map(|x| x as u32)).collect(),
        _ => Vec::new(),
    };
    let ignore_eos = truthy(r.get("ignore_eos"));
    let stream = truthy(r.get("stream"));
    if stream && logprobs && (choice.is_object() || !required_tools.is_empty()) {
        return Err("streaming logprobs are not supported with enforced tool_choice".into());
    }
    let include_usage = truthy(r.get("stream_options").and_then(|s| s.get("include_usage")));
    let cache_salt = parse_cache_salt(r.get("cache_salt"))?;
    Ok(Prepared {
        prompt,
        special_spans,
        mode,
        tools: !tools.is_empty(),
        named_tool: choice["function"]["name"].as_str().map(str::to_owned),
        required_tools,
        json_mode,
        stream,
        include_usage,
        max_tokens,
        temperature,
        top_p,
        top_k,
        seed,
        logprobs,
        top_logprobs,
        prompt_logprobs: false,
        stops,
        stop_ids,
        ignore_eos,
        prediction: if cfg.prediction { prediction_texts(r.get("prediction")) } else { Vec::new() },
        images,
        rows_held: None,
        prompt_ids: None,
        cache_salt,
    })
}

// ------------------------------------------------------------------ generation

#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum Finish {
    Stop,
    Length,
    ToolCalls,
}

impl Finish {
    fn as_str(self) -> &'static str {
        match self {
            Finish::Stop => "stop",
            Finish::Length => "length",
            Finish::ToolCalls => "tool_calls",
        }
    }
}

pub(crate) struct Usage {
    pub(crate) prompt: usize,
    pub(crate) cached: u32,
    pub(crate) completion: usize,
    pub(crate) reasoning: usize,
}

/// How a generation ended: why, what it took, and the stop string that ended it, if one did.
pub(crate) struct End {
    pub(crate) finish: Finish,
    pub(crate) usage: Usage,
    pub(crate) stop_sequence: Option<String>,
}

impl Usage {
    fn json(&self) -> Value {
        json!({"prompt_tokens": self.prompt, "completion_tokens": self.completion,
               "total_tokens": self.prompt + self.completion,
               "prompt_tokens_details": {"cached_tokens": self.cached},
               "completion_tokens_details": {"reasoning_tokens": self.reasoning}})
    }
}

/// One request in flight on the engine: decodes, stops, guards and parses its token stream.
pub(crate) struct Gen {
    app: Arc<App>,
    /// counts the request in flight at the gate until it ends (or its client goes away)
    _pass: Pass,
    req_id: u64,
    session_id: u64,
    prompt_text: String,
    prompt_special_spans: Option<Vec<(usize, usize)>>,
    pub(crate) prompt_ids: Vec<u32>,
    /// Vision: the prompt's image spans (empty for a text request) — what the session table matches a
    /// reuse on, and what `finish_images` records.
    spans: Vec<(u32, u32, u64)>,
    rx: mpsc::UnboundedReceiver<EngineEvent>,
    stop_ids: Vec<u32>,
    stopper: StopMatcher,
    stop_in_bytes: usize,
    stop_out_bytes: usize,
    pending_markers: Vec<(usize, ControlMarker)>,
    parser: StreamParser,
    dec: StreamDecoder,
    /// every id the engine sent (the session holds these)
    ids: Vec<u32>,
    /// ids that count as output (up to a stop string, a loop or a stop id)
    kept: usize,
    want_logprobs: bool,
    n_top_logprobs: usize,
    want_prompt_logprobs: bool,
    prompt_logprobs: Vec<Option<f32>>,
    gen_cmpl_logprobs: Vec<(u32, f32, Vec<(u32, f32)>)>,
    token_logprobs: Vec<Value>,
    stream_logprobs: Vec<Value>,
    max_tokens_total: u32,
    ctx_limit: usize,
    cont_seed: Option<u64>,
    cont_temperature: f32,
    cont_top_p: f32,
    cont_top_k: u32,
    cont_flags: u32,
    has_visible_content: bool,
    loop_guard_pivoted: bool,
    pivot_pending: bool,
    // W41_PIVOT_REASON_FIELD + W41B_PIVOT_FIELDS
    pivot_reason: Option<&'static str>,
    pivot_trim_keep: Option<usize>,
    empty_pivot_retried: bool,
    loop_guard_start: usize,
    cached_phase1: Option<u32>,
    phase1_prefill_us: u64,
    phase1_queue_us: u64,
    phase1_decode_us: u64,
    gen_bytes: Vec<u8>,
    gen_ends: Vec<usize>,
    stopped: Option<Finish>,
    done: bool,
    received_at: Instant,
    t0: Instant,
    first_token: Option<Instant>,
    /// this request in the `context_tokens` gauge until DONE (or until it is dropped)
    context: Option<ContextShare>,
}

impl Gen {
    /// Feed engine events until something can be sent. Returns the deltas and, at the end, the
    /// finish reason and usage.
    async fn next(&mut self, out: &mut Vec<Delta>) -> Option<Result<End, String>> {
        loop {
            let ev = match self.rx.recv().await {
                Some(ev) => ev,
                None => return Some(Err("engine stream ended".into())),
            };
            match ev {
                EngineEvent::PromptLogprobs(pl) => {
                    let base = pl.offset as usize;
                    for (i, &lp) in pl.logprobs.iter().enumerate() {
                        let pos = base + i;
                        if pos > 0 && pos < self.prompt_logprobs.len() {
                            self.prompt_logprobs[pos] = Some(lp);
                        }
                    }
                }
                EngineEvent::Tokens(t) => {
                    if !t.ids.is_empty() {
                        self.first_token.get_or_insert_with(Instant::now);
                    }
                    if let Some(c) = &mut self.context {
                        c.grow(t.ids.len());
                    }
                    for (idx, &id) in t.ids.iter().enumerate() {
                        self.ids.push(id);
                        if self.stopped.is_some() || self.pivot_pending {
                            continue;
                        }
                        self.kept = self.ids.len();
                        let tb = self.app.tok.token_bytes(id);
                        self.gen_bytes.extend_from_slice(tb);
                        self.gen_ends.push(self.gen_bytes.len());
                        if self.stop_ids.contains(&id) {
                            // a stop id ends the output; its text is not part of the answer
                            self.flush(out);
                            self.stopped = Some(Finish::Stop);
                            continue;
                        }
                        if self.want_logprobs {
                            let lp = t.logprobs.as_ref().and_then(|v| v.get(idx).copied()).unwrap_or(0.0);
                            let mut top_arr = Vec::new();
                            let mut top_pairs = Vec::new();
                            if self.n_top_logprobs > 0 {
                                if let Some(top) = &t.top {
                                    let base = idx * self.n_top_logprobs;
                                    let end = (base + self.n_top_logprobs).min(top.len());
                                    for &(tid, tlp) in &top[base..end] {
                                        top_pairs.push((tid, tlp));
                                        let tbytes = self.app.tok.token_bytes(tid);
                                        top_arr.push(json!({
                                            "token": String::from_utf8_lossy(tbytes),
                                            "logprob": tlp,
                                            "bytes": tbytes,
                                        }));
                                    }
                                }
                            }
                            let entry = json!({
                                "token": String::from_utf8_lossy(tb),
                                "logprob": lp,
                                "bytes": tb,
                                "top_logprobs": top_arr,
                            });
                            self.gen_cmpl_logprobs.push((id, lp, top_pairs));
                            self.token_logprobs.push(entry.clone());
                            self.stream_logprobs.push(entry);
                        }
                        let mut text = String::new();
                        self.dec.push(&self.app.tok, id, &mut text);
                        let marker = if self.app.think_end_id == Some(id) {
                            Some(ControlMarker::ThinkEnd)
                        } else if self.app.eos_id == Some(id) {
                            Some(ControlMarker::Eos)
                        } else if self.app.dsml_id == Some(id) {
                            Some(ControlMarker::Dsml)
                        } else {
                            None
                        };
                        let out_before = out.len();
                        let hit = self.push_stop_text(&text, marker, out);
                        if !self.has_visible_content {
                            for d in &out[out_before..] {
                                match d {
                                    Delta::Content(s) if !s.is_empty() => {
                                        self.has_visible_content = true;
                                        break;
                                    }
                                    Delta::ToolCall(_, _, _) | Delta::ToolCallStart(_, _) => {
                                        self.has_visible_content = true;
                                        break;
                                    }
                                    _ => {}
                                }
                            }
                        }
                        if hit {
                            self.stopped = Some(Finish::Stop);
                            self.app.engine.cancel(self.req_id);
                        } else if self.parser.in_reasoning()
                            && !self.has_visible_content
                            && !self.loop_guard_pivoted
                            && self.app.think_end_id.is_some()
                            && self.spans.is_empty()
                            && !self.want_prompt_logprobs
                            && self.max_tokens_total >= 4096
                            && {
                                // W41_RESERVE_AND_LOOPGUARD_V3
                                let base_res = if self.parser.has_tools() && self.app.cfg.thinking_reserve_tools_min > 0 {
                                    self.app.cfg.thinking_reserve_tools_min.max(self.app.cfg.thinking_reserve_min)
                                } else {
                                    self.app.cfg.thinking_reserve_min
                                };
                                let reserve = base_res.min(self.max_tokens_total / 4);
                                reserve > 0 && (self.kept as u32).saturating_add(reserve) >= self.max_tokens_total
                            }
                        {
                            let base_res = if self.parser.has_tools() && self.app.cfg.thinking_reserve_tools_min > 0 {
                                self.app.cfg.thinking_reserve_tools_min.max(self.app.cfg.thinking_reserve_min)
                            } else {
                                self.app.cfg.thinking_reserve_min
                            };
                            let reserve = base_res.min(self.max_tokens_total / 4);
                            eprintln!(
                                "req {}: thinking reserve triggered at {} / {} tokens (reserve={reserve}, tools={}); pivoting once to </think>",
                                self.req_id, self.kept, self.max_tokens_total, self.parser.has_tools()
                            );
                            self.loop_guard_pivoted = true;
                            self.pivot_pending = true;
                            self.pivot_reason = Some("thinking_reserve");
                            self.app.engine.cancel(self.req_id);
                        } else if let Some(g) = &self.app.cfg.loop_guard {
                            let in_reas = self.parser.in_reasoning();
                            // Bonelli Wave 6: outside reasoning, only hard-stop long replies (> 1024 tokens)
                            // so short visible outputs (e.g. C4 output=400, JSON/code tables) are never aborted.
                            if in_reas || self.max_tokens_total > 1024 {
                                let out_ids = &self.ids[self.loop_guard_start..self.kept];
                                let rel_from = out_ids.len().saturating_sub(LINE_WINDOW_TOKENS);
                                let abs_from = self.loop_guard_start + rel_from;
                                let start = if abs_from == 0 { 0 } else { self.gen_ends[abs_from - 1] };
                                let tail = String::from_utf8_lossy(&self.gen_bytes[start..]);
                                let soft_reason: Option<&'static str> = if in_reas
                                    && !self.has_visible_content
                                    && !self.loop_guard_pivoted
                                    && self.app.think_end_id.is_some()
                                    && self.spans.is_empty()
                                    && !self.want_prompt_logprobs
                                    && out_ids.len() >= 4096
                                    && (out_ids.len() % 256 == 0)
                                {
                                    let tail_str = |max_bytes: usize| {
                                        let mut cs = self.gen_bytes.len().saturating_sub(max_bytes);
                                        while cs < self.gen_bytes.len() && (self.gen_bytes[cs] & 0xC0) == 0x80 {
                                            cs += 1;
                                        }
                                        String::from_utf8_lossy(&self.gen_bytes[cs..])
                                    };
                                    // W41B_SOFT_LOOP_TRIM: compute optional clean trim point for runaway lists/loops
                                    if LoopGuard::check_reasoning_trigram_loop(&tail_str(6144), 250, 0.55) {
                                        Some("soft_trigram_6k")
                                    } else if LoopGuard::check_reasoning_trigram_loop(&tail_str(12288), 300, 0.55) {
                                        Some("soft_trigram_12k")
                                    } else if LoopGuard::check_reasoning_token_trigram_loop(out_ids, 1024, 0.65) {
                                        Some("token_trigram_1k")
                                    } else if out_ids.len() >= 4096 && LoopGuard::check_reasoning_enumeration_loop(&tail_str(4096), 96, 0.75) {
                                        // Find where the quoted enumeration list actually started (up to 16 KiB back)
                                        let scan_start = self.gen_bytes.len().saturating_sub(16384);
                                        let mut cs = scan_start;
                                        while cs < self.gen_bytes.len() && (self.gen_bytes[cs] & 0xC0) == 0x80 {
                                            cs += 1;
                                        }
                                        let scan_txt = String::from_utf8_lossy(&self.gen_bytes[cs..]);
                                        if let Some(rel_off) = LoopGuard::find_enumeration_loop_start(&scan_txt, 96, 0.30) {
                                            let cut_byte = cs + rel_off;
                                            let keep_tok = self.gen_ends.partition_point(|&e| e <= cut_byte);
                                            if keep_tok >= 64 && keep_tok < self.kept {
                                                self.pivot_trim_keep = Some(keep_tok);
                                            }
                                        }
                                        Some("enum_runaway")
                                    } else {
                                        None
                                    }
                                } else {
                                    None
                                };
                                if let Some(why) = soft_reason {
                                    eprintln!(
                                        "req {}: soft loop ({why}) inside <think> after {} tokens (trim={:?}); pivoting once to </think>",
                                        self.req_id, out_ids.len(), self.pivot_trim_keep
                                    );
                                    self.loop_guard_pivoted = true;
                                    self.pivot_pending = true;
                                    self.pivot_reason = Some(why);
                                    self.app.engine.cancel(self.req_id);
                                } else if let Some(keep) = g.check(out_ids, &tail) {
                                    if in_reas
                                        && !self.has_visible_content
                                        && !self.loop_guard_pivoted
                                        && self.app.think_end_id.is_some()
                                        && self.spans.is_empty()
                                        && !self.want_prompt_logprobs
                                    {
                                        let abs_keep = self.loop_guard_start + keep;
                                        if abs_keep >= 64 && abs_keep < self.kept {
                                            self.pivot_trim_keep = Some(abs_keep);
                                        }
                                        eprintln!(
                                            "req {}: repetition loop inside <think> after {} tokens (keep={keep}, trim={:?}); pivoting once to </think>",
                                            self.req_id,
                                            out_ids.len(),
                                            self.pivot_trim_keep
                                        );
                                        self.loop_guard_pivoted = true;
                                        self.pivot_pending = true;
                                        self.pivot_reason = Some("exact_rep_loop");
                                        self.app.engine.cancel(self.req_id);
                                    } else {
                                        eprintln!("req {}: repetition loop after {} tokens; keeping {keep}", self.req_id, out_ids.len());
                                        self.stopped = Some(Finish::Stop);
                                        self.app.engine.cancel(self.req_id);
                                    }
                                }
                            }
                        }
                    }
                    if !out.is_empty() {
                        return None;
                    }
                }
                EngineEvent::Done(d) => {
                    if d.reason == DoneReason::Error {
                        self.done = true;
                        self.context.take();
                        self.app.sessions.lock().unwrap().abandon(self.session_id);
                        self.app.engine.release(self.session_id);
                        return Some(Err(if d.error.is_empty() { "engine error".into() } else { d.error }));
                    }
                    // W41B_CLEAN_PIVOT_AND_EMPTY_RETRY: If phase 2 after a pivot immediately hit EOS with
                    // 0 visible content and 0 tool calls, retry once cleanly with mild temperature (0.25)
                    // and a fresh seed so the model produces its answer/tool-call instead of returning empty!
                    if !self.pivot_pending
                        && self.loop_guard_pivoted
                        && !self.empty_pivot_retried
                        && d.reason == DoneReason::Stop
                        && self.stopped.is_none()
                        && !self.has_visible_content
                        && self.parser.tool_calls_seen() == 0
                        && self.spans.is_empty()
                        && !self.want_prompt_logprobs
                    {
                        self.empty_pivot_retried = true;
                        // Strip the trailing EOS token if it was kept
                        while self.kept > self.loop_guard_start
                            && self.ids.get(self.kept - 1).map_or(false, |t| self.stop_ids.contains(t))
                        {
                            self.kept -= 1;
                        }
                        self.ids.truncate(self.kept);
                        let new_byte_end = if self.kept == 0 { 0 } else { self.gen_ends[self.kept - 1] };
                        self.gen_ends.truncate(self.kept);
                        self.gen_bytes.truncate(new_byte_end);
                        let remaining_budget = self.max_tokens_total.saturating_sub(self.kept as u32);
                        let prefix_len = self.prompt_ids.len() + self.ids.len();
                        if remaining_budget >= 64 && prefix_len + 1 < self.ctx_limit {
                            let mut full_prompt = Vec::with_capacity(prefix_len);
                            full_prompt.extend_from_slice(&self.prompt_ids);
                            full_prompt.extend_from_slice(&self.ids);
                            let phase2_max = (remaining_budget as usize).min(self.ctx_limit - prefix_len) as u32;
                            let submit_retry = Submit {
                                req_id: 0,
                                session_id: self.session_id,
                                base_session_id: 0,
                                seed: self.cont_seed.map_or(20264101, |s| s.wrapping_add(7)),
                                temperature: self.cont_temperature.max(0.25),
                                top_p: self.cont_top_p.min(0.95),
                                top_k: self.cont_top_k,
                                max_new_tokens: phase2_max,
                                flags: self.cont_flags,
                                n_top_logprobs: if self.want_logprobs { self.n_top_logprobs as u32 } else { 0 },
                                prefix_hint: prefix_len as u32,
                                stop_ids: self.stop_ids.clone(),
                                prompt: full_prompt,
                                images: None,
                                prediction: Vec::new(),
                            };
                            if let Ok((req_id3, rx3)) = self.app.engine.submit(submit_retry) {
                                eprintln!(
                                    "req {} -> {} session {}: empty EOS after pivot; retrying phase 2 cleanly (+{} tok, T={:.2})",
                                    self.req_id, req_id3, self.session_id, phase2_max, self.cont_temperature.max(0.25)
                                );
                                self.req_id = req_id3;
                                self.rx = rx3;
                                continue;
                            }
                        }
                    }
                    if self.pivot_pending {
                        self.pivot_pending = false;
                        self.cached_phase1.get_or_insert(d.cached_tokens);
                        self.phase1_prefill_us += d.prefill_us;
                        self.phase1_queue_us += d.queue_us;
                        self.phase1_decode_us += d.decode_us;
                        // Flush and reset UTF-8 decoder & stop matcher holdback cleanly before pivoting to </think>.
                        let mut rest = String::new();
                        self.dec.finish(&mut rest);
                        self.dec = StreamDecoder::default();
                        if !rest.is_empty() && self.push_stop_text(&rest, None, out) {
                            self.stopped = Some(Finish::Stop);
                        }
                        // Build clean phase-2 prompt: if `pivot_trim_keep` is set (enum_runaway / exact_rep_loop),
                        // drop the junk runaway tail from the prompt sent to phase 2 so the model continues cleanly!
                        let trim_n = self.pivot_trim_keep.take().filter(|&k| k < self.kept).unwrap_or(self.kept);
                        self.kept = trim_n;
                        self.ids.truncate(trim_n);
                        let trim_byte_end = if trim_n == 0 { 0 } else { self.gen_ends[trim_n - 1] };
                        self.gen_ends.truncate(trim_n);
                        self.gen_bytes.truncate(trim_byte_end);
                        if self.stopped.is_none() {
                            let tail = self.stopper.finish();
                            self.emit_passed(&tail, out);
                            if let Some(te_id) = self.app.think_end_id {
                                let nl_ids = self.app.tok.encode("\n");
                                let mut pivot_ids = Vec::with_capacity(1 + 2 * nl_ids.len());
                                // Always separate </think> onto its own line so we never glue `</think>` onto a broken quote!
                                pivot_ids.extend_from_slice(&nl_ids);
                                pivot_ids.push(te_id);
                                pivot_ids.extend_from_slice(&nl_ids);
                                let remaining_budget = self.max_tokens_total.saturating_sub(self.kept as u32 + pivot_ids.len() as u32);
                                let prefix_len = self.prompt_ids.len() + trim_n;
                                let total_len = prefix_len + pivot_ids.len();
                                if remaining_budget > 0 && total_len < self.ctx_limit {
                                    // W41B_USE_TRIM_N_IN_FULL_PROMPT: feed only clean reasoning prefix [..trim_n] to phase 2
                                    let mut full_prompt = Vec::with_capacity(total_len);
                                    full_prompt.extend_from_slice(&self.prompt_ids);
                                    full_prompt.extend_from_slice(&self.ids[..trim_n]);
                                    full_prompt.extend_from_slice(&pivot_ids);
                                    for &wid in &pivot_ids {
                                        self.ids.push(wid);
                                        let tb = self.app.tok.token_bytes(wid);
                                        self.gen_bytes.extend_from_slice(tb);
                                        self.gen_ends.push(self.gen_bytes.len());
                                    }
                                    self.kept = self.ids.len();
                                    self.loop_guard_start = self.ids.len();
                                    if let Some(c) = &mut self.context {
                                        c.grow(pivot_ids.len());
                                    }
                                    // Authenticated </think> transitions StreamParser cleanly out of Phase::Reasoning.
                                    self.parser.push_marked(THINK_END, &[(0, ControlMarker::ThinkEnd)], out);
                                    let phase2_max = (remaining_budget as usize).min(self.ctx_limit - total_len) as u32;
                                    let submit2 = Submit {
                                        req_id: 0,
                                        session_id: self.session_id,
                                        base_session_id: 0,
                                        seed: self.cont_seed.map_or(0, |s| s.wrapping_add(1)),
                                        temperature: self.cont_temperature,
                                        top_p: self.cont_top_p,
                                        top_k: self.cont_top_k,
                                        max_new_tokens: phase2_max,
                                        flags: self.cont_flags,
                                        n_top_logprobs: if self.want_logprobs { self.n_top_logprobs as u32 } else { 0 },
                                        prefix_hint: prefix_len as u32,
                                        stop_ids: self.stop_ids.clone(),
                                        prompt: full_prompt,
                                        images: None,
                                        prediction: Vec::new(),
                                    };
                                    match self.app.engine.submit(submit2) {
                                        Ok((req_id2, rx2)) => {
                                            eprintln!(
                                                "req {} -> {} session {}: loop_guard pivoted to </think> (+{} tok after {} tok)",
                                                self.req_id, req_id2, self.session_id, phase2_max, self.kept
                                            );
                                            self.req_id = req_id2;
                                            self.rx = rx2;
                                            if !out.is_empty() {
                                                return None;
                                            }
                                            continue;
                                        }
                                        Err(e) => {
                                            eprintln!("req {}: loop_guard pivot submit failed: {e}", self.req_id);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    self.done = true;
                    // the engine is done with it: its tokens leave the in-flight context now
                    self.context.take();
                    if self.stopped.is_none() {
                        self.flush(out);
                    }
                    self.parser.finish(out);
                    let finish = if self.parser.tool_calls_seen() > 0 {
                        Finish::ToolCalls
                    } else if let Some(f) = self.stopped {
                        f
                    } else {
                        match d.reason {
                            DoneReason::Stop | DoneReason::Cancelled => Finish::Stop,
                            _ => Finish::Length,
                        }
                    };
                    let kept = &self.ids[..self.kept];
                    let reasoning = match self.app.think_end_id {
                        Some(te) if self.parser_was_thinking() => kept.iter().position(|&x| x == te).unwrap_or(kept.len()),
                        _ => 0,
                    };
                    if self.want_prompt_logprobs {
                        self.app.sessions.lock().unwrap().abandon(self.session_id);
                    } else {
                        let evicted = self.app.sessions.lock().unwrap().finish_session(
                            self.session_id,
                            &self.prompt_text,
                            self.prompt_special_spans.as_deref(),
                            &self.prompt_ids,
                            &self.spans,
                            &self.ids,
                            &self.app.tok,
                        );
                        for s in evicted {
                            self.app.engine.release(s);
                        }
                    }
                    let cached = self.cached_phase1.unwrap_or(d.cached_tokens);
                    let usage = Usage { prompt: self.prompt_ids.len(), cached, completion: self.kept, reasoning };
                    let total = self.t0.elapsed().as_secs_f64();
                    let ttft = self.first_token.map_or(total, |t| (t - self.t0).as_secs_f64());
                    if let Some(first_token) = self.first_token {
                        let mut completed = self.app.completion_metrics.lock().unwrap();
                        let prompt = usage.prompt as u64;
                        completed.prompt_tokens += prompt;
                        completed.cached_tokens += u64::from(usage.cached).min(prompt);
                        completed.ttft += first_token - self.received_at;
                        completed.prefill += Duration::from_micros(self.phase1_prefill_us + d.prefill_us);
                        completed.queue += Duration::from_micros(self.phase1_queue_us + d.queue_us);
                        completed.decode += Duration::from_micros(self.phase1_decode_us + d.decode_us);
                        completed.count += 1;
                    }
                    if let Some(dir) = &self.app.cfg.dump_dir {
                        // the output's ids: the first `kept` count as output, the rest came after a stop
                        let rec = json!({"req_id": self.req_id, "ids": self.ids, "kept": self.kept, "finish": finish.as_str(),
                            "usage": usage.json(), "ttft_s": ttft, "total_s": total});
                        if let Err(e) = std::fs::write(dir.join(format!("{:06}.out.json", self.req_id)), rec.to_string()) {
                            eprintln!("dump: {e}");
                        }
                    }
                    // W41_LOG_TELEMETRY
                    let mut extra_tags = String::new();
                    if let Some(why) = self.pivot_reason {
                        extra_tags.push_str(&format!(", pivot={why}"));
                    }
                    if self.parser.truncated_tool_call() {
                        extra_tags.push_str(", truncated_dsml=1");
                    }
                    eprintln!(
                        "req {} session {}: prompt {} (cached {}), completion {}, {}{}; ttft {:.3} s, {:.1} tok/s",
                        self.req_id,
                        self.session_id,
                        usage.prompt,
                        usage.cached,
                        usage.completion,
                        finish.as_str(),
                        extra_tags,
                        ttft,
                        if total > ttft { usage.completion as f64 / (total - ttft) } else { 0.0 }
                    );
                    let stop_sequence = if finish == Finish::Stop { self.stopper.matched().map(str::to_string) } else { None };
                    return Some(Ok(End { finish, usage, stop_sequence }));
                }
            }
        }
    }

    /// Forward decoded text (and optional authenticated control marker) through StopMatcher into
    /// StreamParser while preserving exact byte offsets across StopMatcher holdback.
    fn push_stop_text(&mut self, text: &str, marker: Option<ControlMarker>, out: &mut Vec<Delta>) -> bool {
        if let Some(kind) = marker {
            if !text.is_empty() {
                self.pending_markers.push((self.stop_in_bytes, kind));
            }
        }
        self.stop_in_bytes += text.len();
        let (pass, hit) = self.stopper.push(text);
        self.emit_passed(&pass, out);
        if hit {
            self.pending_markers.clear();
        }
        hit
    }

    fn emit_passed(&mut self, pass: &str, out: &mut Vec<Delta>) {
        if pass.is_empty() {
            return;
        }
        let start = self.stop_out_bytes;
        let end = start + pass.len();
        self.stop_out_bytes = end;
        let mut local = Vec::new();
        self.pending_markers.retain(|&(abs_off, kind)| {
            if abs_off < start {
                false
            } else if abs_off < end {
                local.push((abs_off - start, kind));
                false
            } else {
                true
            }
        });
        self.parser.push_marked(pass, &local, out);
    }

    /// Pass on the text still held by the decoder and the stop matcher.
    fn flush(&mut self, out: &mut Vec<Delta>) {
        let mut rest = String::new();
        self.dec.finish(&mut rest);
        let hit = self.push_stop_text(&rest, None, out);
        if !hit {
            let tail = self.stopper.finish();
            self.emit_passed(&tail, out);
        }
    }

    fn parser_was_thinking(&self) -> bool {
        self.prompt_text.ends_with(crate::encoding::THINK_START)
    }
}

impl Drop for Gen {
    fn drop(&mut self) {
        if !self.done {
            // The client went away mid-request. A cancelled session keeps what it processed, of
            // which what we received is a prefix: still good for the conversation's next turn.
            self.app.engine.cancel(self.req_id);
            if self.want_prompt_logprobs {
                self.app.sessions.lock().unwrap().abandon(self.session_id);
            } else {
                let evicted = self.app.sessions.lock().unwrap().finish_session(
                    self.session_id,
                    &self.prompt_text,
                    self.prompt_special_spans.as_deref(),
                    &self.prompt_ids,
                    &self.spans,
                    &self.ids,
                    &self.app.tok,
                );
                for s in evicted {
                    self.app.engine.release(s);
                }
            }
        }
    }
}

/// Ensures a planned session and its fork-parent reservation are cleaned up if `start()` is
/// cancelled or fails before `Gen` takes ownership.
struct PlanGuard {
    app: Arc<App>,
    session_id: u64,
    base_session_id: u64,
    active: bool,
}

impl PlanGuard {
    fn disarm(mut self) {
        self.active = false;
        let evicted = self.app.sessions.lock().unwrap().unpin_fork(self.base_session_id);
        for s in evicted {
            self.app.engine.release(s);
        }
    }
}

impl Drop for PlanGuard {
    fn drop(&mut self) {
        if self.active {
            let evicted = {
                let mut t = self.app.sessions.lock().unwrap();
                t.unplan(self.session_id);
                t.unpin_fork(self.base_session_id)
            };
            for s in evicted {
                self.app.engine.release(s);
            }
        }
    }
}

pub(crate) async fn start(app: &Arc<App>, p: &Prepared, pass: Pass, received_at: Instant) -> Result<Gen, ApiError> {
    let unavailable = |msg: String| ApiError::new(StatusCode::SERVICE_UNAVAILABLE, "server_error", msg);
    let Some(info) = app.engine.info() else {
        return Err(unavailable("engine not connected".into()));
    };
    if !p.images.is_empty() {
        return start_images(app, p, pass, info, received_at).await;
    }
    let (plan, prediction, guard) = {
        let app2 = app.clone();
        let text = p.prompt.clone();
        let special_spans = p.special_spans.clone();
        let cache_salt = p.cache_salt.clone();
        let parts = p.prediction.clone();
        let raw_ids = p.prompt_ids.clone();
        let want_prompt_lp = p.prompt_logprobs;
        tokio::task::spawn_blocking(move || {
            // copy drafts: the prediction's ids, its parts kept apart by an id the engine never drafts
            let mut pred: Vec<u32> = Vec::new();
            for part in &parts {
                if pred.len() >= app2.cfg.prediction_max {
                    break;
                }
                if !pred.is_empty() {
                    pred.push(u32::MAX);
                }
                pred.extend(app2.tok.encode_parallel(part, app2.cfg.tokenize_threads));
            }
            pred.truncate(app2.cfg.prediction_max);
            let (plan, released) = if want_prompt_lp {
                let ids = match raw_ids {
                    Some(ids) => ids,
                    None if special_spans.is_some() => app2.tok.encode_prompt(&EncodedPrompt { text, special_spans }, app2.cfg.tokenize_threads),
                    None => app2.tok.encode_parallel(&text, app2.cfg.tokenize_threads),
                };
                let mut t = app2.sessions.lock().unwrap();
                t.plan_uncached(ids)
            } else if let Some(ids) = raw_ids {
                let mut t = app2.sessions.lock().unwrap();
                t.plan_ids_salted(ids, cache_salt.as_deref())
            } else {
                let mut t = app2.sessions.lock().unwrap();
                t.plan_prompt(&text, special_spans.as_deref(), &app2.tok, app2.cfg.tokenize_threads, cache_salt.as_deref())
            };
            // The blocking task can outlive its caller, so release evictions here after unlocking.
            for s in released {
                app2.engine.release(s);
            }
            let guard = PlanGuard {
                app: app2,
                session_id: plan.session_id,
                base_session_id: plan.base_session_id,
                active: true,
            };
            (plan, pred, guard)
        })
        .await
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "server_error", e.to_string()))?
    };
    let ctx = info.max_context as usize;
    if plan.ids.len() >= ctx {
        drop(guard);
        return Err(ApiError::new(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            format!("the prompt is {} tokens; the context window is {ctx}", plan.ids.len()),
        ));
    }
    let max_new = (p.max_tokens as usize).min(ctx - plan.ids.len()) as u32;
    let mut stop_ids = p.stop_ids.clone();
    if !p.ignore_eos {
        stop_ids.push(info.eos_id);
    }
    let send_logprobs = p.logprobs && max_new > 0;
    let cont_flags = if p.prompt_logprobs { 0 } else { FLAG_KEEP }
        | if p.seed.is_some() { FLAG_SEED } else { 0 }
        | if send_logprobs { FLAG_LOGPROBS } else { 0 }
        | if p.json_mode { FLAG_EXACT } else { 0 };
    let flags = cont_flags
        | if p.prompt_logprobs { FLAG_PROMPT_LOGPROBS } else { 0 }
        | if prediction.is_empty() { 0 } else { crate::protocol::FLAG_PREDICTION };
    let n_top = if send_logprobs { p.top_logprobs } else { 0 };
    let submit = Submit {
        req_id: 0,
        session_id: plan.session_id,
        base_session_id: plan.base_session_id,
        seed: p.seed.unwrap_or(0),
        temperature: p.temperature,
        top_p: p.top_p,
        top_k: p.top_k,
        max_new_tokens: max_new,
        flags,
        n_top_logprobs: n_top,
        prefix_hint: plan.reused as u32,
        stop_ids: stop_ids.clone(),
        prompt: plan.ids.clone(),
        images: None,
        prediction,
    };
    let (req_id, rx) = match app.engine.submit(submit) {
        Ok(x) => {
            guard.disarm();
            x
        }
        Err(e) => {
            drop(guard);
            return Err(unavailable(e));
        }
    };
    // where it starts (counts only); rank 0's "serve: req N restart:" line says what the engine found
    eprintln!("req {req_id} plan: {}", plan.describe(p.prompt.len()));
    let prompt_lp_slots = if p.prompt_logprobs { vec![None; plan.ids.len()] } else { Vec::new() };
    Ok(Gen {
        app: app.clone(),
        _pass: pass,
        req_id,
        session_id: plan.session_id,
        prompt_text: p.prompt.clone(),
        prompt_special_spans: p.special_spans.clone(),
        context: Some(ContextShare::new(&app.context_tokens, plan.ids.len())),
        prompt_ids: plan.ids,
        spans: Vec::new(),
        rx,
        stop_ids,
        stopper: StopMatcher::new(p.stops.clone()),
        stop_in_bytes: 0,
        stop_out_bytes: 0,
        pending_markers: Vec::new(),
        parser: StreamParser::with_tools_streaming(p.mode, p.tools, p.stream && !p.enforces_tool_choice()),
        dec: StreamDecoder::default(),
        ids: Vec::new(),
        kept: 0,
        want_logprobs: send_logprobs,
        n_top_logprobs: n_top as usize,
        want_prompt_logprobs: p.prompt_logprobs,
        prompt_logprobs: prompt_lp_slots,
        gen_cmpl_logprobs: Vec::new(),
        token_logprobs: Vec::new(),
        stream_logprobs: Vec::new(),
        max_tokens_total: max_new,
        ctx_limit: ctx,
        cont_seed: p.seed,
        cont_temperature: p.temperature,
        cont_top_p: p.top_p,
        cont_top_k: p.top_k,
        cont_flags,
        has_visible_content: false,
        loop_guard_pivoted: false,
        pivot_pending: false,
        // W41_PIVOT_REASON_INIT + W41B_PIVOT_INIT
        pivot_reason: None,
        pivot_trim_keep: None,
        empty_pivot_retried: false,
        loop_guard_start: 0,
        cached_phase1: None,
        phase1_prefill_us: 0,
        phase1_queue_us: 0,
        phase1_decode_us: 0,
        gen_bytes: Vec::new(),
        gen_ends: Vec::new(),
        stopped: None,
        done: false,
        received_at,
        t0: Instant::now(),
        first_token: None,
    })
}

/// A request with images (docs/vision.md): its images through the encoder, the placeholders expanded
/// into their spans, and then the same prefix reuse a text request gets. The images are part of the
/// prompt's identity: a span of the same size with another image spells the same ids, so a session is
/// reused only when the hashes of the images inside the shared prefix are the same (session.rs,
/// `plan_images`). A reused prefix is already in the engine's state; the spans it does not cover are
/// injected as before.
async fn start_images(app: &Arc<App>, p: &Prepared, pass: Pass, info: crate::protocol::HelloEngine, received_at: Instant) -> Result<Gen, ApiError> {
    let bad = |msg: String| ApiError::new(StatusCode::BAD_REQUEST, "invalid_request_error", msg);
    let Some(addr) = app.cfg.vision_addr.clone() else {
        return Err(bad("image, audio and video input are not supported".into()));
    };
    // Each URL fetch can take 20 s; allow a full 100-image request to finish encoding.
    let image_timeout = Duration::from_secs(90 + 20 * p.images.len().saturating_sub(1) as u64);
    let enc = crate::vision::encode(&addr, &p.images, image_timeout, app.cfg.max_image_rows).await.map_err(|e| {
        if crate::vision::is_request_error(&e) { bad(e) } else { ApiError::new(StatusCode::SERVICE_UNAVAILABLE, "server_error", e) }
    })?;
    let ids = {
        let (app2, ep) = (app.clone(), EncodedPrompt { text: p.prompt.clone(), special_spans: p.special_spans.clone() });
        tokio::task::spawn_blocking(move || app2.tok.encode_prompt(&ep, app2.cfg.tokenize_threads))
            .await
            .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "server_error", e.to_string()))?
    };
    let (ids, starts) = crate::vision::expand(&ids, &enc.rows).map_err(bad)?;
    let (n_images, n_rows, encoder_ms) = (enc.rows.len(), enc.rows.iter().sum::<u32>(), enc.ms);
    // the encoder has said what the images really take: hold that, not the estimate
    if let Some(held) = &p.rows_held {
        held.shrink_to(n_rows as usize);
    }
    let spans: Vec<(u32, u32, u64)> =
        starts.iter().zip(&enc.rows).zip(&enc.hashes).map(|((&s, &r), &h)| (s, r, h)).collect();
    let (plan, guard) = {
        let app2 = app.clone();
        let text = p.prompt.clone();
        let special_spans = p.special_spans.clone();
        let cache_salt = p.cache_salt.clone();
        let want = spans.clone();
        tokio::task::spawn_blocking(move || {
            let (plan, released) = {
                let mut t = app2.sessions.lock().unwrap();
                t.plan_images_salted(&text, special_spans.as_deref(), &app2.tok, &want, &ids, cache_salt.as_deref())
            };
            for s in released {
                app2.engine.release(s);
            }
            let guard = PlanGuard {
                app: app2,
                session_id: plan.session_id,
                base_session_id: plan.base_session_id,
                active: true,
            };
            (plan, guard)
        })
        .await
        .map_err(|e| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "server_error", e.to_string()))?
    };
    let ctx = info.max_context as usize;
    if plan.ids.len() >= ctx {
        drop(guard);
        return Err(bad(format!("the prompt is {} tokens with its images; the context window is {ctx}", plan.ids.len())));
    }
    let max_new = (p.max_tokens as usize).min(ctx - plan.ids.len()) as u32;
    let mut stop_ids = p.stop_ids.clone();
    if !p.ignore_eos {
        stop_ids.push(info.eos_id);
    }
    let submit = Submit {
        req_id: 0,
        session_id: plan.session_id,
        base_session_id: plan.base_session_id,
        seed: p.seed.unwrap_or(0),
        temperature: p.temperature,
        top_p: p.top_p,
        top_k: p.top_k,
        max_new_tokens: max_new,
        flags: FLAG_KEEP
            | FLAG_IMAGES
            | if p.seed.is_some() { FLAG_SEED } else { 0 }
            | if p.logprobs { FLAG_LOGPROBS } else { 0 }
            | if p.json_mode { FLAG_EXACT } else { 0 },
        n_top_logprobs: p.top_logprobs,
        prefix_hint: plan.reused as u32,
        stop_ids: stop_ids.clone(),
        prompt: plan.ids.clone(),
        images: Some(crate::vision::payload(&starts, enc)), // the encoder's buffer itself, not a copy
        prediction: Vec::new(),
    };
    let (req_id, rx) = match app.engine.submit(submit) {
        Ok(x) => {
            guard.disarm();
            x
        }
        Err(e) => {
            drop(guard);
            return Err(ApiError::new(StatusCode::SERVICE_UNAVAILABLE, "server_error", e));
        }
    };
    eprintln!(
        "req {req_id} images: {n_images} ({n_rows} rows), encoder {encoder_ms:.0} ms; prompt {} ids; plan: {}",
        plan.ids.len(),
        plan.describe(p.prompt.len())
    );
    Ok(Gen {
        app: app.clone(),
        _pass: pass,
        req_id,
        session_id: plan.session_id,
        prompt_text: p.prompt.clone(),
        prompt_special_spans: p.special_spans.clone(),
        context: Some(ContextShare::new(&app.context_tokens, plan.ids.len())),
        prompt_ids: plan.ids,
        spans,
        rx,
        stop_ids,
        stopper: StopMatcher::new(p.stops.clone()),
        stop_in_bytes: 0,
        stop_out_bytes: 0,
        pending_markers: Vec::new(),
        parser: StreamParser::with_tools_streaming(p.mode, p.tools, p.stream && !p.enforces_tool_choice()),
        dec: StreamDecoder::default(),
        ids: Vec::new(),
        kept: 0,
        want_logprobs: p.logprobs,
        n_top_logprobs: p.top_logprobs as usize,
        want_prompt_logprobs: false,
        prompt_logprobs: Vec::new(),
        gen_cmpl_logprobs: Vec::new(),
        token_logprobs: Vec::new(),
        stream_logprobs: Vec::new(),
        max_tokens_total: max_new,
        ctx_limit: ctx,
        cont_seed: p.seed,
        cont_temperature: p.temperature,
        cont_top_p: p.top_p,
        cont_top_k: p.top_k,
        cont_flags: FLAG_KEEP
            | if p.seed.is_some() { FLAG_SEED } else { 0 }
            | if p.logprobs { FLAG_LOGPROBS } else { 0 }
            | if p.json_mode { FLAG_EXACT } else { 0 },
        has_visible_content: false,
        loop_guard_pivoted: false,
        pivot_pending: false,
        // W41_PIVOT_REASON_INIT + W41B_PIVOT_INIT
        pivot_reason: None,
        pivot_trim_keep: None,
        empty_pivot_retried: false,
        loop_guard_start: 0,
        cached_phase1: None,
        phase1_prefill_us: 0,
        phase1_queue_us: 0,
        phase1_decode_us: 0,
        gen_bytes: Vec::new(),
        gen_ends: Vec::new(),
        stopped: None,
        done: false,
        received_at,
        t0: Instant::now(),
        first_token: None,
    })
}

/// A request that may be answered: its prompt, the record --dump-dir keeps of it, and its pass at the
/// gate (none for a stream that waits there: it starts at once and waits inside).
pub(crate) struct Admitted {
    pub(crate) p: Prepared,
    pub(crate) req: Value,
    pub(crate) pass: Option<Pass>,
    pub(crate) received_at: Instant,
}

/// What every generating route does with an OpenAI-shaped request before it answers: video expanded,
/// the prompt rendered, the image budget held, and the gate. `record` is what --dump-dir writes as the
/// request (the client's own body when the route translated it), by default `req` itself.
pub(crate) async fn admit(app: &Arc<App>, mut req: Value, record: Option<Value>, received_at: Instant) -> Result<Admitted, ApiError> {
    let has_media = req.get("messages").and_then(Value::as_array).map_or(false, |ms| {
        ms.iter().any(|m| {
            m.get("content").and_then(Value::as_array).map_or(false, |parts| {
                parts.iter().any(|p| matches!(p.get("type").and_then(Value::as_str), Some("image_url" | "video_url" | "input_image")))
            })
        })
    });
    if let Err((lvl, avail_mib)) = app.pressure.check_admit(has_media) {
        return Err(ApiError::new(
            StatusCode::SERVICE_UNAVAILABLE,
            "memory_pressure",
            format!("server under unified-memory pressure ({}, {avail_mib} MiB available); retry shortly", lvl.as_str()),
        ));
    }
    if let Some(ms) = req.get("messages").and_then(Value::as_array) {
        for (i, m) in ms.iter().enumerate() {
            let role = m.get("role").and_then(Value::as_str).unwrap_or("");
            if role != "user" && role != "tool" {
                if let Some(parts) = m.get("content").and_then(Value::as_array) {
                    if has_nested_image_or_video_block(parts, true) {
                        return Err(ApiError::bad_request(format!(
                            "messages[{i}]: image/video content blocks are only supported in user or tool messages, not role {role:?}"
                        )));
                    }
                }
            }
        }
    }
    if let Err(e) = crate::video::expand(&mut req, app.cfg.vision_addr.as_deref()).await {
        return Err(if e.starts_with("cannot read") { ApiError::bad_request(e) } else { ApiError::new(StatusCode::SERVICE_UNAVAILABLE, "server_error", e) });
    }
    let mut p = prepare(&app.cfg, &req).map_err(ApiError::bad_request)?;
    hold_image_rows_or(&app.cfg, &app.image_rows, &mut p)?;
    // The parsed request is only read again by --dump-dir's record.
    let req = if app.cfg.dump_dir.is_some() { record.unwrap_or(req) } else { Value::Null };
    // While the engine is down (the ring lent to a job, or a restart) a request waits at the gate. A
    // stream that has to wait starts at once and carries comments meanwhile, so that its client's
    // timeout sees bytes; refused, it ends with an error event. Anything else waits here, refused with
    // 503 and Retry-After.
    if p.stream && !app.gate.open(app.engine.info().is_some()) {
        return Ok(Admitted { p, req, pass: None, received_at });
    }
    let pass = app.gate.enter(&app.engine).await.map_err(refused)?;
    Ok(Admitted { p, req, pass: Some(pass), received_at })
}

/// A non-streamed answer: everything the model said, and how it ended.
pub(crate) async fn collect(gen: &mut Gen) -> Result<(Vec<Delta>, End), ApiError> {
    let mut all = Vec::new();
    let mut out = Vec::new();
    loop {
        let end = gen.next(&mut out).await;
        all.append(&mut out);
        match end {
            None => continue,
            Some(Ok(end)) => return Ok((all, end)),
            Some(Err(e)) => {
                if e.starts_with("numerical_corruption") {
                    return Err(ApiError::new(StatusCode::SERVICE_UNAVAILABLE, "numerical_error", e));
                }
                return Err(ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "server_error", e));
            }
        }
    }
}

impl Prepared {
    fn enforces_tool_choice(&self) -> bool {
        self.named_tool.is_some() || !self.required_tools.is_empty()
    }
}

// Validate the entire turn before exposing any executable call, including over SSE.
async fn collect_chat(gen: &mut Gen, p: &Prepared) -> Result<(Vec<Delta>, End), ApiError> {
    let (deltas, end) = collect(gen).await?;
    if p.enforces_tool_choice() {
        let calls: Vec<_> = deltas.iter().filter_map(|d| match d {
            Delta::ToolCall(_, name, args) => Some((name, args)),
            _ => None,
        }).collect();
        let valid = !calls.is_empty() && calls.iter().all(|(name, args)| {
            let offered = p.named_tool.as_ref().map_or_else(
                || p.required_tools.contains(name),
                |expected| expected == *name,
            );
            offered && serde_json::from_str::<Value>(args).is_ok_and(|v| v.is_object())
        });
        if !valid || (p.named_tool.is_some() && calls.len() != 1) || gen.parser.truncated_tool_call() || !matches!(end.finish, Finish::ToolCalls) {
            return Err(ApiError::new(StatusCode::BAD_GATEWAY, "tool_choice_error", "model did not produce the requested tool_choice"));
        }
    }
    Ok((deltas, end))
}

async fn chat(State(app): State<Arc<App>>, headers: HeaderMap, body: Bytes) -> Response {
    let received_at = Instant::now();
    if let Err(e) = check_auth(&app, &headers) {
        return e.response();
    }
    let req: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => return bad_request(format!("invalid JSON: {e}")),
    };
    // A request with inline images is megabytes: each copy is freed when its last reader is done,
    // rather than held until the answer ends. The body's bytes are not needed once parsed.
    drop(body);
    let Admitted { p, req, pass, received_at } = match admit(&app, req, None, received_at).await {
        Ok(a) => a,
        Err(e) => return e.response(),
    };
    if p.stream {
        let wire = OpenAiWire { id: format!("chatcmpl-{}", app.random_hex(24)), created: now_secs(), include_usage: p.include_usage, app: app.clone() };
        return stream(app, p, req, pass, received_at, wire);
    }
    let mut gen = match start(&app, &p, pass.expect("a request that is not a stream has passed the gate"), received_at).await {
        Ok(g) => g,
        Err(e) => return e.response(),
    };
    dump(&app, &req, &p, &gen);
    let id = format!("chatcmpl-{}", app.random_hex(24));
    let created = now_secs();
    let model = app.cfg.model_name.clone();
    // non-streaming
    let (deltas, End { finish, usage, .. }) = match collect_chat(&mut gen, &p).await {
        Ok(x) => x,
        Err(e) => return e.response(),
    };
    let (mut reasoning, mut content, mut calls) = (String::new(), String::new(), Vec::new());
    for d in deltas {
        match d {
            Delta::Reasoning(s) => reasoning.push_str(&s),
            Delta::Content(s) => content.push_str(&s),
            Delta::ToolCall(_, name, args) => calls.push(tool_call_json(app.cfg.encoding, None, app.random_hex(24), &name, args)),
            Delta::ToolCallStart(_, _) | Delta::ToolCallArgs(_, _) | Delta::ToolCallEnd(_) => {}
        }
    }
    let mut message = json!({"role": "assistant",
        "content": if content.is_empty() && !calls.is_empty() { Value::Null } else { json!(content) }});
    if p.mode == ThinkingMode::Thinking {
        message["reasoning_content"] = json!(reasoning);
    }
    if !calls.is_empty() {
        message["tool_calls"] = Value::Array(calls);
    }
    let logprobs_val = if p.logprobs { json!({"content": gen.token_logprobs}) } else { Value::Null };
    let body = json!({"id": id, "object": "chat.completion", "created": created, "model": model,
        "choices": [{"index": 0, "message": message, "logprobs": logprobs_val, "finish_reason": finish.as_str()}],
        "usage": usage.json()});
    (StatusCode::OK, [("content-type", "application/json")], body.to_string()).into_response()
}

/// The request's record, with --dump-dir.
pub(crate) fn dump(app: &App, req: &Value, p: &Prepared, gen: &Gen) {
    if let Some(dir) = &app.cfg.dump_dir {
        let rec = json!({"request": req, "prompt": p.prompt, "ids": gen.prompt_ids, "session": gen.session_id, "req_id": gen.req_id});
        if let Err(e) = std::fs::write(dir.join(format!("{:06}.json", gen.req_id)), rec.to_string()) {
            eprintln!("dump: {e}");
        }
    }
}

/// How a streamed route writes SSE events from the shared `stream` driver.
pub(crate) trait Wire: Send + 'static {
    /// Emitted once the engine has accepted the request and its prompt token count is known.
    fn start(&mut self, prompt_tokens: usize) -> Vec<Event>;
    /// Emitted for each parsed piece of the model's output.
    fn delta(&mut self, d: Delta) -> Vec<Event>;
    /// Emitted with optional per-token logprobs when the client requested `logprobs: true`.
    fn delta_with_logprobs(&mut self, d: Delta, _lp: Option<Vec<Value>>) -> Vec<Event> {
        self.delta(d)
    }
    /// Emitted when generation ends cleanly.
    fn finish(&mut self, end: &End) -> Vec<Event>;
    /// Emitted if the stream fails while waiting at the gate, starting, or mid-generation.
    fn error(&mut self, e: &ApiError) -> Vec<Event>;
    /// What a stream sends when nothing else has been sent for KEEP_ALIVE.
    fn keep_alive(&self) -> KeepAlive {
        KeepAlive::new().interval(KEEP_ALIVE)
    }
}

/// OpenAI's chat.completion.chunk stream, ended by `[DONE]`.
struct OpenAiWire {
    app: Arc<App>,
    id: String,
    created: u64,
    include_usage: bool,
}

impl OpenAiWire {
    fn chunk(&self, delta: Value, logprobs: Value, finish: Option<&str>) -> Event {
        let v = json!({"id": self.id, "object": "chat.completion.chunk", "created": self.created, "model": self.app.cfg.model_name,
                       "choices": [{"index": 0, "delta": delta, "logprobs": logprobs, "finish_reason": finish}]});
        Event::default().data(v.to_string())
    }
}

impl Wire for OpenAiWire {
    fn start(&mut self, _prompt_tokens: usize) -> Vec<Event> {
        vec![self.chunk(json!({"role": "assistant", "content": ""}), Value::Null, None)]
    }
    fn delta(&mut self, d: Delta) -> Vec<Event> {
        self.delta_with_logprobs(d, None)
    }
    fn delta_with_logprobs(&mut self, d: Delta, lp: Option<Vec<Value>>) -> Vec<Event> {
        let delta = match d {
            Delta::Reasoning(s) => json!({"reasoning_content": s}),
            Delta::Content(s) => json!({"content": s}),
            Delta::ToolCall(i, name, args) => {
                json!({"tool_calls": [tool_call_json(self.app.cfg.encoding, Some(i), self.app.random_hex(24), &name, args)]})
            }
            Delta::ToolCallStart(i, name) => {
                json!({"tool_calls": [tool_call_json(self.app.cfg.encoding, Some(i), self.app.random_hex(24), &name, String::new())]})
            }
            Delta::ToolCallArgs(i, frag) => {
                json!({"tool_calls": [{"index": i, "function": {"arguments": frag}}]})
            }
            Delta::ToolCallEnd(_) => return Vec::new(),
        };
        let lp_val = match lp {
            Some(v) if !v.is_empty() => json!({"content": v}),
            _ => Value::Null,
        };
        vec![self.chunk(delta, lp_val, None)]
    }
    fn finish(&mut self, end: &End) -> Vec<Event> {
        let mut events = vec![self.chunk(json!({}), Value::Null, Some(end.finish.as_str()))];
        if self.include_usage {
            let v = json!({"id": self.id, "object": "chat.completion.chunk", "created": self.created,
                           "model": self.app.cfg.model_name, "choices": [], "usage": end.usage.json()});
            events.push(Event::default().data(v.to_string()));
        }
        events.push(Event::default().data("[DONE]"));
        events
    }
    fn error(&mut self, e: &ApiError) -> Vec<Event> {
        vec![Event::default().data(e.json().to_string()), Event::default().data("[DONE]")]
    }
}


// ------------------------------------------------------------------ DSFRONT_COMPLETIONS_W35
// OpenAI legacy /v1/completions (full fidelity prompt logprobs + Knapcio zero-copy token-ID fast path)
// and vLLM-shaped /tokenize & /detokenize.

fn cmpl_err(status: StatusCode, msg: impl Into<String>) -> Response {
    ApiError::new(status, "invalid_request_error", msg.into()).response()
}

/// Encode a logprob value for JSON: finite floats become JSON numbers; missing or non-finite values
/// become the string `"NaN"` (NEVER `null` for `i >= 1`, so fidelity harnesses count them as non_finite
/// instead of silently skipping `null`).
fn finite_or_nan(v: Option<f32>) -> Value {
    match v {
        Some(x) if x.is_finite() => json!(x),
        _ => Value::String("NaN".into()),
    }
}

/// Zero-copy deserializer for `/v1/completions` `prompt`: streams integer arrays directly into `Vec<u32>`
/// without allocating 262K intermediate `serde_json::Value` nodes (critical when `arbitrary_precision` is on).
#[derive(Debug, PartialEq)]
enum CmplPrompt {
    Str(String),
    Ids(Vec<u32>),
}

impl<'de> serde::Deserialize<'de> for CmplPrompt {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> serde::de::Visitor<'de> for V {
            type Value = CmplPrompt;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("a string, a list of token ids, or a one-element batch of either")
            }
            fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<Self::Value, E> {
                Ok(CmplPrompt::Str(v.to_owned()))
            }
            fn visit_string<E: serde::de::Error>(self, v: String) -> Result<Self::Value, E> {
                Ok(CmplPrompt::Str(v))
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                enum First {
                    Str(String),
                    Id(u32),
                    Ids(Vec<u32>),
                }
                impl<'de> serde::Deserialize<'de> for First {
                    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
                        struct FV;
                        impl<'de> serde::de::Visitor<'de> for FV {
                            type Value = First;
                            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                                f.write_str("a string, non-negative integer token id, or list of token ids")
                            }
                            fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<Self::Value, E> {
                                Ok(First::Str(v.to_owned()))
                            }
                            fn visit_string<E: serde::de::Error>(self, v: String) -> Result<Self::Value, E> {
                                Ok(First::Str(v))
                            }
                            fn visit_u64<E: serde::de::Error>(self, v: u64) -> Result<Self::Value, E> {
                                u32::try_from(v).map(First::Id).map_err(|_| E::custom("`prompt` token ids must be non-negative integers"))
                            }
                            fn visit_seq<B: serde::de::SeqAccess<'de>>(self, mut s: B) -> Result<Self::Value, B::Error> {
                                let mut ids = Vec::with_capacity(s.size_hint().unwrap_or(0));
                                while let Some(x) = s.next_element::<u32>()? {
                                    ids.push(x);
                                }
                                Ok(First::Ids(ids))
                            }
                        }
                        d.deserialize_any(FV)
                    }
                }
                let Some(first) = seq.next_element::<First>()? else {
                    return Ok(CmplPrompt::Ids(Vec::new()));
                };
                match first {
                    First::Str(s) => {
                        if seq.next_element::<serde::de::IgnoredAny>()?.is_some() {
                            return Err(serde::de::Error::custom("batched prompts are not supported (n prompts > 1)"));
                        }
                        Ok(CmplPrompt::Str(s))
                    }
                    First::Ids(ids) => {
                        if seq.next_element::<serde::de::IgnoredAny>()?.is_some() {
                            return Err(serde::de::Error::custom("batched prompts are not supported (n prompts > 1)"));
                        }
                        Ok(CmplPrompt::Ids(ids))
                    }
                    First::Id(first_id) => {
                        let mut ids = Vec::with_capacity(seq.size_hint().unwrap_or(0).saturating_add(1));
                        ids.push(first_id);
                        while let Some(x) = seq.next_element::<u32>()? {
                            ids.push(x);
                        }
                        Ok(CmplPrompt::Ids(ids))
                    }
                }
            }
        }
        d.deserialize_any(V)
    }
}

#[derive(serde::Deserialize)]
struct CmplStreamOptions {
    #[serde(default)]
    include_usage: Option<bool>,
}

#[derive(serde::Deserialize)]
struct CmplRequest {
    #[serde(default)]
    prompt: Option<CmplPrompt>,
    #[serde(default)]
    echo: Option<bool>,
    #[serde(default)]
    logprobs: Option<Value>,
    #[serde(default)]
    prompt_logprobs: Option<Value>,
    #[serde(default)]
    n: Option<Value>,
    #[serde(default)]
    max_tokens: Option<Value>,
    #[serde(default)]
    temperature: Option<Value>,
    #[serde(default)]
    top_p: Option<Value>,
    #[serde(default)]
    top_k: Option<Value>,
    #[serde(default)]
    seed: Option<Value>,
    #[serde(default)]
    stop: Option<Value>,
    #[serde(default)]
    stop_token_ids: Option<Value>,
    #[serde(default)]
    ignore_eos: Option<bool>,
    #[serde(default)]
    stream: Option<bool>,
    #[serde(default)]
    stream_options: Option<CmplStreamOptions>,
    #[serde(default)]
    add_special_tokens: Option<bool>,
    #[serde(default)]
    cache_salt: Option<Value>,
}

async fn tokenize(State(app): State<Arc<App>>, headers: HeaderMap, body: Bytes) -> Response {
    if let Err(e) = check_auth(&app, &headers) {
        return e.response();
    }
    let req: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => return bad_request(format!("invalid JSON: {e}")),
    };
    let Some(text) = req.get("prompt").and_then(Value::as_str).map(str::to_owned) else {
        return cmpl_err(StatusCode::BAD_REQUEST, "tokenize: `prompt` must be a string");
    };
    // Default add_special_tokens to false (no BOS prepended unless explicitly requested).
    let add_special = req.get("add_special_tokens").and_then(Value::as_bool).unwrap_or(false);
    let app2 = app.clone();
    let ids = match tokio::task::spawn_blocking(move || {
        let mut ids = app2.tok.encode_parallel(&text, app2.cfg.tokenize_threads);
        if add_special {
            if let Some(bos) = app2.tok.token_id(crate::encoding::BOS) {
                if ids.first() != Some(&bos) {
                    ids.insert(0, bos);
                }
            }
        }
        ids
    })
    .await
    {
        Ok(ids) => ids,
        Err(e) => return cmpl_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    };
    let max_len = app.engine.info().map_or(0, |i| i.max_context as u64);
    axum::Json(json!({"tokens": ids, "count": ids.len(), "max_model_len": max_len})).into_response()
}

async fn detokenize(State(app): State<Arc<App>>, headers: HeaderMap, body: Bytes) -> Response {
    if let Err(e) = check_auth(&app, &headers) {
        return e.response();
    }
    let req: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => return bad_request(format!("invalid JSON: {e}")),
    };
    let Some(arr) = req.get("tokens").and_then(Value::as_array) else {
        return cmpl_err(StatusCode::BAD_REQUEST, "detokenize: `tokens` must be an array of token ids");
    };
    let mut ids = Vec::with_capacity(arr.len());
    for v in arr {
        match v.as_u64() {
            Some(x) if x <= u32::MAX as u64 => ids.push(x as u32),
            _ => return cmpl_err(StatusCode::BAD_REQUEST, "detokenize: token ids must be non-negative integers"),
        }
    }
    axum::Json(json!({"prompt": app.tok.decode(&ids)})).into_response()
}

struct CompletionsWire {
    id: String,
    created: u64,
    include_usage: bool,
    echo_text: Option<String>,
    app: Arc<App>,
}

impl CompletionsWire {
    fn chunk(&self, text: &str, finish: Option<&str>) -> Event {
        let v = json!({"id": self.id, "object": "text_completion", "created": self.created,
                       "model": self.app.cfg.model_name,
                       "choices": [{"index": 0, "text": text, "logprobs": Value::Null, "finish_reason": finish}]});
        Event::default().data(v.to_string())
    }
}

impl Wire for CompletionsWire {
    fn start(&mut self, _prompt_tokens: usize) -> Vec<Event> {
        match self.echo_text.take() {
            Some(t) if !t.is_empty() => vec![self.chunk(&t, None)],
            _ => Vec::new(),
        }
    }
    fn delta(&mut self, d: Delta) -> Vec<Event> {
        match d {
            Delta::Reasoning(s) | Delta::Content(s) if !s.is_empty() => vec![self.chunk(&s, None)],
            _ => Vec::new(),
        }
    }
    fn finish(&mut self, end: &End) -> Vec<Event> {
        let mut events = vec![self.chunk("", Some(end.finish.as_str()))];
        if self.include_usage {
            let v = json!({"id": self.id, "object": "text_completion", "created": self.created,
                           "model": self.app.cfg.model_name, "choices": [], "usage": end.usage.json()});
            events.push(Event::default().data(v.to_string()));
        }
        events.push(Event::default().data("[DONE]"));
        events
    }
    fn error(&mut self, e: &ApiError) -> Vec<Event> {
        vec![Event::default().data(e.json().to_string()), Event::default().data("[DONE]")]
    }
}

async fn completions(State(app): State<Arc<App>>, headers: HeaderMap, body: Bytes) -> Response {
    let received_at = Instant::now();
    if let Err(e) = check_auth(&app, &headers) {
        return e.response();
    }
    let req: CmplRequest = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => return bad_request(format!("invalid JSON: {e}")),
    };
    drop(body);

    let echo = req.echo.unwrap_or(false);
    let cmpl_logprobs: Option<u32> = match req.logprobs.as_ref().filter(|v| !v.is_null()) {
        None | Some(Value::Bool(false)) => None,
        Some(Value::Bool(true)) => Some(1),
        Some(v) => match num_i64(v) {
            Some(0) if !echo => None,
            Some(n) if (0..=5).contains(&n) => Some(n as u32),
            _ => return cmpl_err(StatusCode::BAD_REQUEST, "`logprobs` must be an integer in 0..=5"),
        },
    };
    let req_prompt_logprobs: Option<u32> = match req.prompt_logprobs.as_ref().filter(|v| !v.is_null()) {
        None | Some(Value::Bool(false)) => None,
        Some(Value::Bool(true)) => Some(0),
        Some(v) => match num_i64(v) {
            Some(n) if (0..=5).contains(&n) => Some(n as u32),
            _ => return cmpl_err(StatusCode::BAD_REQUEST, "`prompt_logprobs` must be an integer in 0..=5"),
        },
    };
    let want_gen_lp = cmpl_logprobs.is_some();
    let top_logprobs = cmpl_logprobs.unwrap_or(0);
    let want_prompt_lp = (echo && want_gen_lp) || req_prompt_logprobs.is_some();

    if req.n.as_ref().filter(|v| !v.is_null()).is_some_and(|v| num_i64(v) != Some(1)) {
        return cmpl_err(StatusCode::BAD_REQUEST, "`n` other than 1 is not supported");
    }
    let stream_on = req.stream.unwrap_or(false);
    if stream_on && want_prompt_lp {
        return cmpl_err(StatusCode::BAD_REQUEST, "streaming is not supported with prompt logprobs");
    }
    let include_usage = req.stream_options.as_ref().and_then(|o| o.include_usage).unwrap_or(false);
    let max_tokens_raw = match req.max_tokens.as_ref().filter(|v| !v.is_null()) {
        None => 16u64,
        Some(v) => match num_i64(v) {
            Some(n) if n >= 0 => n as u64,
            _ => return cmpl_err(StatusCode::BAD_REQUEST, "`max_tokens` must be a non-negative integer"),
        },
    };
    if max_tokens_raw == 0 && !want_prompt_lp {
        return cmpl_err(StatusCode::BAD_REQUEST, "`max_tokens` must be >= 1 unless prompt logprobs are requested");
    }
    let max_tokens = max_tokens_raw.min(app.cfg.max_tokens_cap as u64) as u32;

    // Default add_special_tokens to false: DO NOT prepend BOS (matches reference counts 556 / 520 / 31,462).
    let add_special = req.add_special_tokens.unwrap_or(false);
    let Some(prompt_in) = req.prompt else {
        return cmpl_err(StatusCode::BAD_REQUEST, "`prompt` is required");
    };
    let (ids, text) = match prompt_in {
        CmplPrompt::Str(s) => {
            if s.is_empty() {
                return cmpl_err(StatusCode::BAD_REQUEST, "`prompt` is empty");
            }
            let app2 = app.clone();
            match tokio::task::spawn_blocking(move || {
                let mut ids = app2.tok.encode_parallel(&s, app2.cfg.tokenize_threads);
                if add_special {
                    if let Some(bos) = app2.tok.token_id(crate::encoding::BOS) {
                        if ids.first() != Some(&bos) {
                            ids.insert(0, bos);
                        }
                    }
                }
                (ids, s)
            })
            .await
            {
                Ok(x) => x,
                Err(e) => return cmpl_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
            }
        }
        CmplPrompt::Ids(ids) => {
            if ids.is_empty() {
                return cmpl_err(StatusCode::BAD_REQUEST, "`prompt` is empty");
            }
            // Knapcio zero-copy fast path: skip wasted app.tok.decode(&ids) unless echo == true.
            if echo {
                let app2 = app.clone();
                match tokio::task::spawn_blocking(move || {
                    let t = app2.tok.decode(&ids);
                    (ids, t)
                })
                .await
                {
                    Ok(x) => x,
                    Err(e) => return cmpl_err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
                }
            } else {
                (ids, String::new())
            }
        }
    };

    let stops: Vec<String> = match req.stop.as_ref() {
        Some(Value::String(s)) if !s.is_empty() => vec![s.clone()],
        Some(Value::Array(a)) => a.iter().filter_map(|x| x.as_str().map(str::to_owned)).filter(|s| !s.is_empty()).collect(),
        _ => Vec::new(),
    };
    let stop_ids: Vec<u32> = match req.stop_token_ids.as_ref() {
        Some(Value::Array(a)) => a.iter().filter_map(|v| num_i64(v).and_then(|x| u32::try_from(x).ok())).collect(),
        _ => Vec::new(),
    };
    let mut temperature = req.temperature.as_ref().filter(|v| !v.is_null()).and_then(num_f64).map_or(app.cfg.default_temperature, |t| t as f32);
    let mut top_p = req.top_p.as_ref().filter(|v| !v.is_null()).and_then(num_f64).map_or(1.0, |t| t as f32);
    if !(0.0..=100.0).contains(&temperature) || !(0.0..=1.0).contains(&top_p) {
        return cmpl_err(StatusCode::BAD_REQUEST, "temperature must be >= 0 and top_p in [0, 1]");
    }
    if top_p == 0.0 {
        temperature = 0.0;
        top_p = 1.0;
    }
    let top_k = req.top_k.as_ref().filter(|v| !v.is_null()).and_then(num_i64).filter(|&k| k > 0).map_or(0, |k| k as u32);
    let seed = req.seed.as_ref().filter(|v| !v.is_null()).and_then(num_i64).map(|s| s as u64);
    let cache_salt = match parse_cache_salt(req.cache_salt.as_ref()) {
        Ok(s) => s,
        Err(e) => return cmpl_err(StatusCode::BAD_REQUEST, e),
    };

    let p = Prepared {
        prompt: text,
        special_spans: None,
        mode: ThinkingMode::Chat,
        tools: false,
        named_tool: None,
        required_tools: Vec::new(),
        json_mode: false,
        stream: stream_on,
        include_usage,
        max_tokens,
        temperature,
        top_p,
        top_k,
        seed,
        logprobs: want_gen_lp && max_tokens > 0,
        top_logprobs: if want_gen_lp && max_tokens > 0 { top_logprobs } else { 0 },
        prompt_logprobs: want_prompt_lp,
        stops,
        stop_ids,
        ignore_eos: req.ignore_eos.unwrap_or(false),
        images: Vec::new(),
        rows_held: None,
        prediction: Vec::new(),
        prompt_ids: Some(ids),
        cache_salt,
    };
    let pass = if p.stream && !app.gate.open(app.engine.info().is_some()) {
        None
    } else {
        match app.gate.enter(&app.engine).await {
            Ok(pass) => Some(pass),
            Err(r) => return refused(r).response(),
        }
    };
    let id = format!("cmpl-{}", app.random_hex(24));
    let created = now_secs();
    if p.stream {
        let echo_text = if echo { Some(p.prompt.clone()) } else { None };
        let wire = CompletionsWire { id, created, include_usage: p.include_usage, echo_text, app: app.clone() };
        return stream(app, p, Value::Null, pass, received_at, wire);
    }
    let mut gen = match start(&app, &p, pass.expect("a request that is not a stream has passed the gate"), received_at).await {
        Ok(g) => g,
        Err(e) => return e.response(),
    };
    let (deltas, End { finish, usage, .. }) = match collect(&mut gen).await {
        Ok(x) => x,
        Err(e) => return e.response(),
    };
    let mut out = if echo {
        if !p.prompt.is_empty() { p.prompt.clone() } else { app.tok.decode(&gen.prompt_ids) }
    } else {
        String::new()
    };
    for d in deltas {
        if let Delta::Reasoning(s) | Delta::Content(s) = d {
            out.push_str(&s);
        }
    }

    let logprobs_val = if want_gen_lp {
        let n_prompt = if echo { gen.prompt_ids.len() } else { 0 };
        let cap = n_prompt + gen.gen_cmpl_logprobs.len();
        let mut tokens = Vec::with_capacity(cap);
        let mut token_logprobs = Vec::with_capacity(cap);
        let mut text_offset = Vec::with_capacity(cap);
        let mut top_lps = Vec::with_capacity(cap);
        let mut char_off: usize = 0;
        if echo {
            for (i, &tid) in gen.prompt_ids.iter().enumerate() {
                let tok_str = String::from_utf8_lossy(app.tok.token_bytes(tid)).into_owned();
                text_offset.push(char_off);
                char_off += tok_str.chars().count();
                if i == 0 {
                    token_logprobs.push(Value::Null);
                    top_lps.push(Value::Null);
                } else {
                    let lp_val = finite_or_nan(gen.prompt_logprobs.get(i).copied().flatten());
                    let mut m = Map::new();
                    m.insert(tok_str.clone(), lp_val.clone());
                    token_logprobs.push(lp_val);
                    top_lps.push(Value::Object(m));
                }
                tokens.push(tok_str);
            }
        }
        for (tid, lp, tops) in &gen.gen_cmpl_logprobs {
            let tok_str = String::from_utf8_lossy(app.tok.token_bytes(*tid)).into_owned();
            text_offset.push(char_off);
            char_off += tok_str.chars().count();
            let lp_val = finite_or_nan(Some(*lp));
            let mut m = Map::new();
            if !tops.is_empty() {
                for &(top_tid, top_lp) in tops {
                    let t_str = String::from_utf8_lossy(app.tok.token_bytes(top_tid)).into_owned();
                    m.insert(t_str, finite_or_nan(Some(top_lp)));
                }
            } else {
                m.insert(tok_str.clone(), lp_val.clone());
            }
            tokens.push(tok_str);
            token_logprobs.push(lp_val);
            top_lps.push(Value::Object(m));
        }
        json!({
            "tokens": tokens,
            "token_logprobs": token_logprobs,
            "text_offset": text_offset,
            "top_logprobs": top_lps,
        })
    } else {
        Value::Null
    };

    let mut choice = json!({
        "index": 0,
        "text": out,
        "logprobs": logprobs_val,
        "finish_reason": finish.as_str(),
    });
    if req_prompt_logprobs.is_some() {
        let mut pl_arr = Vec::with_capacity(gen.prompt_ids.len());
        for (i, &tid) in gen.prompt_ids.iter().enumerate() {
            if i == 0 {
                pl_arr.push(Value::Null);
            } else {
                let lp_val = finite_or_nan(gen.prompt_logprobs.get(i).copied().flatten());
                let mut slot = Map::new();
                slot.insert(tid.to_string(), json!({"logprob": lp_val}));
                pl_arr.push(Value::Object(slot));
            }
        }
        choice["prompt_logprobs"] = Value::Array(pl_arr);
    }

    axum::Json(json!({
        "id": id,
        "object": "text_completion",
        "created": created,
        "model": app.cfg.model_name,
        "choices": [choice],
        "usage": usage.json(),
    }))
    .into_response()
}

/// Send events in order; false once the client has gone.
async fn send_all(tx: &mpsc::Sender<Event>, events: Vec<Event>) -> bool {
    for e in events {
        if tx.send(e).await.is_err() {
            return false;
        }
    }
    true
}

fn sse_pace_ms(interval_ms: f64, cap_ms: f64) -> f64 {
    interval_ms.clamp(cap_ms.min(6.0), cap_ms)
}

/// A streamed answer, written by `wire`. Without a pass it waits at the gate first: the stream starts
/// at once with a comment saying why, and a refusal (the hold limit, a shutdown) is its error event.
/// Any stream gets the wire's keep-alive after KEEP_ALIVE without an event (waiting at the gate, or
/// for a long prefill).
pub(crate) fn stream<W: Wire>(app: Arc<App>, p: Prepared, req: Value, pass: Option<Pass>, received_at: Instant, mut wire: W) -> Response {
    let keep_alive = wire.keep_alive();
    let (tx, rx) = mpsc::channel::<Event>(256);
    tokio::spawn(async move {
        let pass = match pass {
            Some(pass) => pass,
            None => {
                let why = if app.gate.held() { "the ring is lent to a development job" } else { "the engine is not connected" };
                let note = format!("waiting for the engine ({why}), up to {} s", app.gate.hold_limit().as_secs());
                if tx.send(Event::default().comment(note)).await.is_err() {
                    return;
                }
                tokio::select! {
                    r = app.gate.enter(&app.engine) => match r {
                        Ok(pass) => pass,
                        Err(r) => {
                            send_all(&tx, wire.error(&refused(r))).await;
                            return;
                        }
                    },
                    _ = tx.closed() => return, // the client went away: counted out at the gate
                }
            }
        };
        // Dropping start stops waiting for the encoder. It cannot interrupt work already
        // running there or a synchronous engine submit. After submit, Gen owns cancellation.
        let mut gen = tokio::select! {
            biased;
            _ = tx.closed() => return,
            r = start(&app, &p, pass, received_at) => match r {
                Ok(g) => g,
                Err(e) => {
                    send_all(&tx, wire.error(&e)).await;
                    return;
                }
            },
        };
        dump(&app, &req, &p, &gen);
        if !send_all(&tx, wire.start(gen.prompt_ids.len())).await {
            return;
        }
        if p.enforces_tool_choice() {
            // Use complete calls, not incremental name/argument fragments. Keep cancellation live.
            let result = tokio::select! {
                _ = tx.closed() => return,
                result = collect_chat(&mut gen, &p) => result,
            };
            match result {
                Ok((deltas, end)) => {
                    for d in deltas {
                        if !send_all(&tx, wire.delta(d)).await {
                            return;
                        }
                    }
                    send_all(&tx, wire.finish(&end)).await;
                }
                Err(e) => { send_all(&tx, wire.error(&e)).await; }
            }
            return;
        }
        let pace_cap_ms: f64 = std::env::var("DSGB10_SSE_PACE_MS")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(24)
            .min(40) as f64;
        let max_hold = Duration::from_millis(35);
        let mut pending: std::collections::VecDeque<(Event, tokio::time::Instant)> = std::collections::VecDeque::new();
        let mut last_send: Option<tokio::time::Instant> = None;
        let mut last_step_at: Option<tokio::time::Instant> = None;
        let mut cur_burst: f64 = 0.0;
        let mut step_ema_ms: f64 = 38.0;
        let mut burst_ema: f64 = 2.0;
        let mut next_send: tokio::time::Instant = tokio::time::Instant::now();
        let mut out = Vec::new();
        let mut finished: Option<Result<End, String>> = None;
        let urgent_prefix_on = std::env::var("DSGB10_SSE_URGENT_PREFIX")
            .ok()
            .map(|v| v != "0")
            .unwrap_or(true);
        let mut urgent_remaining: usize = 0;
        let compute_deadline = |front_ts: tokio::time::Instant,
                                queue_len: usize,
                                prev_send: Option<tokio::time::Instant>,
                                s_ema: f64,
                                b_ema: f64| -> tokio::time::Instant {
            let now = tokio::time::Instant::now();
            let hard = front_ts + max_hold;
            let Some(prev) = prev_send else {
                return now;
            };
            let target_ms = if queue_len > 8 {
                2.0
            } else {
                sse_pace_ms(s_ema / b_ema.max(1.0), pace_cap_ms)
            };
            // Bounded 1-event reserve: when only 1 event is queued and steps are slow (>28 ms),
            // allow a modest half-step cushion (still strictly capped by `hard = front_ts + 35 ms`)
            // so singleton steps don't expose raw 40-50 ms GPU gaps.
            let desired = if queue_len == 1 && s_ema > 28.0 {
                prev + Duration::from_secs_f64((target_ms * 1.15).min(pace_cap_ms) / 1e3)
            } else {
                prev + Duration::from_secs_f64(target_ms / 1e3)
            };
            desired.min(hard)
        };
        loop {
            // If stream is finished, flush all pending events immediately without pacing.
            if let Some(end) = finished.take() {
                while let Some((ev, _)) = pending.pop_front() {
                    if tx.send(ev).await.is_err() {
                        return;
                    }
                }
                match end {
                    Ok(end) => {
                        send_all(&tx, wire.finish(&end)).await;
                    }
                    Err(e) => {
                        send_all(&tx, wire.error(&ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "server_error", e))).await;
                    }
                }
                break;
            }
            if pace_cap_ms <= 0.0 {
                let end = tokio::select! {
                    biased;
                    _ = tx.closed() => return,
                    end = gen.next(&mut out) => end,
                };
                let mut lp_once = if gen.want_logprobs && !gen.stream_logprobs.is_empty() {
                    Some(std::mem::take(&mut gen.stream_logprobs))
                } else {
                    None
                };
                for d in out.drain(..) {
                    let lp = if matches!(d, Delta::Content(_)) { lp_once.take() } else { None };
                    if !send_all(&tx, wire.delta_with_logprobs(d, lp)).await {
                        return;
                    }
                }
                if end.is_some() {
                    finished = end;
                }
                continue;
            }
            // Due-sender priority: if the front event's deadline has already passed (or urgent prefix active), send it before polling gen.
            if !pending.is_empty() && (urgent_remaining > 0 || tokio::time::Instant::now() >= next_send) {
                if let Some((ev, _)) = pending.pop_front() {
                    if tx.send(ev).await.is_err() {
                        return;
                    }
                    let sent_at = tokio::time::Instant::now();
                    last_send = Some(sent_at);
                    urgent_remaining = urgent_remaining.saturating_sub(1);
                    if urgent_remaining > 0 {
                        next_send = sent_at;
                    } else if let Some((_, front_ts)) = pending.front() {
                        next_send = compute_deadline(*front_ts, pending.len(), last_send, step_ema_ms, burst_ema);
                    }
                    continue;
                }
            }
            tokio::select! {
                biased;
                _ = tx.closed() => return, // client disconnected: drop gen to cancel immediately
                _ = tokio::time::sleep_until(next_send), if !pending.is_empty() => {
                    if let Some((ev, _)) = pending.pop_front() {
                        if tx.send(ev).await.is_err() {
                            return;
                        }
                        let sent_at = tokio::time::Instant::now();
                        last_send = Some(sent_at);
                        urgent_remaining = urgent_remaining.saturating_sub(1);
                        if urgent_remaining > 0 {
                            next_send = sent_at;
                        } else if let Some((_, front_ts)) = pending.front() {
                            next_send = compute_deadline(*front_ts, pending.len(), last_send, step_ema_ms, burst_ema);
                        }
                    }
                }
                end = gen.next(&mut out) => {
                    let now = tokio::time::Instant::now();
                    let mut lp_once = if gen.want_logprobs && !gen.stream_logprobs.is_empty() {
                        Some(std::mem::take(&mut gen.stream_logprobs))
                    } else {
                        None
                    };
                    let mut urgent = false;
                    let mut added = 0usize;
                    for d in out.drain(..) {
                        let is_tool_start = matches!(d, Delta::ToolCallStart(_, _));
                        let lp = if matches!(d, Delta::Content(_)) { lp_once.take() } else { None };
                        for ev in wire.delta_with_logprobs(d, lp) {
                            pending.push_back((ev, now));
                            added += 1;
                        }
                        if is_tool_start {
                            urgent = true;
                            if urgent_prefix_on {
                                urgent_remaining = pending.len();
                            }
                        }
                    }
                    if added > 0 {
                        match last_step_at {
                            Some(prev) => {
                                let dt_ms = now.saturating_duration_since(prev).as_secs_f64() * 1e3;
                                if dt_ms > 8.0 {
                                    // New verify step arrived; update paired EMAs (ignore prefill pauses >120 ms).
                                    if dt_ms <= 120.0 {
                                        step_ema_ms = 0.8 * step_ema_ms + 0.2 * dt_ms;
                                        if cur_burst > 0.0 {
                                            burst_ema = 0.8 * burst_ema + 0.2 * cur_burst;
                                        }
                                    }
                                    cur_burst = added as f64;
                                    last_step_at = Some(now);
                                } else {
                                    cur_burst += added as f64;
                                }
                            }
                            None => {
                                last_step_at = Some(now);
                                cur_burst = added as f64;
                            }
                        }
                        if last_send.is_none() || urgent || urgent_remaining > 0 {
                            // FIFO urgent flush: flush all queued events up to and including urgent start.
                            next_send = now;
                        } else if let Some((_, front_ts)) = pending.front() {
                            next_send = compute_deadline(*front_ts, pending.len(), last_send, step_ema_ms, burst_ema);
                        }
                    }
                    if end.is_some() {
                        finished = end;
                    }
                }
            }
        }
    });
    let stream = tokio_stream::wrappers::ReceiverStream::new(rx);
    let stream = futures_util::StreamExt::map(stream, Ok::<_, Infallible>);
    Sse::new(stream).keep_alive(keep_alive).into_response()
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[test]
    fn sse_pacing_respects_caps_below_the_usual_floor() {
        for cap in [0.0, 1.0, 5.0, 6.0, 24.0, 40.0] {
            assert_eq!(sse_pace_ms(2.0, cap), cap.min(6.0));
            assert_eq!(sse_pace_ms(19.0, cap), cap.min(19.0));
            assert_eq!(sse_pace_ms(50.0, cap), cap);
        }
    }

    #[test]
    fn context_share_holds_prompt_and_tokens_until_dropped() {
        let gauge = Arc::new(AtomicU64::new(0));
        let mut a = ContextShare::new(&gauge, 10);
        let b = ContextShare::new(&gauge, 5);
        a.grow(3);
        assert_eq!(gauge.load(Ordering::Relaxed), 18);
        drop(b);
        assert_eq!(gauge.load(Ordering::Relaxed), 13, "a request leaves exactly its own share");
        let mut slot = Some(a);
        slot.take();
        assert_eq!(gauge.load(Ordering::Relaxed), 0, "taking the share at DONE releases it");
    }

    pub(crate) fn cfg() -> ServerConfig {
        ServerConfig {
            model_name: "m".into(),
            api_key: None,
            max_tokens_cap: 32768,
            prediction: true,
            prediction_max: 65536,
            default_effort: 75,
            encoding: Encoding::V41,
            default_thinking: false,
            default_temperature: 1.0,
            default_top_p: 0.95,
            loop_guard: None,
            thinking_reserve_min: 0,
            // W41_TEST_CFG_INIT
            thinking_reserve_tools_min: 0,
            tokenize_threads: 1,
            dump_dir: None,
            hold: Duration::from_secs(600),
            vision_addr: None,
            max_image_rows: crate::vision::DEFAULT_MAX_IMAGE_ROWS,
            max_body_bytes: DEFAULT_MAX_BODY_BYTES,
            max_image_rows_in_flight: crate::vision::DEFAULT_MAX_IMAGE_ROWS_IN_FLIGHT,
            table_max_sessions: 256,
            table_max_tokens: 16 << 20,
        }
    }

    #[test]
    fn predictions() {
        let m = json!([{"role": "user", "content": "hi"}]);
        let p = |pred: Value| prepare(&cfg(), &json!({"messages": m, "prediction": pred})).unwrap().prediction;
        assert_eq!(p(json!({"type": "content", "content": "abc"})), vec!["abc".to_string()]);
        assert_eq!(
            p(json!({"type": "content", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": ""}, {"type": "text", "text": "b"}]})),
            vec!["a".to_string(), "b".to_string()]
        );
        // anything else is no prediction, never an error
        for bad in [
            json!(null),
            json!("text"),
            json!(7),
            json!([1, 2]),
            json!({}),
            json!({"type": "content"}),
            json!({"type": "content", "content": 5}),
            json!({"type": "content", "content": ""}),
            json!({"type": "other", "content": "abc"}),
            json!({"content": "abc"}),
            json!({"type": "content", "content": [{"type": "image", "text": "a"}]}),
            json!({"type": "content", "content": [{"type": "text"}]}),
            json!({"type": "content", "content": ["a"]}),
            json!({"type": "content", "content": {"text": "a"}}),
        ] {
            assert!(p(bad.clone()).is_empty(), "{bad}");
        }
        // off (the default): the field is ignored
        let mut c = cfg();
        c.prediction = false;
        let off = prepare(&c, &json!({"messages": m, "prediction": {"type": "content", "content": "abc"}})).unwrap();
        assert!(off.prediction.is_empty());
        assert!(prepare(&cfg(), &json!({"messages": m})).unwrap().prediction.is_empty());
    }

    #[test]
    fn efforts() {
        for &(name, budget) in EFFORT_LEVELS {
            assert_eq!(effort_budget(Some(&json!(name)), 75).unwrap(), budget.unwrap_or(75));
        }
        for (v, want) in [(json!(30), 30), (json!(0.5), 50), (json!(80.0), 80)] {
            assert_eq!(effort_budget(Some(&v), 75).unwrap(), want);
        }
        for v in [json!("banana"), json!("4o"), json!(""), json!("0"), json!("101"), json!(true), json!(0), json!(101), json!(-5), json!(1.5e3)] {
            let e = effort_budget(Some(&v), 75).expect_err(&v.to_string());
            assert!(e.contains(&format!("invalid reasoning_effort {v};")), "the message quotes what was sent: {e}");
        }
    }

    /// What this server answered before the validation, for every input it took: the same budget now.
    #[test]
    fn efforts_keep_their_earlier_values() {
        for (v, want) in [
            (json!("low"), 50),
            (json!("medium"), 75),
            (json!("high"), 75),
            (json!("xhigh"), 75),
            (json!("max"), 100),
            (json!("HIGH"), 75),
            (json!(" Max "), 100),
            (json!(40), 40),
            (json!("40"), 40),
            (json!(1), 1),
            (json!(100), 100),
            (json!(0.5), 50),
            (json!(80.0), 80),
            (json!("0.5"), 50),
            (json!("1"), 100),
            (json!(1.0), 100),
        ] {
            assert_eq!(effort_budget(Some(&v), 75).unwrap(), want, "{v}");
        }
        // medium is the server's default effort (--effort), as before
        assert_eq!(effort_budget(Some(&json!("medium")), 60).unwrap(), 60);
        assert_eq!(effort_budget(None, 60).unwrap(), 60);
        // the new names
        assert_eq!(effort_budget(Some(&json!("none")), 75).unwrap(), 0);
        assert_eq!(effort_budget(Some(&json!("minimal")), 75).unwrap(), 1);
        assert_eq!(effort_budget(Some(&json!("ultra")), 75).unwrap(), 95);
        // through a request, at the top level and through the aliases, in the prompt the model sees
        for encoding in [Encoding::V41, Encoding::V41_1017] {
            let cfg = ServerConfig { encoding, ..cfg() };
            for (v, want) in [(json!("low"), 50), (json!("medium"), 75), (json!("xhigh"), 75), (json!(40), 40), (json!("40"), 40), (json!(0.3), 30)] {
                for field in ["top", "template", "reasoning"] {
                    let mut r = request();
                    match field {
                        "top" => r["reasoning_effort"] = v.clone(),
                        "template" => r["chat_template_kwargs"] = json!({"thinking": true, "reasoning_effort": v}),
                        _ => r["reasoning"] = json!({"effort": v}),
                    }
                    let p = prepare(&cfg, &r).unwrap_or_else(|e| panic!("{field} {v}: {e}"));
                    assert_eq!(p.mode, ThinkingMode::Thinking, "{field} {v}");
                    assert!(p.prompt.contains(&format!("Reasoning Effort: {want} ")), "{field} {v}");
                }
            }
        }
    }

    fn named_request() -> Value {
        let mut r = request();
        r["tools"] = json!([
            {"type":"function","function":{"name":"other_tool"}},
            {"type":"function","function":{"name":"get_time"}}
        ]);
        r["tool_choice"] = json!({"type":"function","function":{"name":"get_time"}});
        r
    }

    #[test]
    fn named_choice_prompt() {
        let mut r = named_request();
        let p = prepare(&cfg(), &r).unwrap();
        assert!(!p.prompt.contains("other_tool"));
        assert!(p.prompt.contains("must call get_time"));
        let mut unsupported = r.clone();
        unsupported["stream"] = json!(true);
        unsupported["logprobs"] = json!(true);
        assert!(prepare(&cfg(), &unsupported).is_err());
        for bad in [json!(false), json!({}), json!({"type":"function","function":{"name":"unknown"}})] {
            r["tool_choice"] = bad;
            assert!(prepare(&cfg(), &r).is_err());
        }
        r["tool_choice"] = json!("auto");
        assert!(prepare(&cfg(), &r).unwrap().prompt.contains("other_tool"));
        r["tool_choice"] = json!("none");
        assert!(!prepare(&cfg(), &r).unwrap().prompt.contains("get_time"));
    }

    fn request() -> Value {
        json!({"messages": [{"role": "user", "content": "hi"}]})
    }

    /// A server started with --thinking.
    fn cfg_thinking() -> ServerConfig {
        ServerConfig { default_thinking: true, ..cfg() }
    }

    #[test]
    fn thinking_is_off_unless_asked() {
        for encoding in [Encoding::V41, Encoding::V41_1017] {
            // the server default: a request with no thinking field is answered in chat mode
            let cfg = ServerConfig { encoding, ..cfg() };
            let p = prepare(&cfg, &request()).unwrap();
            assert_eq!(p.mode, ThinkingMode::Chat);
            assert!(!p.prompt.contains("Reasoning Effort:") && !p.prompt.ends_with("<think>"));
            // a request can still ask for it
            let mut r = request();
            r["reasoning_effort"] = json!("high");
            assert_eq!(prepare(&cfg, &r).unwrap().mode, ThinkingMode::Thinking);
            let mut r = request();
            r["chat_template_kwargs"] = json!({"thinking": true});
            assert_eq!(prepare(&cfg, &r).unwrap().mode, ThinkingMode::Thinking);
            // --thinking makes it the server-wide default, and a request can still switch it off
            let cfg = ServerConfig { encoding, ..cfg_thinking() };
            assert_eq!(prepare(&cfg, &request()).unwrap().mode, ThinkingMode::Thinking);
            let mut r = request();
            r["reasoning_effort"] = json!("none");
            assert_eq!(prepare(&cfg, &r).unwrap().mode, ThinkingMode::Chat);
        }
    }

    #[test]
    fn default_thinking_and_named_efforts() {
        for encoding in [Encoding::V41, Encoding::V41_1017] {
            let mut cfg = cfg_thinking();
            cfg.encoding = encoding;
            let p = prepare(&cfg, &request()).unwrap();
            assert_eq!(p.mode, ThinkingMode::Thinking);
            assert!(p.prompt.contains("Reasoning Effort: 75 "));
            assert!(p.prompt.ends_with("<think>"));
            for &(name, budget) in EFFORT_LEVELS {
                let mut r = request();
                r["reasoning_effort"] = json!(name);
                let p = prepare(&cfg, &r).unwrap();
                if name == "none" {
                    assert_eq!(p.mode, ThinkingMode::Chat);
                    assert!(!p.prompt.contains("Reasoning Effort:"));
                    assert!(!p.prompt.ends_with("<think>"));
                } else {
                    let budget = budget.unwrap_or(cfg.default_effort);
                    assert_eq!(p.mode, ThinkingMode::Thinking);
                    assert!(p.prompt.contains(&format!("Reasoning Effort: {budget} ")), "{name}");
                }
            }
        }
    }

    #[test]
    fn effort_validation_and_precedence() {
        for bad in [json!("banana"), json!("hihg"), json!(""), json!(true), json!(0), json!(101), json!([]), json!({})] {
            let mut r = request();
            r["reasoning_effort"] = bad;
            r["chat_template_kwargs"] = json!({"thinking": false});
            let error = prepare(&cfg(), &r).err().expect("invalid API effort must fail even with thinking off");
            assert!(error.contains("allowed values: none, minimal, low, medium, high, xhigh, ultra, max"));
        }
        let mut r = request();
        r["reasoning_effort"] = json!("none");
        r["chat_template_kwargs"] = json!({"thinking": true, "reasoning_effort": "max"});
        assert_eq!(prepare(&cfg(), &r).unwrap().mode, ThinkingMode::Chat);
        // an explicit off-switch wins over an effort, as it always did
        r["reasoning_effort"] = json!("minimal");
        r["chat_template_kwargs"] = json!({"thinking": false});
        assert_eq!(prepare(&cfg(), &r).unwrap().mode, ThinkingMode::Chat);
        assert_eq!(prepare(&cfg_thinking(), &r).unwrap().mode, ThinkingMode::Chat);
        r["chat_template_kwargs"] = json!({"reasoning_effort": "banana"});
        assert!(prepare(&cfg(), &r).is_err());
    }

    #[test]
    fn thinking_field_is_honoured() {
        let with = |cfg: &ServerConfig, extra: Value| {
            let mut r = request();
            r.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
            prepare(cfg, &r)
        };
        for cfg in [cfg(), cfg_thinking()] {
            // disabled switches thinking off whatever the server default, and whatever else asks for it
            for off in [
                json!({"thinking": {"type": "disabled"}}),
                json!({"thinking": false}),
                json!({"thinking": {"type": "disabled"}, "reasoning_effort": "high"}),
                json!({"thinking": {"type": "disabled"}, "chat_template_kwargs": {"thinking": true}}),
                json!({"thinking": {"type": "disabled"}, "reasoning": {"enabled": true, "effort": "max"}}),
                // and so does every other off-switch, against the request's own "enabled"
                json!({"thinking": {"type": "enabled"}, "reasoning_effort": "none"}),
                json!({"thinking": {"type": "enabled"}, "chat_template_kwargs": {"thinking": false}}),
                json!({"thinking": true, "chat_template_kwargs": {"enable_thinking": false}}),
                json!({"thinking": true, "reasoning": {"enabled": false}}),
            ] {
                let p = with(&cfg, off.clone()).unwrap();
                assert_eq!(p.mode, ThinkingMode::Chat, "{off}");
                assert!(!p.prompt.contains("Reasoning Effort:") && !p.prompt.ends_with("<think>"), "{off}");
            }
            // enabled switches it on, at the default effort or the one the request names
            for (on, budget) in [
                (json!({"thinking": {"type": "enabled"}}), 75),
                (json!({"thinking": true}), 75),
                (json!({"thinking": {"type": "enabled", "budget_tokens": 2048}}), 75),
                (json!({"thinking": {"type": "enabled"}, "reasoning_effort": "max"}), 100),
                (json!({"thinking": {"type": "enabled"}, "chat_template_kwargs": {"reasoning_effort": 40}}), 40),
            ] {
                let p = with(&cfg, on.clone()).unwrap();
                assert_eq!(p.mode, ThinkingMode::Thinking, "{on}");
                assert!(p.prompt.contains(&format!("Reasoning Effort: {budget} ")) && p.prompt.ends_with("<think>"), "{on}");
            }
            // no opinion: the server default
            for auto in [json!({"thinking": {"type": "auto"}}), json!({"thinking": {"type": "adaptive"}}), json!({"thinking": null}), json!({"thinking": {}})] {
                let want = if cfg.default_thinking { ThinkingMode::Thinking } else { ThinkingMode::Chat };
                assert_eq!(with(&cfg, auto.clone()).unwrap().mode, want, "{auto}");
            }
            // a typo fails loudly instead of being ignored
            for bad in [json!({"thinking": {"type": "banana"}}), json!({"thinking": "sometimes"}), json!({"thinking": 1}), json!({"thinking": {"type": true}})] {
                let e = with(&cfg, bad.clone()).err().unwrap_or_else(|| panic!("{bad} must fail"));
                assert!(e.contains("allowed values: enabled, disabled, auto"), "{e}");
            }
        }
    }

    /// main's rule before this branch (f211791), copied as it was: whether a request thinks and the
    /// effort written into its prompt. It never refused a value, and it did not read `thinking`.
    fn main_rule(cfg: &ServerConfig, req: &Value) -> (bool, i64) {
        fn effort_budget(v: Option<&Value>, default: i64) -> i64 {
            match v {
                Some(Value::String(s)) => match s.trim().to_ascii_lowercase().as_str() {
                    "low" => 50,
                    "high" | "xhigh" => 75,
                    "max" => 100,
                    t => t.parse::<f64>().ok().map_or(default, |f| effort_budget(Some(&json!(f)), default)),
                },
                Some(n @ Value::Number(_)) => {
                    let s = n.as_number().unwrap().to_string();
                    let f = num_f64(n).unwrap_or(f64::NAN);
                    if !s.contains(['.', 'e', 'E']) {
                        let i = f as i64;
                        if (1..=100).contains(&i) {
                            i
                        } else {
                            default
                        }
                    } else if (0.0..=1.0).contains(&f) {
                        ((f * 100.0).round() as i64).clamp(1, 100)
                    } else if (1.0..=100.0).contains(&f) {
                        f.round() as i64
                    } else {
                        default
                    }
                }
                _ => default,
            }
        }
        let r = req.as_object().unwrap();
        let ctk = r.get("chat_template_kwargs").and_then(Value::as_object);
        let reasoning = r.get("reasoning").and_then(Value::as_object);
        let top_effort = r.get("reasoning_effort").filter(|v| !v.is_null());
        let thinking = if let Some(v) = ctk.and_then(|c| c.get("thinking")).filter(|v| !v.is_null()) {
            truthy(Some(v))
        } else if let Some(v) = ctk.and_then(|c| c.get("enable_thinking")).filter(|v| !v.is_null()) {
            truthy(Some(v))
        } else if let Some(e) = top_effort.or_else(|| reasoning.and_then(|x| x.get("effort")).filter(|v| !v.is_null())) {
            e.as_str() != Some("none")
        } else if let Some(v) = reasoning.and_then(|x| x.get("enabled")).filter(|v| !v.is_null()) {
            truthy(Some(v))
        } else {
            cfg.default_thinking
        };
        let effort_src = ctk
            .and_then(|c| c.get("reasoning_effort"))
            .filter(|v| !v.is_null())
            .or(top_effort)
            .or_else(|| reasoning.and_then(|x| x.get("effort").or_else(|| x.get("reasoning_effort"))).filter(|v| !v.is_null()));
        (thinking, effort_budget(effort_src, cfg.default_effort))
    }

    /// Every combination of the fields that say whether and how much to think, each with the values main
    /// took, under each server default: the answer is main's (same mode, same effort in the prompt),
    /// with the two rules that are new and nothing else:
    ///   1. an explicit off-switch always wins (main let some on-switches win over some off-switches);
    ///   2. the request's own `thinking` field, which main did not read, is a switch.
    /// In particular a request that main answered without thinking is still answered without thinking,
    /// unless it carries `thinking` enabled, and a request without an off-switch and without the
    /// `thinking` field is answered exactly as on main.
    #[test]
    fn thinking_and_effort_as_on_main_for_every_combination() {
        let field = [None, Some(json!({"type": "enabled"})), Some(json!({"type": "disabled"})), Some(json!(true)), Some(json!(false)), Some(json!({"type": "auto"}))];
        let flags = [None, Some(true), Some(false)];
        let template_efforts = [None, Some(json!(40)), Some(json!("none")), Some(json!("high"))];
        let top_efforts = [
            None, Some(Value::Null), Some(json!("none")), Some(json!("low")), Some(json!("medium")), Some(json!("high")), Some(json!("xhigh")),
            Some(json!("max")), Some(json!("HIGH")), Some(json!(" Max ")), Some(json!(40)), Some(json!("40")), Some(json!(0.5)), Some(json!(1)),
            Some(json!(100)), Some(json!(80.0)), Some(json!("1")),
        ];
        let reasonings = [
            None, Some(json!({"enabled": true})), Some(json!({"enabled": false})), Some(json!({"effort": "high"})), Some(json!({"effort": "none"})),
            Some(json!({"reasoning_effort": "low"})), Some(json!({"reasoning_effort": "none"})), Some(json!({"effort": null, "reasoning_effort": 30})),
            Some(json!({"enabled": true, "effort": "max"})), Some(json!({"enabled": false, "effort": "max"})),
        ];
        let is_none = |v: &Value| v.as_str() == Some("none");
        let (mut cases, mut same_as_main, mut off_won, mut field_on, mut main_chat) = (0, 0, 0, 0, 0);
        for (default_thinking, default_effort) in [(false, 75), (true, 75), (false, 60), (true, 60)] {
            let cfg = ServerConfig { default_thinking, default_effort, ..cfg() };
            for f in &field {
                for t in flags {
                    for e in flags {
                        for te in &template_efforts {
                            for top in &top_efforts {
                                for re in &reasonings {
                                    let mut r = request();
                                    let mut ctk = serde_json::Map::new();
                                    if let Some(t) = t {
                                        ctk.insert("thinking".into(), json!(t));
                                    }
                                    if let Some(e) = e {
                                        ctk.insert("enable_thinking".into(), json!(e));
                                    }
                                    if let Some(te) = te {
                                        ctk.insert("reasoning_effort".into(), te.clone());
                                    }
                                    if !ctk.is_empty() {
                                        r["chat_template_kwargs"] = Value::Object(ctk);
                                    }
                                    if let Some(top) = top {
                                        r["reasoning_effort"] = top.clone();
                                    }
                                    if let Some(re) = re {
                                        r["reasoning"] = re.clone();
                                    }
                                    // what main answered: it saw everything but the `thinking` field
                                    let (main_thinks, main_effort) = main_rule(&cfg, &r);
                                    if let Some(f) = f {
                                        r["thinking"] = f.clone();
                                    }
                                    // the request's explicit off-switches, read off the request itself
                                    let off = matches!(f, Some(v) if *v == json!(false) || v["type"] == "disabled")
                                        || t == Some(false)
                                        || e == Some(false)
                                        || te.as_ref().is_some_and(is_none)
                                        || top.as_ref().is_some_and(is_none)
                                        || re.as_ref().is_some_and(|re| re["enabled"] == json!(false) || is_none(&re["effort"]) || is_none(&re["reasoning_effort"]));
                                    let on_by_field = matches!(f, Some(v) if *v == json!(true) || v["type"] == "enabled");
                                    let want = !off && (main_thinks || on_by_field);
                                    let p = prepare(&cfg, &r).unwrap_or_else(|e| panic!("main took {r}; now: {e}"));
                                    assert_eq!(p.mode == ThinkingMode::Thinking, want, "{r} (server default {default_thinking}); main thinking: {main_thinks}");
                                    if want {
                                        assert!(p.prompt.contains(&format!("Reasoning Effort: {main_effort} ")) && p.prompt.ends_with("<think>"), "{r}: main's effort is {main_effort}");
                                    } else {
                                        assert!(!p.prompt.contains("Reasoning Effort:") && !p.prompt.ends_with("<think>"), "{r}");
                                    }
                                    // the guarantees, spelled out
                                    if !main_thinks && !on_by_field {
                                        assert_eq!(p.mode, ThinkingMode::Chat, "main answered {r} without thinking");
                                        main_chat += 1;
                                    }
                                    if want == main_thinks {
                                        same_as_main += 1;
                                    } else if main_thinks {
                                        assert!(off, "{r}: thinking on main, chat now, with no off-switch in the request");
                                        off_won += 1;
                                    } else {
                                        assert!(on_by_field && !off, "{r}: chat on main, thinking now, without `thinking` enabled");
                                        field_on += 1;
                                    }
                                    if f.is_none() && !off {
                                        assert_eq!(want, main_thinks, "{r}: no off-switch and no `thinking` field");
                                    }
                                    cases += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
        assert_eq!(cases, 4 * 6 * 3 * 3 * 4 * 17 * 10);
        assert_eq!(cases, same_as_main + off_won + field_on);
        assert!(same_as_main > cases / 2 && off_won > 0 && field_on > 0 && main_chat > 0, "{cases} {same_as_main} {off_won} {field_on} {main_chat}");
    }

    /// The intended differences from main for values, apart from the two rules above: a value that is
    /// not an effort returns 400 wherever it is sent (main fell back to the default silently), and the
    /// new names have their own value (main read `minimal` and `ultra` as unknown: the default, 75).
    #[test]
    fn what_differs_from_main_is_a_400_or_a_new_name() {
        let cfg = cfg();
        for bad in [json!("banana"), json!("hihg"), json!(""), json!("0"), json!("101"), json!(0), json!(101), json!(-5), json!(true), json!([]), json!({})] {
            for place in ["top", "template", "reasoning.effort", "reasoning.reasoning_effort"] {
                // also next to an off-switch, and where another field's effort is the one used
                for extra in [json!({}), json!({"thinking": false}), json!({"thinking": true, "reasoning_effort": "max"})] {
                    let mut r = request();
                    r["chat_template_kwargs"] = extra.clone();
                    match place {
                        "top" => r["reasoning_effort"] = bad.clone(),
                        "template" => r["chat_template_kwargs"]["reasoning_effort"] = bad.clone(),
                        "reasoning.effort" => r["reasoning"] = json!({"effort": bad}),
                        _ => r["reasoning"] = json!({"reasoning_effort": bad}),
                    }
                    if place == "template" && extra.get("reasoning_effort").is_some() {
                        continue;
                    }
                    let _ = main_rule(&cfg, &r); // main answered it
                    let e = prepare(&cfg, &r).err().unwrap_or_else(|| panic!("{r} must be refused"));
                    assert!(e.starts_with("invalid reasoning_effort ") && e.contains("allowed values: none, minimal, low, medium, high, xhigh, ultra, max"), "{e}");
                }
            }
        }
        for (name, now) in [("minimal", 1), ("ultra", 95)] {
            let mut r = request();
            r["reasoning_effort"] = json!(name);
            assert_eq!(main_rule(&cfg, &r), (true, 75));
            let p = prepare(&cfg, &r).unwrap();
            assert!(p.mode == ThinkingMode::Thinking && p.prompt.contains(&format!("Reasoning Effort: {now} ")), "{name}");
        }
        // `none` switches off in any case and with spaces (main: only the exact lower-case word)
        let mut r = request();
        r["reasoning_effort"] = json!(" None ");
        assert_eq!(main_rule(&cfg_thinking(), &r).0, true);
        assert_eq!(prepare(&cfg_thinking(), &r).unwrap().mode, ThinkingMode::Chat);
    }

    #[test]
    fn thinking_aliases_remain_supported() {
        for alias in [
            json!({"chat_template_kwargs": {"thinking": false}}),
            json!({"chat_template_kwargs": {"enable_thinking": false}}),
            json!({"chat_template_kwargs": {"thinking": true, "reasoning_effort": "none"}}),
            json!({"reasoning": {"enabled": false}}),
            json!({"reasoning": {"effort": "none"}}),
            json!({"reasoning": {"reasoning_effort": "none"}}),
        ] {
            let mut r = request();
            r.as_object_mut().unwrap().extend(alias.as_object().unwrap().clone());
            assert_eq!(prepare(&cfg_thinking(), &r).unwrap().mode, ThinkingMode::Chat, "{r}");
        }
        let mut r = request();
        r["reasoning_effort"] = Value::Null;
        assert_eq!(prepare(&cfg_thinking(), &r).unwrap().mode, ThinkingMode::Thinking);
        let cfg = cfg();
        assert_eq!(prepare(&cfg, &request()).unwrap().mode, ThinkingMode::Chat);
        r["reasoning"] = json!({"effort": "low"});
        assert_eq!(prepare(&cfg, &r).unwrap().mode, ThinkingMode::Thinking);
    }

    #[test]
    fn image_count_boundary() {
        let mut cfg = cfg();
        cfg.vision_addr = Some("127.0.0.1:18950".into());
        let image = json!({"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}});
        let mut r = json!({"messages": [{"role": "user", "content": "hi"}]});
        r["messages"][0]["content"] = json!(vec![image.clone(); 100]);
        assert_eq!(prepare(&cfg, &r).unwrap().images.len(), 100);
        r["messages"][0]["content"] = json!(vec![image; 101]);
        assert_eq!(prepare(&cfg, &r).err().unwrap(), "at most 100 images per request");
    }

    #[test]
    fn prepare_like_the_kit() {
        let req: Value = serde_json::from_str(
            r#"{"messages": [{"role": "developer", "content": "be brief"}, {"role": "user", "content": [{"type": "text", "text": "hi"}]}],
                "tools": [{"type": "function", "function": {"parameters": {"type": "object"}, "name": "f", "extra": 1}}],
                "chat_template_kwargs": {"thinking": true, "reasoning_effort": "max"}, "max_tokens": 100000, "stop": "x"}"#,
        )
        .unwrap();
        let p = prepare(&cfg(), &req).unwrap();
        assert!(p.prompt.starts_with("<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 100 (range 1-100"));
        assert!(p.prompt.contains("be brief\n\n## Tools"));
        assert!(p.prompt.contains("{\"name\": \"f\", \"parameters\": {\"type\": \"object\"}}"));
        assert!(p.prompt.ends_with("<｜User｜>hi<｜Assistant｜><think>"));
        assert_eq!((p.max_tokens, p.tools, p.mode), (32768, true, ThinkingMode::Thinking));
        assert_eq!(p.stops, vec!["x".to_string()]);
    }

    fn image_request(n: usize) -> Value {
        let image = json!({"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}});
        json!({"messages": [{"role": "user", "content": vec![image; n]}]})
    }

    #[test]
    fn image_rows_in_flight_are_limited() {
        use crate::vision::{RowsInFlight, DEFAULT_MAX_IMAGE_ROWS_IN_FLIGHT, MAX_IMAGE_ROWS};
        let mut cfg = cfg();
        cfg.vision_addr = Some("127.0.0.1:18950".into());
        assert_eq!(cfg.max_image_rows_in_flight, 80_000, "the default: two requests at the default request cap");
        let budget = RowsInFlight::new(DEFAULT_MAX_IMAGE_ROWS_IN_FLIGHT);
        // a request with images holds the most they can take: 1100 rows each, at most the request cap
        let mut one = prepare(&cfg, &image_request(1)).unwrap();
        hold_image_rows(&cfg, &budget, &mut one).map_err(|_| ()).unwrap();
        assert_eq!(budget.in_flight(), MAX_IMAGE_ROWS);
        let mut a = prepare(&cfg, &image_request(100)).unwrap();
        hold_image_rows(&cfg, &budget, &mut a).map_err(|_| ()).unwrap();
        assert_eq!(budget.in_flight(), MAX_IMAGE_ROWS + 40_000);
        drop(one);
        // two full requests fit; the third is refused at once: 429, Retry-After, and it holds nothing
        let mut b = prepare(&cfg, &image_request(40)).unwrap();
        hold_image_rows(&cfg, &budget, &mut b).map_err(|_| ()).unwrap();
        assert_eq!(budget.in_flight(), 80_000);
        for n in [1, 40, 100] {
            let mut c = prepare(&cfg, &image_request(n)).unwrap();
            let refusal = hold_image_rows(&cfg, &budget, &mut c).unwrap_err();
            assert_eq!(refusal.status(), StatusCode::TOO_MANY_REQUESTS);
            assert_eq!(refusal.headers()["retry-after"], "5");
            assert!(c.rows_held.is_none());
        }
        assert_eq!(budget.in_flight(), 80_000);
        // a text request is never counted or refused, however full the budget is
        let mut text = prepare(&cfg, &json!({"messages": [{"role": "user", "content": "hi"}]})).unwrap();
        assert!(hold_image_rows(&cfg, &budget, &mut text).is_ok() && text.rows_held.is_none());
        assert_eq!(budget.in_flight(), 80_000);
        // once the encoder has answered, a request holds what its images take, and others fit again
        a.rows_held.as_ref().unwrap().shrink_to(38_300);
        assert_eq!(budget.in_flight(), 78_300);
        let mut d = prepare(&cfg, &image_request(1)).unwrap();
        hold_image_rows(&cfg, &budget, &mut d).map_err(|_| ()).unwrap();
        assert_eq!(budget.in_flight(), 79_400);
        // a request that ends (answered, failed, or its client gone: the request is dropped) gives its rows back
        drop(a);
        drop(b);
        drop(d);
        assert_eq!(budget.in_flight(), 0);
    }

    #[tokio::test]
    async fn the_refusal_for_rows_in_flight_reads_as_an_api_error() {
        let mut cfg = cfg();
        cfg.vision_addr = Some("127.0.0.1:18950".into());
        let budget = crate::vision::RowsInFlight::new(40_000);
        let mut a = prepare(&cfg, &image_request(40)).unwrap();
        hold_image_rows(&cfg, &budget, &mut a).map_err(|_| ()).unwrap();
        let mut b = prepare(&cfg, &image_request(3)).unwrap();
        let refusal = hold_image_rows(&cfg, &budget, &mut b).unwrap_err();
        let body = axum::body::to_bytes(refusal.into_body(), 1 << 20).await.unwrap();
        let v: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(v["error"]["code"], 429);
        assert_eq!(v["error"]["type"], "rate_limit_error");
        let msg = v["error"]["message"].as_str().unwrap();
        assert!(msg.contains("hold 40000 of 40000 image tokens (--max-image-rows-in-flight)") && msg.contains("3 images and video frames may take up to 3300"), "{msg}");
    }

    /// POST a body of `len` bytes to a route that takes its body the way the chat route does, behind
    /// the body limit `max`: the HTTP status.
    async fn post_status(max: usize, len: usize) -> u16 {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let routes: Router = body_limit(Router::new().route("/v1/chat/completions", post(|body: Bytes| async move { body.len().to_string() })), max);
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = l.local_addr().unwrap();
        let server = tokio::spawn(async move { axum::serve(l, routes).await.unwrap() });
        let mut s = tokio::net::TcpStream::connect(addr).await.unwrap();
        let head = format!("POST /v1/chat/completions HTTP/1.1\r\nhost: x\r\ncontent-type: application/json\r\ncontent-length: {len}\r\nconnection: close\r\n\r\n");
        s.write_all(head.as_bytes()).await.unwrap();
        let _ = s.write_all(&vec![b' '; len]).await; // the server may answer 413 and close before it is all sent
        let mut reply = Vec::new();
        let _ = s.read_to_end(&mut reply).await;
        server.abort();
        let reply = String::from_utf8_lossy(&reply);
        reply.split_whitespace().nth(1).and_then(|c| c.parse().ok()).unwrap_or_else(|| panic!("no status in {reply:?}"))
    }

    #[tokio::test]
    async fn body_over_the_limit_is_413() {
        assert_eq!(DEFAULT_MAX_BODY_BYTES, 64 << 20, "the default stays at 64 MiB; --max-body-mb raises it");
        assert_eq!(cfg().max_body_bytes, DEFAULT_MAX_BODY_BYTES);
        // a small limit, so the test moves kilobytes: at the limit passes, one byte over is refused
        assert_eq!(post_status(4096, 4096).await, 200);
        assert_eq!(post_status(4096, 4097).await, 413);
        assert_eq!(post_status(4096, 1 << 20).await, 413);
        // the limit follows the setting
        assert_eq!(post_status(2 << 20, 1 << 20).await, 200);
    }

    #[test]
    fn tool_payload_preserves_nested_function_namespace() {
        let t = json!({
            "type": "function",
            "function": {"name": "search", "namespace": "web", "description": "Find pages"}
        });
        let p = tool_payload(&t).unwrap();
        assert_eq!(p["function"]["namespace"], json!("web"));
        assert_eq!(p["function"]["name"], json!("search"));
    }

    #[test]
    fn cmpl_prompt_zero_copy_deserialization() {
        let s: CmplRequest = serde_json::from_str(r#"{"prompt": "hello world"}"#).unwrap();
        assert_eq!(s.prompt, Some(CmplPrompt::Str("hello world".into())));
        let ids: CmplRequest = serde_json::from_str(r#"{"prompt": [10, 20, 30]}"#).unwrap();
        assert_eq!(ids.prompt, Some(CmplPrompt::Ids(vec![10, 20, 30])));
        let sb: CmplRequest = serde_json::from_str(r#"{"prompt": ["only one"]}"#).unwrap();
        assert_eq!(sb.prompt, Some(CmplPrompt::Str("only one".into())));
        let ib: CmplRequest = serde_json::from_str(r#"{"prompt": [[1, 2, 3]]}"#).unwrap();
        assert_eq!(ib.prompt, Some(CmplPrompt::Ids(vec![1, 2, 3])));
        assert!(serde_json::from_str::<CmplRequest>(r#"{"prompt": ["a", "b"]}"#).is_err());
        assert!(serde_json::from_str::<CmplRequest>(r#"{"prompt": [[1], [2]]}"#).is_err());
    }

    #[test]
    fn finite_or_nan_never_emits_null() {
        assert_eq!(finite_or_nan(Some(-1.25)), json!(-1.25f32));
        assert_eq!(finite_or_nan(None), json!("NaN"));
        assert_eq!(finite_or_nan(Some(f32::NAN)), json!("NaN"));
        assert_eq!(finite_or_nan(Some(f32::INFINITY)), json!("NaN"));
        assert_eq!(finite_or_nan(Some(f32::NEG_INFINITY)), json!("NaN"));
    }

    fn test_byte_tokenizer() -> Arc<Tokenizer> {
        let vocab: std::collections::HashMap<_, _> = crate::tokenizer::bytes_to_unicode()
            .into_iter()
            .enumerate()
            .map(|(id, c)| (c.to_string(), id))
            .collect();
        let tok = Tokenizer::from_json(
            &json!({
                "model": {"type": "BPE", "vocab": vocab, "merges": []},
                "added_tokens": [
                    {"id": 256, "content": crate::encoding::BOS, "special": true, "normalized": false},
                    {"id": 257, "content": crate::encoding::EOS, "special": true, "normalized": false},
                    {"id": 258, "content": crate::encoding::THINK_START, "special": true, "normalized": false},
                    {"id": 259, "content": crate::encoding::THINK_END, "special": true, "normalized": false},
                    {"id": 260, "content": crate::encoding::USER_SP, "special": true, "normalized": false},
                    {"id": 261, "content": crate::encoding::ASSISTANT_SP, "special": true, "normalized": false},
                    {"id": 262, "content": crate::encoding::DSML, "special": true, "normalized": false},
                ]
            })
            .to_string(),
        )
        .unwrap();
        Arc::new(tok)
    }

    #[tokio::test]
    async fn required_choice_response() {
        let tok = test_byte_tokenizer();
        let sock = std::env::temp_dir().join(format!("dsfront-required-{}.sock", std::process::id()));
        let mock = tokio::spawn(crate::mock::run(crate::mock::MockConfig {
            socket: sock.clone(), tok: tok.clone(), delay: Duration::ZERO,
            prefill_tok_per_s: 0.0, max_context: 8192,
        }));
        let engine = EngineClient::start(sock.clone());
        assert!(engine.wait_connected(Duration::from_secs(3)).await.is_some());
        let app = App::new(cfg(), tok, engine);
        let frozen: Value = serde_json::from_str(include_str!("mode_required.fixture.json")).unwrap();
        assert!(prepare(&cfg(), &frozen).is_ok(), "exact frozen request rejected");
        let mut empty = frozen.clone();
        empty["tools"] = json!([]);
        assert!(prepare(&cfg(), &empty).is_err());
        for stream in [false, true] {
            for (input, expected) in [
                ("hi", None), ("MOCK_TOOL unoffered {}", None),
                ("MOCK_TOOL get_weather {\"city\":\"Oslo\"}", Some("get_weather")),
                ("MOCK_TOOL get_time {\"city\":\"Oslo\"}", Some("get_time")),
            ] {
                let mut r = frozen.clone();
                r["stream"] = json!(stream);
                r["messages"][0]["content"] = json!(input);
                let resp = chat(State(app.clone()), HeaderMap::new(), Bytes::from(r.to_string())).await;
                assert_eq!(resp.status(), if stream || expected.is_some() { StatusCode::OK } else { StatusCode::BAD_GATEWAY });
                let bytes = axum::body::to_bytes(resp.into_body(), 1 << 20).await.unwrap();
                let body = std::str::from_utf8(&bytes).unwrap();
                if let Some(name) = expected {
                    assert!(body.contains(&format!("\"name\":\"{name}\"")) && body.contains("\"finish_reason\":\"tool_calls\""), "{body}");
                } else {
                    assert!(body.contains("tool_choice_error"), "{body}");
                    assert!(!body.contains("\"tool_calls\":") && !body.contains("\"finish_reason\":\"stop\""), "{body}");
                }
            }
        }
        mock.abort();
        let _ = std::fs::remove_file(sock);
    }

    #[tokio::test]
    async fn named_choice_response() {
        let tok = test_byte_tokenizer();
        let sock = std::env::temp_dir().join(format!("dsfront-choice-{}.sock", std::process::id()));
        let mock = tokio::spawn(crate::mock::run(crate::mock::MockConfig {
            socket: sock.clone(), tok: tok.clone(), delay: Duration::ZERO,
            prefill_tok_per_s: 0.0, max_context: 8192,
        }));
        let engine = EngineClient::start(sock.clone());
        assert!(engine.wait_connected(Duration::from_secs(3)).await.is_some());
        let app = App::new(cfg(), tok, engine);
        for stream in [false, true] {
            for input in ["hi", "MOCK_TOOL other_tool {}", "MOCK_TOOL get_time {}"] {
                let mut r = named_request();
                r["stream"] = json!(stream);
                r["messages"][0]["content"] = json!(input);
                let resp = chat(State(app.clone()), HeaderMap::new(), Bytes::from(r.to_string())).await;
                let status = resp.status();
                let bytes = axum::body::to_bytes(resp.into_body(), 1 << 20).await.unwrap();
                let body = std::str::from_utf8(&bytes).unwrap();
                if input.contains("get_time") {
                    assert!(body.contains("\"name\":\"get_time\"") && body.contains("\"finish_reason\":\"tool_calls\""), "{body}");
                } else {
                    assert!(body.contains("tool_choice") && body.contains("\"error\""), "{body}");
                    assert!(!body.contains("other_tool") && !body.contains("\"finish_reason\":\"stop\""));
                    assert!(stream || status.is_server_error());
                }
            }
        }
        mock.abort();
        let _ = std::fs::remove_file(sock);
    }

    #[tokio::test]
    async fn completions_fidelity_echo_prompt_logprobs_and_zero_copy_replay() {
        let tok = test_byte_tokenizer();
        let sock = std::env::temp_dir().join(format!("dsfront-w35-mock-{}-{}.sock", std::process::id(), now_secs()));
        let _ = std::fs::remove_file(&sock);
        let mock_cfg = crate::mock::MockConfig {
            socket: sock.clone(),
            tok: tok.clone(),
            delay: Duration::ZERO,
            prefill_tok_per_s: 0.0,
            max_context: 4096,
        };
        let mock_task = tokio::spawn(async move {
            let _ = crate::mock::run(mock_cfg).await;
        });
        tokio::time::sleep(Duration::from_millis(50)).await;
        let engine = EngineClient::start(sock.clone());
        assert!(engine.wait_connected(Duration::from_secs(3)).await.is_some());
        let app = App::new(cfg(), tok.clone(), engine);

        let post_cmpl = |app: Arc<App>, payload: Value| async move {
            let resp = completions(State(app), HeaderMap::new(), Bytes::from(payload.to_string())).await;
            let status = resp.status();
            let body = axum::body::to_bytes(resp.into_body(), 1 << 20).await.unwrap();
            let v: Value = serde_json::from_slice(&body).unwrap();
            (status, v)
        };

        // 1. Primary SparkModelBench echo mode: echo=true, logprobs=1, max_tokens=1, no BOS added
        let prompt_str = "Hello fidelity prompt scoring!";
        let expected_n = tok.encode(prompt_str).len();
        let (st, v) = post_cmpl(
            app.clone(),
            json!({"prompt": prompt_str, "echo": true, "logprobs": 1, "max_tokens": 1, "temperature": 0}),
        )
        .await;
        assert_eq!(st, StatusCode::OK, "{v}");
        assert_eq!(v["usage"]["prompt_tokens"].as_u64(), Some(expected_n as u64));
        assert_eq!(v["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64(), Some(0));
        assert!(v["choices"][0]["text"].as_str().unwrap().starts_with(prompt_str));
        let lps = v["choices"][0]["logprobs"]["token_logprobs"].as_array().unwrap();
        assert_eq!(lps.len(), expected_n + 1);
        assert!(lps[0].is_null(), "position 0 must be null");
        for (i, item) in lps.iter().enumerate().skip(1) {
            assert!(item.as_f64().is_some_and(f64::is_finite), "slot {i} must be finite, got {item}");
        }
        assert_eq!(app.sessions.lock().unwrap().len(), 0, "prompt logprobs session must be abandoned on Done");

        // 2. Fallback vLLM mode + max_tokens=0: prompt_logprobs=0, max_tokens=0
        let (st2, v2) = post_cmpl(
            app.clone(),
            json!({"prompt": prompt_str, "prompt_logprobs": 0, "max_tokens": 0, "temperature": 0}),
        )
        .await;
        assert_eq!(st2, StatusCode::OK, "{v2}");
        assert_eq!(v2["usage"]["prompt_tokens"].as_u64(), Some(expected_n as u64));
        assert_eq!(v2["usage"]["completion_tokens"].as_u64(), Some(0));
        let pl = v2["choices"][0]["prompt_logprobs"].as_array().unwrap();
        assert_eq!(pl.len(), expected_n);
        assert!(pl[0].is_null());
        for (i, slot) in pl.iter().enumerate().skip(1) {
            let obj = slot.as_object().unwrap();
            assert_eq!(obj.len(), 1, "slot {i} must be a 1-entry dict");
            let lp = obj.values().next().unwrap()["logprob"].as_f64().unwrap();
            assert!(lp.is_finite() && lp < 0.0);
        }
        assert_eq!(app.sessions.lock().unwrap().len(), 0);

        // 3. Knapcio zero-copy raw token-ID cold + warm replay (echo=false)
        let raw_ids: Vec<u32> = tok.encode(&"replay token id prefix ".repeat(10));
        assert!(raw_ids.len() > 80);
        let (st3, v3) = post_cmpl(app.clone(), json!({"prompt": raw_ids, "max_tokens": 1, "temperature": 0})).await;
        assert_eq!(st3, StatusCode::OK, "{v3}");
        assert_eq!(v3["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64(), Some(0));
        let (st4, v4) = post_cmpl(app.clone(), json!({"prompt": raw_ids, "max_tokens": 1, "temperature": 0})).await;
        assert_eq!(st4, StatusCode::OK, "{v4}");
        assert!(
            v4["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap() >= (raw_ids.len() - 1) as u64,
            "warm token-ID replay must reuse prefix: {v4}"
        );

        mock_task.abort();
        let _ = std::fs::remove_file(&sock);
    }

    #[tokio::test]
    async fn loop_guard_short_visible_no_abort_and_think_pivots_once() {
        use crate::protocol::{read_frame, Done, Frame, HelloEngine, Tokens, VERSION};
        use tokio::io::AsyncWriteExt;
        use tokio::net::UnixListener;

        let tok = test_byte_tokenizer();
        let sock = std::env::temp_dir().join(format!("dsfront-w35-lg-{}-{}.sock", std::process::id(), now_secs()));
        let _ = std::fs::remove_file(&sock);
        let listener = UnixListener::bind(&sock).unwrap();

        // Scripted fake rank-0 engine supporting:
        // - req 1 (short visible, max_tokens=400): emits 70 identical 'A' tokens -> must NOT be cancelled
        // - req 2 (long visible, max_tokens=2048): emits identical 'A' tokens -> MUST be cancelled by LoopGuard
        // - req 3 (<think> loop): phase 1 emits 64 identical 'x' tokens -> cancelled, then phase 2 receives
        //   prompt ending with </think>\n and emits visible "42" + EOS!
        let fake_engine = tokio::spawn(async move {
            let (stream, _) = listener.accept().await.unwrap();
            let (mut rd, mut wr) = stream.into_split();
            let (ty, payload) = read_frame(&mut rd).await.unwrap().unwrap();
            assert!(matches!(Frame::decode(ty, &payload, |_| 0).unwrap(), Frame::Hello { .. }));
            let hello = Frame::HelloEngine(HelloEngine {
                version: VERSION,
                max_context: 4096,
                vocab_size: 300,
                eos_id: 257,
                max_sessions: 16,
                name: "fake-lg".into(),
            });
            wr.write_all(&hello.encode()).await.unwrap();

            // Helper to read next Submit (skipping any Release)
            async fn next_submit(rd: &mut tokio::net::unix::OwnedReadHalf) -> Submit {
                loop {
                    let (ty, payload) = read_frame(rd).await.unwrap().unwrap();
                    match Frame::decode(ty, &payload, |_| 0).unwrap() {
                        Frame::Submit(s) => return s,
                        Frame::Release { .. } | Frame::Cancel { .. } => continue,
                        other => panic!("unexpected frame: {other:?}"),
                    }
                }
            }

            // Req 1: short visible (max_tokens=400) -> 70 identical 'A' (65) + EOS (257)
            let s1 = next_submit(&mut rd).await;
            assert_eq!(s1.max_new_tokens, 400);
            wr.write_all(&Frame::Tokens(Tokens { req_id: s1.req_id, ids: vec![b'A' as u32; 70], logprobs: None, top: None }).encode()).await.unwrap();
            wr.write_all(&Frame::Tokens(Tokens { req_id: s1.req_id, ids: vec![257], logprobs: None, top: None }).encode()).await.unwrap();
            wr.write_all(&Frame::Done(Done {
                req_id: s1.req_id, reason: DoneReason::Stop, prompt_tokens: s1.prompt.len() as u32,
                cached_tokens: 0, completion_tokens: 71, queue_us: 0, prefill_us: 1, decode_us: 1, error: String::new(),
            }).encode()).await.unwrap();

            // Req 2: long visible (max_tokens=2048) -> 64 identical 'B' (66), wait for Cancel, send Done(Cancelled)
            let s2 = next_submit(&mut rd).await;
            assert_eq!(s2.max_new_tokens, 2048);
            wr.write_all(&Frame::Tokens(Tokens { req_id: s2.req_id, ids: vec![b'B' as u32; 64], logprobs: None, top: None }).encode()).await.unwrap();
            let (ty, payload) = read_frame(&mut rd).await.unwrap().unwrap();
            assert!(matches!(Frame::decode(ty, &payload, |_| 0).unwrap(), Frame::Cancel { req_id } if req_id == s2.req_id));
            wr.write_all(&Frame::Done(Done {
                req_id: s2.req_id, reason: DoneReason::Cancelled, prompt_tokens: s2.prompt.len() as u32,
                cached_tokens: 0, completion_tokens: 64, queue_us: 0, prefill_us: 1, decode_us: 1, error: String::new(),
            }).encode()).await.unwrap();

            // Req 3 phase 1: thinking loop -> 64 identical 'x' (120), wait for Cancel, send Done(Cancelled)
            let s3a = next_submit(&mut rd).await;
            wr.write_all(&Frame::Tokens(Tokens { req_id: s3a.req_id, ids: vec![b'x' as u32; 64], logprobs: None, top: None }).encode()).await.unwrap();
            let (ty, payload) = read_frame(&mut rd).await.unwrap().unwrap();
            assert!(matches!(Frame::decode(ty, &payload, |_| 0).unwrap(), Frame::Cancel { req_id } if req_id == s3a.req_id));
            wr.write_all(&Frame::Done(Done {
                req_id: s3a.req_id, reason: DoneReason::Cancelled, prompt_tokens: s3a.prompt.len() as u32,
                cached_tokens: 0, completion_tokens: 64, queue_us: 0, prefill_us: 1, decode_us: 1, error: String::new(),
            }).encode()).await.unwrap();

            // Req 3 phase 2: pivoted continuation on same session_id ending with </think> (259) + '\n' (10)
            let s3b = next_submit(&mut rd).await;
            assert_eq!(s3b.session_id, s3a.session_id, "pivot must continue on the same session_id");
            assert_eq!(s3b.prompt[s3b.prompt.len() - 2..], [259, b'\n' as u32], "pivot must append </think>\\n");
            wr.write_all(&Frame::Tokens(Tokens { req_id: s3b.req_id, ids: vec![b'4' as u32, b'2' as u32, 257], logprobs: None, top: None }).encode()).await.unwrap();
            wr.write_all(&Frame::Done(Done {
                req_id: s3b.req_id, reason: DoneReason::Stop, prompt_tokens: s3b.prompt.len() as u32,
                cached_tokens: s3b.prompt.len() as u32 - 2, completion_tokens: 3, queue_us: 0, prefill_us: 1, decode_us: 1, error: String::new(),
            }).encode()).await.unwrap();
        });

        let engine = EngineClient::start(sock.clone());
        assert!(engine.wait_connected(Duration::from_secs(3)).await.is_some());
        let mut scfg = cfg();
        scfg.loop_guard = Some(LoopGuard::default());
        let app = App::new(scfg, tok.clone(), engine);

        // Req 1: short visible (max_tokens=400) -> completes all 70 'A's without LoopGuard abort
        let p1 = prepare(&app.cfg, &json!({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 400})).unwrap();
        let pass1 = app.gate.enter(&app.engine).await.unwrap();
        let mut g1 = start(&app, &p1, pass1, Instant::now()).await.unwrap_or_else(|e| panic!("{}", e.message));
        let (d1, e1) = collect(&mut g1).await.unwrap_or_else(|e| panic!("{}", e.message));
        let txt1: String = d1.into_iter().filter_map(|d| if let Delta::Content(s) = d { Some(s) } else { None }).collect();
        assert_eq!(txt1.len(), 70);
        assert_eq!(e1.finish, Finish::Stop);

        // Req 2: long visible (max_tokens=2048) -> aborted at 64 'B's
        let p2 = prepare(&app.cfg, &json!({"messages": [{"role": "user", "content": "hi2"}], "max_tokens": 2048})).unwrap();
        let pass2 = app.gate.enter(&app.engine).await.unwrap();
        let mut g2 = start(&app, &p2, pass2, Instant::now()).await.unwrap_or_else(|e| panic!("{}", e.message));
        let (_d2, e2) = collect(&mut g2).await.unwrap_or_else(|e| panic!("{}", e.message));
        assert_eq!(e2.finish, Finish::Stop);
        assert_eq!(e2.usage.completion, 64);

        // Req 3: thinking loop -> pivots once to </think>\n and produces visible "42"!
        let p3 = prepare(&app.cfg, &json!({
            "messages": [{"role": "user", "content": "compute"}],
            "thinking": {"type": "enabled"},
            "max_tokens": 512
        }))
        .unwrap();
        let pass3 = app.gate.enter(&app.engine).await.unwrap();
        let mut g3 = start(&app, &p3, pass3, Instant::now()).await.unwrap_or_else(|e| panic!("{}", e.message));
        let (d3, e3) = collect(&mut g3).await.unwrap_or_else(|e| panic!("{}", e.message));
        let mut reas = String::new();
        let mut vis = String::new();
        for d in d3 {
            match d {
                Delta::Reasoning(s) => reas.push_str(&s),
                Delta::Content(s) => vis.push_str(&s),
                _ => {}
            }
        }
        assert_eq!(reas.len(), 64, "reasoning before pivot preserved");
        assert_eq!(vis, "42", "visible answer after </think> pivot emitted cleanly");
        assert_eq!(e3.finish, Finish::Stop);

        fake_engine.await.unwrap();
        let _ = std::fs::remove_file(&sock);
    }

    #[test]
    fn non_user_image_blocks_rejected_with_400() {
        let mut scfg = cfg();
        scfg.vision_addr = Some("127.0.0.1:18950".into());
        scfg.encoding = Encoding::V41_1214;
        let img_url = json!({"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}});
        let img_raw = json!({"type": "image", "url": "data:image/png;base64,AAAA"});
        for role in ["system", "developer", "assistant", "latest_reminder"] {
            for blk in [&img_url, &img_raw] {
                let req = json!({
                    "messages": [
                        {"role": role, "content": [blk.clone()]},
                        {"role": "user", "content": "describe"}
                    ]
                });
                let err = prepare(&scfg, &req).err().expect(&format!("role={role} with {blk} must be rejected"));
                assert!(
                    err.contains("image") || err.contains("unsupported role"),
                    "unexpected error for role={role}: {err}"
                );
            }
        }
        // User (and tool) roles with image blocks remain accepted when vision_addr is configured.
        let ok_user = json!({"messages": [{"role": "user", "content": [img_url.clone(), {"type": "text", "text": "what?"}]}]});
        assert_eq!(prepare(&scfg, &ok_user).unwrap().images.len(), 1);
    }

    #[tokio::test]
    async fn encoding_1214_prefix_reuse_and_cache_salt_end_to_end() {
        let tok = test_byte_tokenizer();
        let sock = std::env::temp_dir().join(format!("dsfront-w36-mock-{}-{}.sock", std::process::id(), now_secs()));
        let _ = std::fs::remove_file(&sock);
        let mock_cfg = crate::mock::MockConfig {
            socket: sock.clone(),
            tok: tok.clone(),
            delay: Duration::ZERO,
            prefill_tok_per_s: 0.0,
            max_context: 16384,
        };
        let mock_task = tokio::spawn(async move {
            let _ = crate::mock::run(mock_cfg).await;
        });
        tokio::time::sleep(Duration::from_millis(50)).await;
        let engine = EngineClient::start(sock.clone());
        assert!(engine.wait_connected(Duration::from_secs(3)).await.is_some());
        let mut scfg = cfg();
        scfg.encoding = Encoding::V41_1214;
        let app = App::new(scfg, tok.clone(), engine);

        let post_chat = |app: Arc<App>, payload: Value| async move {
            let resp = chat(State(app), HeaderMap::new(), Bytes::from(payload.to_string())).await;
            let status = resp.status();
            let body = axum::body::to_bytes(resp.into_body(), 1 << 20).await.unwrap();
            let v: Value = serde_json::from_slice(&body).unwrap();
            (status, v)
        };
        let post_cmpl = |app: Arc<App>, payload: Value| async move {
            let resp = completions(State(app), HeaderMap::new(), Bytes::from(payload.to_string())).await;
            let status = resp.status();
            let body = axum::body::to_bytes(resp.into_body(), 1 << 20).await.unwrap();
            let v: Value = serde_json::from_slice(&body).unwrap();
            (status, v)
        };

        // 1. Invalid cache_salt returns HTTP 400 on both /v1/chat/completions and /v1/completions
        let (st_bad_c, _) = post_chat(app.clone(), json!({"messages": [{"role": "user", "content": "hi"}], "cache_salt": 123})).await;
        assert_eq!(st_bad_c, StatusCode::BAD_REQUEST);
        let (st_bad_p, _) = post_cmpl(app.clone(), json!({"prompt": "hi", "cache_salt": 123})).await;
        assert_eq!(st_bad_p, StatusCode::BAD_REQUEST);

        // 2. --encoding 1214 warm intra-message prefix reuse with cache_salt isolation
        let doc = "The long shared needle document paragraph for wave 36 prefix reuse.\n\n".repeat(40);
        let (st1, v1) = post_chat(
            app.clone(),
            json!({
                "messages": [{"role": "user", "content": format!("{doc}Question 1?")}],
                "cache_salt": "salt-alpha",
                "max_tokens": 4,
                "temperature": 0
            }),
        )
        .await;
        assert_eq!(st1, StatusCode::OK, "{v1}");
        assert_eq!(v1["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64(), Some(0));

        // Same salt, different question inside same long user message -> 95%+ cached!
        let (st2, v2) = post_chat(
            app.clone(),
            json!({
                "messages": [{"role": "user", "content": format!("{doc}Question 2?")}],
                "cache_salt": "salt-alpha",
                "max_tokens": 4,
                "temperature": 0
            }),
        )
        .await;
        assert_eq!(st2, StatusCode::OK, "{v2}");
        let p2_tok = v2["usage"]["prompt_tokens"].as_u64().unwrap();
        let c2_tok = v2["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap();
        assert!(c2_tok * 100 >= p2_tok * 95, "expected >=95% cached under 1214 same salt, got {c2_tok}/{p2_tok}");

        // Different salt -> MUST be 0 cached (strictly isolated!)
        let (st3, v3) = post_chat(
            app.clone(),
            json!({
                "messages": [{"role": "user", "content": format!("{doc}Question 2?")}],
                "cache_salt": "salt-beta",
                "max_tokens": 4,
                "temperature": 0
            }),
        )
        .await;
        assert_eq!(st3, StatusCode::OK, "{v3}");
        assert_eq!(v3["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64(), Some(0), "different salt must not hit");

        // 3. /v1/completions cache_salt isolation
        let raw_prompt = "completions cache salt isolation prefix ".repeat(6);
        let (sc1, vc1) = post_cmpl(app.clone(), json!({"prompt": raw_prompt, "cache_salt": "c-1", "max_tokens": 2, "temperature": 0})).await;
        assert_eq!(sc1, StatusCode::OK, "{vc1}");
        assert_eq!(vc1["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64(), Some(0));
        let (sc2, vc2) = post_cmpl(app.clone(), json!({"prompt": raw_prompt, "cache_salt": "c-1", "max_tokens": 2, "temperature": 0})).await;
        assert_eq!(sc2, StatusCode::OK, "{vc2}");
        assert!(vc2["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap() > 100, "same salt hits: {vc2}");
        let (sc3, vc3) = post_cmpl(app.clone(), json!({"prompt": raw_prompt, "cache_salt": "c-2", "max_tokens": 2, "temperature": 0})).await;
        assert_eq!(sc3, StatusCode::OK, "{vc3}");
        assert_eq!(vc3["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64(), Some(0), "different salt misses: {vc3}");

        mock_task.abort();
        let _ = std::fs::remove_file(&sock);
    }
}
