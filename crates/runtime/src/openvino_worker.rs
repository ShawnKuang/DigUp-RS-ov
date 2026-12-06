//! EmbeddingGemma 2 on OUR OpenVINO INT8 worker — the JSON-lines subprocess that replaces
//! llama.cpp in this fork (digup_worker.py, one JSON object per line on stdin/stdout).
//!
//! The engine's other runtime, LlamaEmbedder, loads llama.cpp in-process; this one speaks the
//! worker protocol the engine already defines for its Apple-Silicon reference worker
//! (Sources/DigUpKit/EmbeddingWorker.swift, worker/digup_worker.py), so the rest of the port
//! never has to know which engine made a vector.
//!
//! Protocol:
//!   out (first line): {"ready":true,"info":{model,revision,runtime,dtype,dim,text_only,load_seconds}}
//!                     {"ready":false,"error":"..."}
//!   in:  {"id":N,"op":"text","inputs":["..."]}
//!        {"id":N,"op":"image","inputs":["path",...],"budget":140}
//!        {"id":N,"op":"audio","inputs":["path",...]}
//!        {"id":N,"op":"info"} / {"id":N,"op":"quit"}
//!   out: {"id":N,"ok":true,"dim":768,"count":K,"vectors":"<base64 float32 LE, K x 768>","errors":[null|"..."]}
//!        {"id":N,"ok":false,"error":"..."}
//!
//! One thread at a time, as the trait requires: the connection is a RefCell, not a Mutex —
//! the engine's embedder is confined to one loop thread, and a lock would only hide that law.
//! The process is started in OpenVinoWorker::new and kept warm; every request is answered by
//! the reader thread through a channel, which is what lets a slow or wedged worker time out
//! instead of hanging the daemon forever.
//!
//! Configuration is all environment, documented on Config::from_env: paths, device, model
//! folder, cache folder and the two timeouts. DIGUP_EMBEDDER=openvino is what selects this
//! runtime; crate::make_embedder is the only place that decision is made, and
//! embedder::model_info() (the fingerprint identity known without loading a model) reads
//! info_from_env from here.

use std::cell::RefCell;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use base64::Engine as _;
use serde_json::{json, Value};

use crate::worker::{Embedder, Embedding, WorkerInfo};
use crate::{Error, Result};

/// LlamaEmbedder.budgets (embedder.rs): the vision soft-token budgets an image may embed at.
/// Re-declared here because crate::BUDGETS is compiled out on a llama-less build.
pub const BUDGETS: [i32; 5] = [70, 140, 280, 560, 1120];

/// The env var that picks this runtime: openvino (or ov) wins over the in-process llama.cpp.
pub const SELECTOR_ENV: &str = "DIGUP_EMBEDDER";

/// The engine caps per-input failure text at 300 characters (prefix(300), LlamaEmbedder.swift:163).
const ERROR_CAP: usize = 300;

/// The identity our worker's ready line reports (measured 2026-12-05 on the D: deployment),
/// used by info_from_env when DIGUP_EMBEDDER=openvino so the fingerprint is known before the
/// process starts. Each value is overridable through DIGUP_OV_INFO_* for another deployment.
const DEFAULT_MODEL: &str = "embeddinggemma-2-openvino-int8";
const DEFAULT_REVISION: &str = "int8-ir-stable-v1";
const DEFAULT_RUNTIME: &str = "openvino-2026.4.1";
const DEFAULT_DTYPE: &str = "int8";

/// How the adapter is configured. Everything here is env-driven in production
/// (Config::from_env); the fields are crate-visible so the unit tests can point the same
/// code at the fake worker without touching the process environment.
#[derive(Debug, Clone)]
pub(crate) struct Config {
    /// The interpreter: DIGUP_OV_PYTHON, else the D: deployment's venv on Windows / python3.
    pub(crate) python: PathBuf,
    /// The worker's working directory (its own relative paths resolve here): DIGUP_OV_WORKER_DIR.
    pub(crate) worker_dir: PathBuf,
    /// The script itself: DIGUP_OV_WORKER, else <worker_dir>/digup_worker.py.
    pub(crate) script: PathBuf,
    /// --model-dir: DIGUP_OV_MODEL_DIR, else D:/eg2-win-kit (the deployment root).
    pub(crate) model_dir: PathBuf,
    /// --device: DIGUP_OV_DEVICE, else GPU; a child started with DIGUP_DEVICE=cpu
    /// (the speed check's processor-alone run) asks for CPU when neither is set.
    pub(crate) device: String,
    /// How long the first ready line may take (a cold OpenVINO model cache compiles):
    /// DIGUP_OV_START_TIMEOUT_SECS, default 300.
    pub(crate) start_timeout: Duration,
    /// How long one embed request may take: DIGUP_OV_REQUEST_TIMEOUT_SECS, default 600.
    pub(crate) request_timeout: Duration,
    /// Extra argv, for the tests' fake worker's switches; production leaves this empty.
    pub(crate) extra_args: Vec<String>,
}

impl Config {
    /// Every path and knob is an environment variable, so a helper can be pointed at another
    /// deployment without a rebuild:
    ///
    /// | variable | default | meaning |
    /// |---|---|---|
    /// | DIGUP_EMBEDDER | llama | openvino selects this runtime |
    /// | DIGUP_OV_PYTHON | venv python (Windows) / python3 | interpreter to run the worker |
    /// | DIGUP_OV_WORKER_DIR | D:/eg2-win-kit/digup-openvino | folder holding digup_worker.py |
    /// | DIGUP_OV_WORKER | <worker dir>/digup_worker.py | full script path override |
    /// | DIGUP_OV_MODEL_DIR | D:/eg2-win-kit | passed as --model-dir |
    /// | DIGUP_OV_DEVICE | GPU (or CPU under DIGUP_DEVICE=cpu) | passed as --device |
    /// | DIGUP_OV_CACHE | worker's own .ov_cache | inherited by the worker (OpenVINO's cache) |
    /// | DIGUP_OV_START_TIMEOUT_SECS | 300 | first ready line deadline |
    /// | DIGUP_OV_REQUEST_TIMEOUT_SECS | 600 | one request's deadline |
    pub fn from_env() -> Self {
        let worker_dir = env_path("DIGUP_OV_WORKER_DIR").unwrap_or_else(default_worker_dir);
        Self {
            python: env_path("DIGUP_OV_PYTHON").unwrap_or_else(default_python),
            script: env_path("DIGUP_OV_WORKER")
                .unwrap_or_else(|| worker_dir.join("digup_worker.py")),
            worker_dir,
            model_dir: env_path("DIGUP_OV_MODEL_DIR")
                .unwrap_or_else(|| PathBuf::from("D:/eg2-win-kit")),
            device: device_from_env(),
            start_timeout: env_seconds("DIGUP_OV_START_TIMEOUT_SECS", 300),
            request_timeout: env_seconds("DIGUP_OV_REQUEST_TIMEOUT_SECS", 600),
            extra_args: Vec::new(),
        }
    }
}

/// DIGUP_EMBEDDER=openvino (or ov): the selection crate::make_embedder reads.
pub fn selected() -> bool {
    matches!(
        env_text(SELECTOR_ENV).as_deref(),
        Some(value) if value.eq_ignore_ascii_case("openvino") || value.eq_ignore_ascii_case("ov")
    )
}

/// The worker's identity, known WITHOUT starting it: embedder::model_info() answers with this
/// when DIGUP_EMBEDDER=openvino, so an index's fingerprint can be written/checked before the
/// model loads (the engine's vectorSource law: model@revision runtime dtype). The values match
/// digup_worker.py's ready line byte for byte; DIGUP_OV_INFO_* overrides them for a deployment
/// that renames or re-pins the IR. text_only is the *call* shape, not part of vector_source.
pub fn info_from_env() -> WorkerInfo {
    WorkerInfo {
        model: env_text("DIGUP_OV_INFO_MODEL").unwrap_or_else(|| DEFAULT_MODEL.to_string()),
        revision: env_text("DIGUP_OV_INFO_REVISION")
            .unwrap_or_else(|| DEFAULT_REVISION.to_string()),
        runtime: env_text("DIGUP_OV_INFO_RUNTIME").unwrap_or_else(|| DEFAULT_RUNTIME.to_string()),
        dtype: env_text("DIGUP_OV_INFO_DTYPE").unwrap_or_else(|| DEFAULT_DTYPE.to_string()),
        dim: env_text("DIGUP_OV_INFO_DIM")
            .and_then(|value| value.parse().ok())
            .unwrap_or(digup_core::vectors::DIMENSION),
        text_only: false,
        load_seconds: None,
    }
}

fn env_text(name: &str) -> Option<String> {
    std::env::var(name)
        .ok()
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty())
}

fn env_path(name: &str) -> Option<PathBuf> {
    env_text(name).map(PathBuf::from)
}

fn env_seconds(name: &str, default: u64) -> Duration {
    env_text(name)
        .and_then(|value| value.parse::<f64>().ok())
        .filter(|seconds| *seconds > 0.0)
        .map(Duration::from_secs_f64)
        .unwrap_or_else(|| Duration::from_secs(default))
}

fn default_python() -> PathBuf {
    if cfg!(windows) {
        PathBuf::from("D:/eg2-win-kit/digup-openvino/.venv/Scripts/python.exe")
    } else {
        PathBuf::from("python3")
    }
}

fn default_worker_dir() -> PathBuf {
    PathBuf::from("D:/eg2-win-kit/digup-openvino")
}

/// --device: the OpenVINO knob first; otherwise the llama device env the speed check's
/// processor-alone child sets (DIGUP_DEVICE=cpu) is honoured, so digup speed --model times
/// this runtime on the processor too. The worker itself falls back to CPU if the device fails.
fn device_from_env() -> String {
    if let Some(device) = env_text("DIGUP_OV_DEVICE") {
        return device;
    }
    if env_text("DIGUP_DEVICE")
        .map(|device| device.eq_ignore_ascii_case("cpu"))
        .unwrap_or(false)
    {
        return "CPU".to_string();
    }
    "GPU".to_string()
}

/// The engine's 300-character cap on per-input failure text. Grapheme clusters, not scalars,
/// as prefix(300) is Swift's: a mark never parts from its base letter in files.detail.
fn capped(text: &str) -> String {
    use unicode_segmentation::UnicodeSegmentation;
    text.graphemes(true).take(ERROR_CAP).collect()
}

/// An Embedder that runs the vectors on our OpenVINO INT8 worker process.
pub struct OpenVinoWorker {
    /// The process and its pipes. RefCell: one thread at a time is the trait's law, so the
    /// borrow checker runs at call time instead of a mutex serialising what is already serial.
    connection: RefCell<Connection>,
    info: WorkerInfo,
    text_only: bool,
}

impl std::fmt::Debug for OpenVinoWorker {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OpenVinoWorker")
            .field("info", &self.info)
            .field("text_only", &self.text_only)
            .finish_non_exhaustive()
    }
}

impl OpenVinoWorker {
    /// Start the worker (DIGUP_EMBEDDER=openvino must have selected this runtime) and wait
    /// for its ready line. text_only is passed as --text-only: queries and text-only indexing
    /// runs never pay for the vision/audio towers.
    ///
    /// log, when given, receives the worker's stderr (its [ov-worker] lines) — the same
    /// arrangement LlamaEmbedder::new makes with llama.cpp's log beside the index. That keeps
    /// diagnostics out of the JSON stream on stdout.
    pub fn new(text_only: bool, log: Option<&Path>) -> Result<Self> {
        Self::start(Config::from_env(), text_only, log)
    }

    /// OpenVinoWorker::new with an explicit configuration (the unit tests use this to point
    /// at the fake worker; production goes through the environment).
    pub(crate) fn start(config: Config, text_only: bool, log: Option<&Path>) -> Result<Self> {
        if !config.script.is_file() {
            return Err(Error::NotFound(format!(
                "{} (the OpenVINO worker; set DIGUP_OV_WORKER_DIR or DIGUP_OV_WORKER)",
                config.script.display()
            )));
        }

        let mut command = Command::new(&config.python);
        command
            .arg(&config.script)
            .arg("--model-dir")
            .arg(&config.model_dir)
            .arg("--device")
            .arg(&config.device);
        if text_only {
            command.arg("--text-only");
        }
        command.args(&config.extra_args);
        command
            .current_dir(&config.worker_dir)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .env("PYTHONUNBUFFERED", "1")
            .env("PYTHONIOENCODING", "utf-8");
        command.stderr(match log {
            Some(path) => match std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)
            {
                Ok(file) => Stdio::from(file),
                // The log is a convenience; a helper must still run when it can't be opened.
                Err(_) => Stdio::inherit(),
            },
            None => Stdio::inherit(),
        });
        // A GUI helper (the Tauri shell) must not flash a console window for its worker.
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            command.creation_flags(CREATE_NO_WINDOW);
        }

        let mut child = command.spawn().map_err(|error| {
            Error::Worker(format!(
                "can't start the OpenVINO worker ({}): {error}",
                config.python.display()
            ))
        })?;
        let stdin = child.stdin.take().expect("piped stdin");
        let stdout = child.stdout.take().expect("piped stdout");
        let (lines, reader) = spawn_reader(stdout);

        let mut connection = Connection {
            child,
            stdin: Some(stdin),
            lines: Some(lines),
            reader: Some(reader),
            next_id: 1,
            alive: false,
            request_timeout: config.request_timeout,
        };

        // The ready line: the one reply that carries no id, so it is read before any request.
        let info = match connection.handshake(text_only, config.start_timeout) {
            Ok(info) => info,
            Err(error) => {
                connection.shutdown();
                return Err(error);
            }
        };
        Ok(Self {
            connection: RefCell::new(connection),
            info,
            text_only,
        })
    }

    /// The row parser shared by text/image/audio replies: dim, count, the base64 payload's
    /// length and the per-input errors are all checked against what was asked. A mismatch is a
    /// protocol error, never a silently short vector list (dim/count ride every reply for
    /// exactly this check).
    #[allow(clippy::type_complexity)]
    fn rows(&self, reply: &Value, expected: usize) -> Result<(Vec<Vec<f32>>, Vec<Option<String>>)> {
        let dim = reply
            .get("dim")
            .and_then(Value::as_u64)
            .ok_or_else(|| Error::worker("the OpenVINO worker's reply has no dim"))?
            as usize;
        if dim != self.info.dim {
            return Err(Error::worker(format!(
                "the OpenVINO worker answered dim {dim}, this engine stores {}",
                self.info.dim
            )));
        }
        let count = reply
            .get("count")
            .and_then(Value::as_u64)
            .ok_or_else(|| Error::worker("the OpenVINO worker's reply has no count"))?
            as usize;
        if count != expected {
            return Err(Error::worker(format!(
                "the OpenVINO worker answered {count} rows for {expected} inputs"
            )));
        }
        let encoded = reply
            .get("vectors")
            .and_then(Value::as_str)
            .ok_or_else(|| Error::worker("the OpenVINO worker's reply has no vectors"))?;
        let bytes = base64::engine::general_purpose::STANDARD
            .decode(encoded)
            .map_err(|error| {
                Error::worker(format!(
                    "the OpenVINO worker's vectors aren't base64: {error}"
                ))
            })?;
        let wanted = expected * self.info.dim * 4;
        if bytes.len() != wanted {
            return Err(Error::worker(format!(
                "the OpenVINO worker sent {} bytes of vectors for {expected}x{} floats ({wanted} bytes)",
                bytes.len(),
                self.info.dim
            )));
        }
        let mut vectors = Vec::with_capacity(expected);
        for row in 0..expected {
            let start = row * self.info.dim * 4;
            let mut vector = Vec::with_capacity(self.info.dim);
            for column in 0..self.info.dim {
                let at = start + column * 4;
                vector.push(f32::from_le_bytes([
                    bytes[at],
                    bytes[at + 1],
                    bytes[at + 2],
                    bytes[at + 3],
                ]));
            }
            vectors.push(vector);
        }

        let mut errors: Vec<Option<String>> = vec![None; expected];
        match reply.get("errors") {
            // The worker's protocol always sends the array; a reply without it is tolerated as
            // "no per-input failures", the meaning of an all-null array.
            None | Some(Value::Null) => {}
            Some(Value::Array(items)) => {
                if items.len() != expected {
                    return Err(Error::worker(format!(
                        "the OpenVINO worker sent {} errors for {expected} inputs",
                        items.len()
                    )));
                }
                for (slot, item) in items.iter().enumerate() {
                    match item {
                        Value::Null => {}
                        Value::String(text) => errors[slot] = Some(capped(text)),
                        _ => {
                            return Err(Error::worker(
                                "the OpenVINO worker's errors aren't strings or nulls",
                            ))
                        }
                    }
                }
            }
            Some(_) => {
                return Err(Error::worker(
                    "the OpenVINO worker's errors aren't an array",
                ))
            }
        }
        Ok((vectors, errors))
    }

    fn media(&self, op: &str, paths: &[String], budget: Option<i32>) -> Result<Vec<Embedding>> {
        if paths.is_empty() {
            return Ok(Vec::new());
        }
        if self.text_only {
            return Err(Error::worker("this embedder was started text-only"));
        }
        if let Some(budget) = budget {
            if !BUDGETS.contains(&budget) {
                return Err(Error::worker(format!("budget must be one of {BUDGETS:?}")));
            }
        }
        let reply = self.connection.borrow_mut().request(op, paths, budget)?;
        ok_or_error(&reply)?;
        let (vectors, errors) = self.rows(&reply, paths.len())?;
        Ok(vectors
            .into_iter()
            .zip(errors)
            .map(|(vector, error)| match error {
                Some(error) => Embedding::failed(error),
                None => Embedding::made(vector),
            })
            .collect())
    }
}

impl Embedder for OpenVinoWorker {
    fn info(&self) -> &WorkerInfo {
        &self.info
    }

    /// One request for the whole batch; the worker loops over the inputs itself. No inputs, no
    /// request: an empty batch has nothing to embed and must not touch the process.
    fn embed_texts(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let reply = self.connection.borrow_mut().request("text", texts, None)?;
        ok_or_error(&reply)?;
        let (vectors, errors) = self.rows(&reply, texts.len())?;
        // The trait's text call has no per-input error slot (llama.cpp's batch failure is one
        // Err): the first failed input answers the call, its text capped like every other.
        if let Some((row, error)) = errors
            .iter()
            .enumerate()
            .find_map(|(row, error)| error.as_ref().map(|message| (row, message)))
        {
            return Err(Error::worker(capped(&format!("input {row}: {error}"))));
        }
        Ok(vectors)
    }

    fn embed_images(&self, paths: &[String], budget: i32) -> Result<Vec<Embedding>> {
        self.media("image", paths, Some(budget))
    }

    fn embed_audio(&self, paths: &[String]) -> Result<Vec<Embedding>> {
        self.media("audio", paths, None)
    }

    /// Send quit, let the worker answer and leave, then make sure it is gone (kill after a
    /// 5 s grace). Safe to call twice; Drop calls it once more. The process is what is freed,
    /// so a later make starts a fresh one (SharedEmbedder's text-only -> full upgrade).
    fn close(&mut self) {
        self.connection.borrow_mut().close();
    }
}

impl Drop for OpenVinoWorker {
    fn drop(&mut self) {
        self.close();
    }
}

/// ok:false -> the worker error family; a reply without ok is a protocol failure.
fn ok_or_error(reply: &Value) -> Result<()> {
    match reply.get("ok").and_then(Value::as_bool) {
        Some(true) => Ok(()),
        Some(false) => {
            let message = reply
                .get("error")
                .and_then(Value::as_str)
                .unwrap_or("the OpenVINO worker failed without a message");
            Err(Error::worker(capped(message)))
        }
        None => Err(Error::worker("the OpenVINO worker's reply has no ok field")),
    }
}

/// The process side of the adapter: one child, its pipes, one reply reader.
struct Connection {
    child: Child,
    stdin: Option<ChildStdin>,
    lines: Option<Receiver<std::io::Result<String>>>,
    reader: Option<JoinHandle<()>>,
    next_id: u64,
    alive: bool,
    request_timeout: Duration,
}

impl Connection {
    /// The first line, which carries no id: {"ready":true,"info":{...}}.
    fn handshake(&mut self, text_only: bool, timeout: Duration) -> Result<WorkerInfo> {
        let deadline = Instant::now() + timeout;
        loop {
            let line = self.wait_line(deadline, timeout, "become ready")?;
            let Ok(value) = serde_json::from_str::<Value>(&line) else {
                // Anything the worker prints that isn't JSON belongs in the log, not in the
                // handshake: keep waiting for the ready line.
                eprintln!("openvino worker (stdout): {line}");
                continue;
            };
            let Some(object) = value.as_object() else {
                continue;
            };
            let Some(ready) = object.get("ready") else {
                // A line without ready before the handshake isn't part of the protocol's first
                // word (the engine's own helpers print none); ignore it like log noise.
                eprintln!("openvino worker (stdout): {line}");
                continue;
            };
            if !ready.as_bool().unwrap_or(false) {
                let message = object
                    .get("error")
                    .and_then(Value::as_str)
                    .unwrap_or("the OpenVINO worker failed to start");
                return Err(Error::NotFound(capped(message)));
            }
            let info = object
                .get("info")
                .ok_or_else(|| Error::worker("the OpenVINO worker's ready line has no info"))?;
            let info = parse_info(info, text_only)?;
            self.alive = true;
            return Ok(info);
        }
    }

    /// One embed request: write it, then wait for the reply whose id matches. Any failure
    /// here means the pipes are out of step, so the process is shut down and the next call
    /// answers "the OpenVINO worker is not running" (the callers rebuild their embedder).
    fn request(&mut self, op: &str, inputs: &[String], budget: Option<i32>) -> Result<Value> {
        match self.send_and_wait(op, inputs, budget) {
            Ok(reply) => Ok(reply),
            Err(error) => {
                self.shutdown();
                Err(error)
            }
        }
    }

    fn send_and_wait(&mut self, op: &str, inputs: &[String], budget: Option<i32>) -> Result<Value> {
        if !self.alive {
            return Err(Error::worker("the OpenVINO worker is not running"));
        }
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1);
        let mut request = json!({"id": id, "op": op, "inputs": inputs});
        if let Some(budget) = budget {
            if let Some(object) = request.as_object_mut() {
                object.insert("budget".to_string(), json!(budget));
            }
        }
        let line = serde_json::to_string(&request)
            .map_err(|error| Error::worker(format!("can't encode the request: {error}")))?;
        {
            let stdin = self
                .stdin
                .as_mut()
                .ok_or_else(|| Error::worker("the OpenVINO worker is not running"))?;
            writeln!(stdin, "{line}")
                .and_then(|()| stdin.flush())
                .map_err(|error| Error::io(Path::new("the OpenVINO worker's stdin"), error))?;
        }

        let wanted = json!(id);
        let deadline = Instant::now() + self.request_timeout;
        loop {
            let line = self.wait_line(deadline, self.request_timeout, "answer a request")?;
            let Ok(value) = serde_json::from_str::<Value>(&line) else {
                eprintln!("openvino worker (stdout): {line}");
                continue;
            };
            let Some(object) = value.as_object() else {
                continue;
            };
            if object.get("id") != Some(&wanted) {
                // One reply per request, each carrying its id: a reply for another id means
                // the stream is out of step and the next answer would be someone else's.
                let got = object
                    .get("id")
                    .map(Value::to_string)
                    .unwrap_or_else(|| "(no id)".to_string());
                return Err(Error::worker(format!(
                    "the OpenVINO worker answered request {got}, expected {id}"
                )));
            }
            return Ok(value);
        }
    }

    /// One line from the reader, or the timeout/exited error named for the step waiting on it.
    fn wait_line(&self, deadline: Instant, timeout: Duration, phase: &str) -> Result<String> {
        let receiver = self
            .lines
            .as_ref()
            .ok_or_else(|| Error::worker("the OpenVINO worker is closed"))?;
        {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err(Error::worker(format!(
                    "the OpenVINO worker didn't {phase} within {} s",
                    timeout.as_secs_f64()
                )));
            }
            match receiver.recv_timeout(remaining) {
                Ok(Ok(line)) => return Ok(line),
                Ok(Err(error)) => {
                    return Err(Error::io(Path::new("the OpenVINO worker's stdout"), error))
                }
                Err(RecvTimeoutError::Timeout) => {
                    return Err(Error::worker(format!(
                        "the OpenVINO worker didn't {phase} within {} s",
                        timeout.as_secs_f64()
                    )))
                }
                Err(RecvTimeoutError::Disconnected) => {
                    return Err(Error::worker(format!(
                        "the OpenVINO worker exited before it could {phase}"
                    )))
                }
            }
        }
    }

    /// The polite exit: quit, the worker answers and returns 0. EOF on stdin is the worker's
    /// own stop too, so dropping the pipe is the fallback if the answer doesn't come.
    fn close(&mut self) {
        if !self.alive && self.stdin.is_none() {
            return;
        }
        if self.alive {
            let id = self.next_id;
            self.next_id = self.next_id.wrapping_add(1);
            let wrote = match self.stdin.as_mut() {
                Some(stdin) => writeln!(stdin, "{}", json!({"id": id, "op": "quit"}))
                    .and_then(|()| stdin.flush())
                    .is_ok(),
                None => false,
            };
            if wrote {
                // The quit reply arrives, then the process closes its stdout; wait briefly for
                // both, but the exit below is what matters.
                let deadline = Instant::now() + Duration::from_secs(5);
                if let Some(receiver) = self.lines.as_ref() {
                    while Instant::now() < deadline {
                        match receiver
                            .recv_timeout(deadline.saturating_duration_since(Instant::now()))
                        {
                            Ok(Ok(_)) => continue,
                            Ok(Err(_)) | Err(RecvTimeoutError::Disconnected) => break,
                            Err(RecvTimeoutError::Timeout) => break,
                        }
                    }
                }
            }
        }
        self.shutdown();
    }

    /// Drop stdin (the worker's EOF), wait for it to leave, kill it if it won't, then reap the
    /// reader thread. Idempotent: a second close (the engine's, then Drop's) costs nothing.
    fn shutdown(&mut self) {
        self.alive = false;
        // Closing the pipe is the protocol's own stop: the worker's readline returns empty
        // and it returns from main without being killed.
        self.stdin = None;
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            match self.child.try_wait() {
                Ok(Some(_)) => break,
                Ok(None) if Instant::now() < deadline => {
                    std::thread::sleep(Duration::from_millis(20));
                }
                _ => {
                    let _ = self.child.kill();
                    let _ = self.child.wait();
                    break;
                }
            }
        }
        self.lines = None;
        if let Some(reader) = self.reader.take() {
            let _ = reader.join();
        }
    }
}

/// Read the child's stdout on its own thread: recv_timeout is the only std way to give a
/// request a deadline without a non-blocking pipe, and a blocked read_line must not be the
/// reason the daemon hangs.
fn spawn_reader(
    stdout: std::process::ChildStdout,
) -> (Receiver<std::io::Result<String>>, JoinHandle<()>) {
    let (sender, receiver) = mpsc::channel();
    let handle = std::thread::spawn(move || {
        let mut reader = BufReader::new(stdout);
        loop {
            let mut line = String::new();
            match reader.read_line(&mut line) {
                Ok(0) => break,
                Ok(_) => {
                    let text = line.trim_end_matches(['\r', '\n']).to_string();
                    if sender.send(Ok(text)).is_err() {
                        break;
                    }
                }
                Err(error) => {
                    let _ = sender.send(Err(error));
                    break;
                }
            }
        }
    });
    (receiver, handle)
}

/// The ready line's info: the strings are the contract (they feed vector_source and the index
/// fingerprint), so a missing field is a protocol error, and a dim other than the engine's 768
/// can never be stored. Unknown fields (the worker's device_actual) are ignored.
fn parse_info(value: &Value, requested_text_only: bool) -> Result<WorkerInfo> {
    let object = value
        .as_object()
        .ok_or_else(|| Error::worker("the OpenVINO worker's info isn't an object"))?;
    let text_of = |name: &str| -> Result<String> {
        object
            .get(name)
            .and_then(Value::as_str)
            .map(str::to_string)
            .ok_or_else(|| Error::worker(format!("the OpenVINO worker's info has no {name}")))
    };
    let dim = object
        .get("dim")
        .and_then(Value::as_u64)
        .ok_or_else(|| Error::worker("the OpenVINO worker's info has no dim"))?
        as usize;
    if dim != digup_core::vectors::DIMENSION {
        return Err(Error::worker(format!(
            "the OpenVINO worker reports dim {dim}, this engine stores {}",
            digup_core::vectors::DIMENSION
        )));
    }
    let text_only = object
        .get("text_only")
        .and_then(Value::as_bool)
        .ok_or_else(|| Error::worker("the OpenVINO worker's info has no text_only"))?;
    if text_only != requested_text_only {
        return Err(Error::worker(format!(
            "the OpenVINO worker started {} when {} was asked",
            if text_only {
                "text-only"
            } else {
                "the full model"
            },
            if requested_text_only {
                "text-only"
            } else {
                "the full model"
            }
        )));
    }
    Ok(WorkerInfo {
        model: text_of("model")?,
        revision: text_of("revision")?,
        runtime: text_of("runtime")?,
        dtype: text_of("dtype")?,
        dim,
        text_only,
        load_seconds: object.get("load_seconds").and_then(Value::as_f64),
    })
}

#[cfg(test)]
mod tests {
    //! The protocol tests run against tests/fixtures/fake_ov_worker.py — a stdlib-only stand-in
    //! that answers fixed vectors, so "cargo test -p digup-runtime --lib openvino_worker" needs
    //! no OpenVINO, no model and no network (only a Python interpreter: DIGUP_OV_PYTHON, else
    //! python3/python on PATH).

    use super::*;

    fn fixture() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/fake_ov_worker.py")
    }

    /// The first interpreter that answers, env first (the deployment's venv can be named there).
    fn python() -> Option<PathBuf> {
        if let Some(exe) = env_text("DIGUP_OV_PYTHON") {
            let path = PathBuf::from(exe);
            if Command::new(&path)
                .arg("--version")
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
                .map(|status| status.success())
                .unwrap_or(false)
            {
                return Some(path);
            }
        }
        for candidate in ["python3", "python"] {
            if Command::new(candidate)
                .arg("--version")
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
                .map(|status| status.success())
                .unwrap_or(false)
            {
                return Some(PathBuf::from(candidate));
            }
        }
        None
    }

    fn config(mode: &[&str], request_log: Option<&Path>) -> Config {
        let mut extra_args: Vec<String> = mode.iter().map(|arg| arg.to_string()).collect();
        if let Some(log) = request_log {
            extra_args.push("--request-log".to_string());
            extra_args.push(log.to_string_lossy().into_owned());
        }
        Config {
            python: python().expect("a python interpreter for the fake worker"),
            worker_dir: fixture()
                .parent()
                .expect("the fixture folder")
                .to_path_buf(),
            script: fixture(),
            model_dir: PathBuf::from("D:/eg2-win-kit"),
            device: "CPU".to_string(),
            start_timeout: Duration::from_secs(30),
            request_timeout: Duration::from_secs(30),
            extra_args,
        }
    }

    /// A per-test request log under the temp folder.
    fn log_path(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!("digup-ov-test-{}-{name}.log", std::process::id()))
    }

    fn requests(log: &Path) -> Vec<String> {
        std::fs::read_to_string(log)
            .unwrap_or_default()
            .lines()
            .map(str::to_string)
            .collect()
    }

    macro_rules! fake_worker {
        () => {
            match python() {
                Some(_) => {}
                None => {
                    eprintln!("skipping: no python interpreter for the fake worker");
                    return;
                }
            }
        };
    }

    #[test]
    fn the_ready_line_is_the_info_every_call_reports() {
        fake_worker!();
        let worker =
            OpenVinoWorker::start(config(&[], None), false, None).expect("the fake worker");
        let info = worker.info();
        assert_eq!(info.model, "embeddinggemma-2-openvino-int8");
        assert_eq!(info.revision, "int8-ir-stable-v1");
        assert_eq!(info.runtime, "openvino-fake");
        assert_eq!(info.dtype, "int8");
        assert_eq!(info.dim, 768);
        assert!(!info.text_only);
        assert_eq!(info.load_seconds, Some(0.01));
        // The extra field the real worker sends (device_actual) must not upset the parse.
        assert_eq!(
            worker.info().vector_source(),
            "embeddinggemma-2-openvino-int8@int8-ir openvino-fake int8"
        );
    }

    #[test]
    fn text_round_trips_one_vector_per_input() {
        fake_worker!();
        let worker =
            OpenVinoWorker::start(config(&[], None), false, None).expect("the fake worker");
        let vectors = worker
            .embed_texts(&["one".to_string(), "two".to_string()])
            .expect("the text reply");
        assert_eq!(vectors.len(), 2);
        assert_eq!(vectors[0].len(), 768);
        // The fake's fixed rows: every element is 1.0 + its input's index.
        assert!(vectors[0].iter().all(|value| *value == 1.0));
        assert!(vectors[1].iter().all(|value| *value == 2.0));
    }

    #[test]
    fn empty_inputs_never_touch_the_worker() {
        fake_worker!();
        let log = log_path("empty");
        let _ = std::fs::remove_file(&log);
        let worker =
            OpenVinoWorker::start(config(&[], Some(&log)), false, None).expect("the fake worker");
        assert!(worker.embed_texts(&[]).expect("empty text").is_empty());
        assert!(worker
            .embed_images(&[], 140)
            .expect("empty images")
            .is_empty());
        assert!(worker.embed_audio(&[]).expect("empty audio").is_empty());
        // No request line reached the worker; only close's quit will be logged later.
        assert!(
            requests(&log).is_empty(),
            "expected no request, got {:?}",
            requests(&log)
        );
        drop(worker);
    }

    #[test]
    fn media_answers_carry_per_input_vectors_or_errors() {
        fake_worker!();
        let worker =
            OpenVinoWorker::start(config(&[], None), false, None).expect("the fake worker");
        let images = worker
            .embed_images(
                &[
                    "C:/pictures/ok.jpg".to_string(),
                    "C:/pictures/bad.jpg".to_string(),
                ],
                140,
            )
            .expect("the image reply");
        assert_eq!(images.len(), 2);
        assert_eq!(images[0].vector.as_ref().map(Vec::len), Some(768));
        assert!(images[0].error.is_none());
        assert!(images[1].vector.is_none());
        let error = images[1]
            .error
            .as_deref()
            .expect("the failed picture's reason");
        assert!(error.contains("can't read"), "unexpected error: {error}");
        assert!(error.chars().count() <= ERROR_CAP);

        let sound = worker
            .embed_audio(&["C:/audio/clip.wav".to_string()])
            .expect("the audio reply");
        assert_eq!(sound.len(), 1);
        assert!(sound[0].vector.is_some());
    }

    #[test]
    fn a_reported_error_wears_the_worker_family_and_the_300_cap() {
        fake_worker!();
        let worker = OpenVinoWorker::start(config(&["--fail-text"], None), false, None)
            .expect("the fake worker");
        let error = worker
            .embed_texts(&["anything".to_string()])
            .expect_err("the worker refused the text");
        let text = error.to_string();
        assert!(
            text.starts_with("worker error: "),
            "unexpected error: {text}"
        );
        // The payload after the family prefix is capped at the engine's 300 characters.
        let payload = text.trim_start_matches("worker error: ");
        assert!(
            payload.chars().count() <= ERROR_CAP,
            "uncapped: {}",
            payload.chars().count()
        );
    }

    #[test]
    fn a_dim_mismatch_is_a_protocol_error() {
        fake_worker!();
        let worker = OpenVinoWorker::start(config(&["--bad-dim"], None), false, None)
            .expect("the fake worker");
        let error = worker
            .embed_texts(&["anything".to_string()])
            .expect_err("the reply's dim is not the ready line's");
        assert!(
            error.to_string().contains("dim"),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn a_count_mismatch_is_a_protocol_error() {
        fake_worker!();
        let worker = OpenVinoWorker::start(config(&["--bad-count"], None), false, None)
            .expect("the fake worker");
        let error = worker
            .embed_texts(&["anything".to_string()])
            .expect_err("the reply's count is not the request's");
        assert!(
            error.to_string().contains("rows"),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn a_text_only_worker_refuses_media_without_a_request() {
        fake_worker!();
        let log = log_path("text-only");
        let _ = std::fs::remove_file(&log);
        let worker = OpenVinoWorker::start(config(&["--text-only"], Some(&log)), true, None)
            .expect("the text-only fake worker");
        let error = worker
            .embed_images(&["C:/pictures/ok.jpg".to_string()], 140)
            .expect_err("a text-only worker has no vision tower");
        assert!(
            error.to_string().contains("text-only"),
            "unexpected error: {error}"
        );
        assert!(
            !requests(&log).iter().any(|line| line.contains("\"image\"")),
            "the refused image must not reach the worker"
        );
    }

    #[test]
    fn an_unknown_budget_is_refused_before_the_worker() {
        fake_worker!();
        let worker =
            OpenVinoWorker::start(config(&[], None), false, None).expect("the fake worker");
        let error = worker
            .embed_images(&["C:/pictures/ok.jpg".to_string()], 123)
            .expect_err("123 is not one of the engine's budgets");
        assert_eq!(
            error.to_string(),
            "worker error: budget must be one of [70, 140, 280, 560, 1120]"
        );
    }

    #[test]
    fn a_ready_failure_is_the_worker_not_found_family() {
        fake_worker!();
        let error = OpenVinoWorker::start(config(&["--fail-ready"], None), false, None)
            .expect_err("the fake worker refuses to start");
        assert!(
            error.to_string().starts_with("worker not found: "),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn close_is_safe_twice_and_sends_quit() {
        fake_worker!();
        let log = log_path("close");
        let _ = std::fs::remove_file(&log);
        let mut worker =
            OpenVinoWorker::start(config(&[], Some(&log)), false, None).expect("the fake worker");
        worker.close();
        worker.close(); // the engine calls close and Drop calls it again
        drop(worker);
        assert!(
            requests(&log).iter().any(|line| line.contains("\"quit\"")),
            "close must send the protocol's quit: {:?}",
            requests(&log)
        );
    }
}
