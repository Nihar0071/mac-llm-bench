//! OpenAI-compatible server for the SSD-streaming BF16 Qwen4-35B-A3B: HTTP, streaming and scheduling in Rust,
//! the model in a Python/MLX worker process (../worker_qwen4.py) that this server starts.
//!
//!   cargo run --release -- [--port 8000] [--max-batch 4] [--max-seqs 8] [--prefill-chunk 8192]
//!                          [-- worker options, e.g. --cache-gb 6 --experts 6]
//!
//! Scheduling: every step is one model pass. All prompts waiting to be processed share the pass (each pass
//! reads nearly every expert, so prompts that arrive together are processed together), up to --prefill-chunk
//! tokens; conversations that are generating ride along, up to a batch cap. The cap starts at --max-batch and
//! drops when the batch needs more experts per step than the expert cache holds (the cache would thrash),
//! then creeps back up. Requests whose client went away are cancelled at the next step.

use axum::{
    Json, Router,
    body::Bytes,
    extract::State,
    http::StatusCode,
    response::{IntoResponse, Response, sse::{Event, Sse}},
    routing::{get, post},
};
use serde_json::{Value, json};
use std::{
    collections::VecDeque,
    convert::Infallible,
    io::Write as _,
    process::Stdio,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::{Instant, SystemTime, UNIX_EPOCH},
};
use tokio::{
    io::{AsyncBufReadExt, AsyncWriteExt, BufReader, Lines},
    process::{ChildStdin, ChildStdout, Command},
    sync::mpsc,
};
use tokio_stream::{StreamExt, wrappers::ReceiverStream};

const MODEL_ID: &str = "qwen4-35b-a3b-bf16";
const TOOL_OPEN: &str = "<tool_call>";

fn log(msg: impl AsRef<str>) {
    eprintln!("{} {}", chrono::Local::now().format("%H:%M:%S"), msg.as_ref());
}

// ------------------------------------------------------------------ configuration

struct Config {
    host: String,
    port: u16,
    python: String,
    worker: String,
    worker_args: Vec<String>,
    max_batch: usize,
    max_seqs: usize,
    prefill_chunk: usize,
    max_new: u64,
    temperature: f64,
    top_k: u64,
    top_p: f64,
}

fn num<T: std::str::FromStr>(opt: &str, v: &str) -> T {
    v.parse().unwrap_or_else(|_| panic!("bad value for {opt}: {v}"))
}

fn parse_args() -> Config {
    let mut c = Config {
        host: "127.0.0.1".into(),
        port: 8000,
        python: ".venv/bin/python".into(),
        worker: "worker_qwen4.py".into(),
        worker_args: vec![],
        max_batch: 4,
        max_seqs: 8,
        prefill_chunk: 8192,
        max_new: 4096,
        temperature: 0.7,
        top_k: 20,
        top_p: 0.8,
    };
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        if a == "--" {
            c.worker_args = args.collect();
            break;
        }
        let v = args.next().unwrap_or_else(|| panic!("{a} needs a value"));
        match a.as_str() {
            "--host" => c.host = v.clone(),
            "--port" => c.port = num(&a, &v),
            "--python" => c.python = v.clone(),
            "--worker" => c.worker = v.clone(),
            "--max-batch" => c.max_batch = num(&a, &v),
            "--max-seqs" => c.max_seqs = num(&a, &v),
            "--prefill-chunk" => c.prefill_chunk = num(&a, &v),
            "--max-new" => c.max_new = num(&a, &v),
            "--temperature" => c.temperature = num(&a, &v),
            "--top-k" => c.top_k = num(&a, &v),
            "--top-p" => c.top_p = num(&a, &v),
            _ => panic!("unknown option {a}"),
        }
    }
    c
}

// ------------------------------------------------------------------ worker process

struct Worker {
    stdin: ChildStdin,
    out: Lines<BufReader<ChildStdout>>,
}

impl Worker {
    async fn call(&mut self, cmd: &Value) -> Result<Value, String> {
        let mut line = cmd.to_string();
        line.push('\n');
        self.stdin.write_all(line.as_bytes()).await.map_err(|e| format!("worker write: {e}"))?;
        let reply = self.out.next_line().await.map_err(|e| format!("worker read: {e}"))?;
        let reply = reply.ok_or("worker exited")?;
        serde_json::from_str(&reply).map_err(|e| format!("worker reply: {e}: {reply}"))
    }
}

// ------------------------------------------------------------------ scheduler

/// What a request's handler receives.
enum Ev {
    Text(String),
    Done(Value),
    Error(String),
}

struct Job {
    id: u64,
    cmd: Value,
    tx: mpsc::UnboundedSender<Ev>,
}

struct Active {
    id: u64,
    tx: mpsc::UnboundedSender<Ev>,
    prompt: usize,
    processed: usize,
    decoding: bool,
}

async fn scheduler(mut w: Worker, capacity: f64, cfg: Arc<Config>, mut rx: mpsc::UnboundedReceiver<Job>) {
    let mut waiting: VecDeque<Job> = VecDeque::new();
    let mut active: Vec<Active> = vec![]; // in admission order: the oldest generate first when over the cap
    let (mut cap, mut hot, mut calm) = (cfg.max_batch, 0, 0);
    let (mut win_t, mut win_tok, mut win_steps, mut win_reads, mut win_read_s, mut win_batch) =
        (Instant::now(), 0u64, 0u64, 0u64, 0.0f64, 0usize);

    let fatal = |e: String, active: &[Active], waiting: &VecDeque<Job>| -> ! {
        log(format!("worker failed: {e}"));
        for a in active {
            let _ = a.tx.send(Ev::Error(e.clone()));
        }
        for j in waiting {
            let _ = j.tx.send(Ev::Error(e.clone()));
        }
        std::process::exit(1);
    };

    loop {
        if active.is_empty() && waiting.is_empty() {
            match rx.recv().await {
                Some(j) => waiting.push_back(j),
                None => return,
            }
            // requests often arrive together (an agent's parallel tasks): gather them so their prompts share
            // one pass, which reads the experts once instead of once per prompt
            tokio::time::sleep(std::time::Duration::from_millis(150)).await;
        }
        while let Ok(j) = rx.try_recv() {
            waiting.push_back(j);
        }

        // clients that went away
        let mut gone = vec![];
        active.retain(|a| {
            if a.tx.is_closed() {
                gone.push(a.id);
            }
            !a.tx.is_closed()
        });
        for id in gone {
            log(format!("[{id}] client went away: cancelled"));
            if let Err(e) = w.call(&json!({"op": "cancel", "id": id})).await {
                fatal(e, &active, &waiting);
            }
        }
        waiting.retain(|j| !j.tx.is_closed());

        // admit waiting requests: the worker tokenizes them and finds reusable saved state
        while active.len() < cfg.max_seqs {
            let Some(j) = waiting.pop_front() else { break };
            let mut cmd = j.cmd.clone();
            cmd["op"] = json!("add");
            cmd["id"] = json!(j.id);
            let r = match w.call(&cmd).await {
                Ok(r) => r,
                Err(e) => fatal(e, &active, &waiting),
            };
            if let Some(e) = r.get("error") {
                let _ = j.tx.send(Ev::Error(e.as_str().unwrap_or("error").to_string()));
                continue;
            }
            let prompt = r["prompt_tokens"].as_u64().unwrap_or(0) as usize;
            let reused = r["reused"].as_u64().unwrap_or(0) as usize;
            log(format!("[{}] admitted: prompt {prompt} tokens, {reused} reused; {} active", j.id, active.len() + 1));
            active.push(Active { id: j.id, tx: j.tx, prompt, processed: reused, decoding: false });
        }
        if active.is_empty() {
            continue;
        }

        // one pass: waiting prompt tokens (up to the chunk budget) + up to `cap` generating conversations
        // a pass costs about the same whether it holds 2k or 8k prompt tokens: take every waiting prompt token
        // if that is at most 1.5x the chunk size, rather than leave a small remainder for another full pass
        let pending: usize = active.iter().filter(|a| !a.decoding).map(|a| a.prompt - a.processed).sum();
        let mut budget = if pending * 2 <= cfg.prefill_chunk * 3 { pending } else { cfg.prefill_chunk };
        let mut prefill = vec![];
        for a in active.iter().filter(|a| !a.decoding) {
            if budget == 0 {
                break;
            }
            let n = (a.prompt - a.processed).min(budget);
            prefill.push(json!([a.id, n]));
            budget -= n;
        }
        let decode: Vec<u64> = active.iter().filter(|a| a.decoding).take(cap).map(|a| a.id).collect();
        let r = match w.call(&json!({"op": "step", "prefill": prefill, "decode": decode})).await {
            Ok(r) => r,
            Err(e) => fatal(e, &active, &waiting),
        };
        if let Some(e) = r.get("error") {
            let e = e.as_str().unwrap_or("error").to_string();
            log(format!("step failed: {e}"));
            let failed: Vec<u64> = r["failed"].as_array().into_iter().flatten().filter_map(|v| v.as_u64()).collect();
            active.retain(|a| {
                let f = failed.contains(&a.id);
                if f {
                    let _ = a.tx.send(Ev::Error(e.clone()));
                }
                !f
            });
            continue;
        }
        for res in r["results"].as_array().into_iter().flatten() {
            let id = res["id"].as_u64().unwrap_or(u64::MAX);
            let Some(i) = active.iter().position(|a| a.id == id) else { continue };
            let a = &mut active[i];
            if let Some(p) = res.get("prefilled").and_then(|v| v.as_u64()) {
                a.processed = p as usize;
                continue;
            }
            if res.get("prompt_done").is_some() {
                a.processed = a.prompt;
                a.decoding = true;
            }
            let text = res["text"].as_str().unwrap_or("");
            if !text.is_empty() {
                let _ = a.tx.send(Ev::Text(text.to_string()));
            }
            if res.get("done").is_some() {
                let a = active.remove(i);
                let _ = a.tx.send(Ev::Done(res.clone()));
            }
        }

        // batch cap: shrink when the batch needs more experts per step than the cache holds, grow back slowly
        let reads = r["expert_reads"].as_u64().unwrap_or(0);
        if prefill.is_empty() {
            let generating = active.iter().filter(|a| a.decoding).count();
            if decode.len() > 1 && reads as f64 > 0.6 * capacity {
                hot += 1;
                calm = 0;
                if hot >= 8 {
                    cap = decode.len() - 1;
                    hot = 0;
                    log(format!("batch cap {cap}: {reads} expert reads per step, the expert cache holds {capacity}"));
                }
            } else {
                hot = 0;
                if (reads as f64) < 0.3 * capacity && generating > cap && cap < cfg.max_batch {
                    calm += 1;
                    if calm >= 64 {
                        cap += 1;
                        calm = 0;
                        log(format!("batch cap {cap}"));
                    }
                }
            }
            win_tok += decode.len() as u64;
            win_steps += 1;
            win_reads += reads;
            win_read_s += r["read_seconds"].as_f64().unwrap_or(0.0);
            win_batch = win_batch.max(decode.len());
        }
        if win_t.elapsed().as_secs_f64() > 15.0 {
            if win_steps > 0 {
                let dt = win_t.elapsed().as_secs_f64();
                log(format!(
                    "generating: up to {win_batch} at once (cap {cap}), {:.2} tok/s total, {} expert reads/step, SSD {:.0} ms/step",
                    win_tok as f64 / dt,
                    win_reads / win_steps,
                    win_read_s / win_steps as f64 * 1000.0
                ));
            }
            (win_t, win_tok, win_steps, win_reads, win_read_s, win_batch) = (Instant::now(), 0, 0, 0, 0.0, 0);
        }
    }
}

// ------------------------------------------------------------------ HTTP

struct AppState {
    cfg: Arc<Config>,
    jobs: mpsc::UnboundedSender<Job>,
    next_id: AtomicU64,
}

async fn models() -> Json<Value> {
    Json(json!({"object": "list", "data": [{"id": MODEL_ID, "object": "model", "created": 0, "owned_by": "local"}]}))
}

fn err(code: StatusCode, msg: &str) -> Response {
    (code, Json(json!({"error": {"message": msg}}))).into_response()
}

/// Streams plain text right away; holds back anything that may be the start of a tool call.
struct Holdback {
    held: String,
    tool: bool,
}

impl Holdback {
    fn push(&mut self, piece: &str) -> String {
        if self.tool {
            self.held.push_str(piece);
            return String::new();
        }
        let buf = std::mem::take(&mut self.held) + piece;
        let emit = if let Some(i) = buf.find(TOOL_OPEN) {
            self.tool = true;
            self.held = buf[i..].to_string();
            buf[..i].to_string()
        } else {
            // keep a tail that could still grow into "<tool_call>"
            let max = (TOOL_OPEN.len() - 1).min(buf.len());
            let keep = (1..=max)
                .rev()
                .find(|&k| buf.is_char_boundary(buf.len() - k) && TOOL_OPEN.starts_with(&buf[buf.len() - k..]))
                .unwrap_or(0);
            self.held = buf[buf.len() - keep..].to_string();
            buf[..buf.len() - keep].to_string()
        };
        emit.replace("<|im_end|>", "")
    }
}

async fn chat(State(st): State<Arc<AppState>>, body: Bytes) -> Response {
    let req: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(_) => return err(StatusCode::BAD_REQUEST, "bad JSON"),
    };
    if std::env::var_os("QWEN_LOG_REQUESTS").is_some() {
        if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open("requests.log") {
            let _ = writeln!(f, "{req}");
        }
    }
    if !req["messages"].is_array() {
        return err(StatusCode::BAD_REQUEST, "messages must be a list");
    }
    let cfg = &st.cfg;
    let tools = if req["tool_choice"] == "none" { Value::Null } else { req["tools"].clone() };
    let max_new = req["max_completion_tokens"].as_u64().or(req["max_tokens"].as_u64()).unwrap_or(cfg.max_new).min(cfg.max_new);
    let cmd = json!({
        "messages": req["messages"],
        "tools": tools,
        "max_new": max_new,
        "temperature": req["temperature"].as_f64().unwrap_or(cfg.temperature),
        "top_k": req["top_k"].as_u64().unwrap_or(cfg.top_k),
        "top_p": req["top_p"].as_f64().unwrap_or(cfg.top_p),
    });
    let stream = req["stream"].as_bool().unwrap_or(false);
    let id = st.next_id.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
    let rid = format!("chatcmpl-{:016x}{:08x}", nanos as u64, id);
    let created = (nanos / 1_000_000_000) as u64;
    log(format!(
        "[{id}] request: {} messages, {} tools, stream={stream}",
        req["messages"].as_array().map_or(0, |m| m.len()),
        tools.as_array().map_or(0, |t| t.len())
    ));
    let (tx, mut rx) = mpsc::unbounded_channel();
    if st.jobs.send(Job { id, cmd, tx }).is_err() {
        return err(StatusCode::SERVICE_UNAVAILABLE, "scheduler stopped");
    }

    if !stream {
        loop {
            match rx.recv().await {
                Some(Ev::Text(_)) => {}
                Some(Ev::Done(r)) => {
                    let calls = r["tool_calls"].as_array().cloned().unwrap_or_default();
                    let content = r["content"].as_str().unwrap_or("");
                    let mut msg = json!({"role": "assistant",
                        "content": if content.is_empty() && !calls.is_empty() { Value::Null } else { json!(content) }});
                    if !calls.is_empty() {
                        msg["tool_calls"] = json!(calls);
                    }
                    return Json(json!({"id": rid, "object": "chat.completion", "created": created, "model": MODEL_ID,
                        "choices": [{"index": 0, "message": msg, "finish_reason": r["finish"]}], "usage": r["usage"]}))
                    .into_response();
                }
                Some(Ev::Error(e)) => return err(StatusCode::INTERNAL_SERVER_ERROR, &e),
                None => return err(StatusCode::INTERNAL_SERVER_ERROR, "request dropped"),
            }
        }
    }

    // streaming: a task turns scheduler events into SSE chunks; if the client goes away, the send fails, the
    // task ends and drops `rx`, and the scheduler cancels the request
    let (stx, srx) = mpsc::channel::<Event>(256);
    tokio::spawn(async move {
        let chunk = |delta: Value, finish: Value, usage: Option<&Value>| {
            let mut o = json!({"id": rid, "object": "chat.completion.chunk", "created": created, "model": MODEL_ID,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]});
            if let Some(u) = usage {
                o["usage"] = u.clone();
            }
            Event::default().data(o.to_string())
        };
        if stx.send(chunk(json!({"role": "assistant", "content": ""}), Value::Null, None)).await.is_err() {
            return;
        }
        let mut hb = Holdback { held: String::new(), tool: false };
        while let Some(ev) = rx.recv().await {
            match ev {
                Ev::Text(t) => {
                    let emit = hb.push(&t);
                    if !emit.is_empty() && stx.send(chunk(json!({"content": emit}), Value::Null, None)).await.is_err() {
                        return;
                    }
                }
                Ev::Done(r) => {
                    let emit = hb.push(r["text"].as_str().unwrap_or(""));
                    if !emit.is_empty() {
                        let _ = stx.send(chunk(json!({"content": emit}), Value::Null, None)).await;
                    }
                    let calls = r["tool_calls"].as_array().cloned().unwrap_or_default();
                    for (n, c) in calls.iter().enumerate() {
                        let mut c = c.clone();
                        c["index"] = json!(n);
                        let _ = stx.send(chunk(json!({"tool_calls": [c]}), Value::Null, None)).await;
                    }
                    if calls.is_empty() && !hb.held.is_empty() {
                        // a held-back tail that turned out not to be a tool call
                        let _ = stx.send(chunk(json!({"content": hb.held.replace("<|im_end|>", "")}), Value::Null, None)).await;
                    }
                    let _ = stx.send(chunk(json!({}), r["finish"].clone(), Some(&r["usage"]))).await;
                    let _ = stx.send(Event::default().data("[DONE]")).await;
                    return;
                }
                Ev::Error(e) => {
                    // end the stream properly so the client shows the error instead of retrying
                    let _ = stx.send(chunk(json!({"content": format!("\n[server error: {e}]")}), Value::Null, None)).await;
                    let _ = stx.send(chunk(json!({}), json!("stop"), None)).await;
                    let _ = stx.send(Event::default().data("[DONE]")).await;
                    return;
                }
            }
        }
    });
    Sse::new(ReceiverStream::new(srx).map(Ok::<_, Infallible>)).into_response()
}

#[tokio::main]
async fn main() {
    let cfg = Arc::new(parse_args());
    // take the port before loading the model, so a clash fails in a second, not after the model loads
    let addr = format!("{}:{}", cfg.host, cfg.port);
    let listener = match tokio::net::TcpListener::bind(&addr).await {
        Ok(l) => l,
        Err(e) => {
            log(format!("cannot listen on {addr}: {e}. Is another server already running there? (lsof -i :{})", cfg.port));
            std::process::exit(1);
        }
    };
    log(format!("starting model worker: {} {} {}", cfg.python, cfg.worker, cfg.worker_args.join(" ")));
    let mut child = Command::new(&cfg.python)
        .arg(&cfg.worker)
        .args(&cfg.worker_args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .kill_on_drop(true)
        .spawn()
        .expect("could not start the model worker");
    let mut w = Worker {
        stdin: child.stdin.take().unwrap(),
        out: BufReader::new(child.stdout.take().unwrap()).lines(),
    };
    let ready: Value = match w.out.next_line().await {
        Ok(Some(l)) => serde_json::from_str(&l).expect("bad ready line from worker"),
        _ => {
            log("model worker exited before it was ready");
            std::process::exit(1);
        }
    };
    let capacity = ready["expert_capacity"].as_f64().unwrap_or(1000.0);

    let (jobs, rx) = mpsc::unbounded_channel();
    tokio::spawn(scheduler(w, capacity, cfg.clone(), rx));
    let st = Arc::new(AppState { cfg: cfg.clone(), jobs, next_id: AtomicU64::new(1) });
    let app = Router::new()
        .route("/v1/models", get(models))
        .route("/models", get(models))
        .route("/v1/chat/completions", post(chat))
        .route("/chat/completions", post(chat))
        .with_state(st);
    log(format!(
        "serving {MODEL_ID} on http://{addr}/v1 (max batch {}, max active {}, prefill chunk {}, expert cache {capacity} experts)",
        cfg.max_batch, cfg.max_seqs, cfg.prefill_chunk
    ));
    axum::serve(listener, app).await.unwrap();
    drop(child);
}
