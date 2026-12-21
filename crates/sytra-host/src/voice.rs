//! Managed local Whisper recognition worker for streaming voice input.
use std::fs::OpenOptions;
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex, atomic::{AtomicU64, Ordering}};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::{EnvProvisioner, apply_desktop_priority, kill_process_tree};

const MODEL_ID: &str = "Systran/faster-whisper-base";
const MODEL_REVISION: &str = "ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66";

#[derive(Debug, Clone, Serialize)]
pub struct VoiceRuntimeStatus {
    pub env_ready: bool,
    pub whisper_model_ready: bool,
    pub server_running: bool,
    pub installing: bool,
    pub stage: String,
    pub message: String,
    pub error: Option<String>,
    pub active_port: Option<u16>,
    pub model_dir: String,
    pub model: String,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct VoiceTranscriptResponse {
    pub text: String,
    pub language: String,
    pub duration_sec: f64,
    #[serde(default)]
    pub language_probability: f64,
}

#[derive(Clone, Default)]
struct Setup {
    installing: bool,
    message: String,
    error: Option<String>,
}

#[derive(Clone)]
struct Worker {
    pid: u32,
    port: u16,
    token: String,
}

#[derive(Clone)]
pub struct VoiceService {
    workspace: PathBuf,
    worker: Arc<Mutex<Option<Worker>>>,
    startup: Arc<Mutex<()>>,
    setup: Arc<Mutex<Setup>>,
    generation: Arc<AtomicU64>,
}

fn model_ready(dir: &Path) -> bool {
    std::fs::read_to_string(dir.join(".model-ready")).is_ok_and(|s| s.trim() == MODEL_REVISION)
        && ["model.bin", "config.json", "tokenizer.json", "vocabulary.txt"].iter().all(|name| {
            dir.join(name).metadata().is_ok_and(|m| m.is_file() && m.len() > 0)
        })
}

fn client(timeout: Duration) -> Result<reqwest::blocking::Client, String> {
    reqwest::blocking::Client::builder().no_proxy()
        .redirect(reqwest::redirect::Policy::none()).timeout(timeout).build().map_err(|e| e.to_string())
}

fn healthy(worker: &Worker) -> bool {
    client(Duration::from_millis(600)).and_then(|client| {
        client.get(format!("http://127.0.0.1:{}/health", worker.port))
            .bearer_auth(&worker.token).send().map_err(|e| e.to_string())
    }).is_ok_and(|r| r.status().is_success())
}

impl VoiceService {
    pub fn new(workspace: &Path) -> Self {
        Self {
            workspace: workspace.to_path_buf(),
            worker: Arc::new(Mutex::new(None)),
            startup: Arc::new(Mutex::new(())),
            setup: Arc::new(Mutex::new(Setup::default())),
            generation: Arc::new(AtomicU64::new(0)),
        }
    }

    fn model_dir(&self) -> PathBuf {
        self.workspace.join("voice-models/whisper-base")
    }

    pub fn status(&self) -> VoiceRuntimeStatus {
        let env_ready = EnvProvisioner::new(&self.workspace).is_voice_provisioned();
        let dir = self.model_dir();
        let ready = model_ready(&dir);
        let worker = self.worker.lock().unwrap_or_else(|p| p.into_inner()).clone();
        let running = worker.as_ref().is_some_and(healthy);
        let setup = self.setup.lock().unwrap_or_else(|p| p.into_inner()).clone();
        let stage = if setup.installing {
            if !env_ready { "installing_env" } else if !ready { "downloading_model" } else { "starting" }
        } else if running { "ready" } else if setup.error.is_some() { "error" }
        else if ready && env_ready { "installed" } else { "idle" };
        VoiceRuntimeStatus {
            env_ready, whisper_model_ready: ready, server_running: running,
            installing: setup.installing, stage: stage.into(), message: setup.message,
            error: setup.error, active_port: worker.filter(|_| running).map(|w| w.port),
            model_dir: dir.display().to_string(), model: MODEL_ID.into(),
        }
    }

    pub fn setup_whisper_async(&self) -> VoiceRuntimeStatus {
        {
            let mut setup = self.setup.lock().unwrap_or_else(|p| p.into_inner());
            if setup.installing { drop(setup); return self.status(); }
            setup.installing = true;
            setup.error = None;
            setup.message = "Preparing multilingual Whisper base (CPU INT8, approximately 148 MB).".into();
        }
        let svc = self.clone();
        std::thread::spawn(move || {
            let result = svc.ensure_running();
            let mut setup = svc.setup.lock().unwrap_or_else(|p| p.into_inner());
            setup.installing = false;
            match result {
                Ok(_) => { setup.message = "Whisper live recognition ready.".into(); setup.error = None; }
                Err(error) => { setup.message.clear(); setup.error = Some(error); }
            }
        });
        self.status()
    }

    fn ensure_running(&self) -> Result<Worker, String> {
        let _guard = self.startup.lock().map_err(|_| "Whisper startup lock failed")?;
        let generation = self.generation.load(Ordering::SeqCst);
        if let Some(worker) = self.worker.lock().unwrap_or_else(|p| p.into_inner()).clone() {
            if healthy(&worker) { return Ok(worker); }
            kill_process_tree(worker.pid);
        }
        let python = EnvProvisioner::new(&self.workspace).ensure_voice().map_err(|e| e.to_string())?;
        if self.generation.load(Ordering::SeqCst) != generation {
            return Err("Voice startup cancelled.".into());
        }
        let port = TcpListener::bind("127.0.0.1:0").and_then(|l| l.local_addr()).map_err(|e| e.to_string())?.port();
        let token = format!("{}{}", uuid::Uuid::new_v4().simple(), uuid::Uuid::new_v4().simple());
        let dir = self.model_dir();
        std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        let log = OpenOptions::new().create(true).append(true).open(dir.join("voice.log")).map_err(|e| e.to_string())?;
        let mut command = Command::new(python);
        apply_desktop_priority(&mut command);
        command.args(["-m", "sytra_runner.voice_engine", "--port", &port.to_string(), "--model-dir"])
            .arg(&dir).current_dir(&self.workspace)
            .env("PYTHONPATH", self.workspace.join("runner"))
            .env("SYTRA_VOICE_TOKEN", &token).env("HF_HUB_DISABLE_TELEMETRY", "1")
            .stdin(Stdio::null()).stdout(log.try_clone().map_err(|e| e.to_string())?).stderr(log);
        let mut child = command.spawn().map_err(|e| format!("Cannot start Whisper: {e}"))?;
        let worker = Worker { pid: child.id(), port, token };
        *self.worker.lock().unwrap_or_else(|p| p.into_inner()) = Some(worker.clone());
        let deadline = Instant::now() + Duration::from_secs(300);
        while Instant::now() < deadline && self.generation.load(Ordering::SeqCst) == generation {
            if let Ok(Some(status)) = child.try_wait() {
                *self.worker.lock().unwrap_or_else(|p| p.into_inner()) = None;
                return Err(format!("Whisper exited ({status}). See {}", dir.join("voice.log").display()));
            }
            if healthy(&worker) {
                let slot = self.worker.clone();
                let pid = worker.pid;
                std::thread::spawn(move || {
                    let _ = child.wait();
                    let mut active = slot.lock().unwrap_or_else(|p| p.into_inner());
                    if active.as_ref().is_some_and(|w| w.pid == pid) { *active = None; }
                });
                return Ok(worker);
            }
            std::thread::sleep(Duration::from_millis(200));
        }
        kill_process_tree(worker.pid);
        let _ = child.wait();
        *self.worker.lock().unwrap_or_else(|p| p.into_inner()) = None;
        Err(format!("Whisper startup cancelled or timed out. See {}", dir.join("voice.log").display()))
    }

    pub fn transcribe(&self, audio_base64: &str, language: Option<&str>, partial: bool) -> Result<VoiceTranscriptResponse, String> {
        if audio_base64.len() > 6 * 1024 * 1024 { return Err("Audio is too large.".into()); }
        let worker = self.ensure_running()?;
        let response = client(Duration::from_secs(60))?
            .post(format!("http://127.0.0.1:{}/stt", worker.port)).bearer_auth(&worker.token)
            .json(&json!({"audio_base64": audio_base64, "language": language.unwrap_or("auto"), "partial": partial}))
            .send().map_err(|e| e.to_string())?;
        if !response.status().is_success() { return Err(response.text().unwrap_or_default()); }
        response.json().map_err(|e| e.to_string())
    }

    pub fn stop(&self) -> Result<(), String> {
        self.generation.fetch_add(1, Ordering::SeqCst);
        if let Some(worker) = self.worker.lock().unwrap_or_else(|p| p.into_inner()).take() {
            kill_process_tree(worker.pid);
        }
        Ok(())
    }
}
