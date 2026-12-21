//! Client for the detached, authenticated per-workspace agent runtime.
use std::fs::{self, OpenOptions};
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use serde::Deserialize;
use serde_json::{json, Value};

static START: Mutex<()> = Mutex::new(());

#[cfg(windows)]
fn startup_name(workspace: &Path) -> String {
    use sha2::{Digest, Sha256};
    let hash = Sha256::digest(workspace.to_string_lossy().as_bytes());
    format!("SytraAgentRuntime-{:x}", u64::from_le_bytes(hash[..8].try_into().expect("hash prefix")))
}

#[cfg(windows)]
const RUN_KEY: &str = r"HKCU\Software\Microsoft\Windows\CurrentVersion\Run";

fn startup_enabled(workspace: &Path) -> bool {
    #[cfg(windows)]
    {
        let mut cmd = Command::new("reg.exe");
        crate::apply_hidden_window(&mut cmd);
        cmd.args(["query", RUN_KEY, "/v", &startup_name(workspace)])
            .stdout(Stdio::null()).stderr(Stdio::null()).status().is_ok_and(|status| status.success())
    }
    #[cfg(not(windows))]
    { let _ = workspace; false }
}

fn set_startup(workspace: &Path, enabled: bool) -> Result<(), String> {
    #[cfg(windows)]
    {
        let name = startup_name(workspace);
        let mut cmd = Command::new("reg.exe");
        crate::apply_hidden_window(&mut cmd);
        if enabled {
            let python = crate::workspace::python_executable(workspace).with_file_name("pythonw.exe");
            let python = python.canonicalize().map_err(|_| "Install the managed Python environment before enabling login startup.")?;
            let script = workspace.join("runner/scripts/start_agent_runtime.py");
            if !script.is_file() { return Err("Agent runtime startup script is missing.".into()); }
            let value = format!("\"{}\" \"{}\" --workspace \"{}\"", python.display(), script.display(), workspace.display());
            cmd.args(["add", RUN_KEY, "/v", &name, "/t", "REG_SZ", "/d", &value, "/f"]);
        } else {
            if !startup_enabled(workspace) { return Ok(()); }
            cmd.args(["delete", RUN_KEY, "/v", &name, "/f"]);
        }
        let output = cmd.output().map_err(|e| e.to_string())?;
        if output.status.success() { Ok(()) } else { Err(String::from_utf8_lossy(&output.stderr).into_owned()) }
    }
    #[cfg(not(windows))]
    { let _ = (workspace, enabled); Err("Login startup is available on Windows.".into()) }
}

#[derive(Deserialize)]
struct Endpoint {
    port: u16,
    token: String,
}

fn endpoint(workspace: &Path) -> Option<Endpoint> {
    let path = workspace.join("agents/runtime/endpoint.json");
    let value: Endpoint = serde_json::from_slice(&fs::read(path).ok()?).ok()?;
    (value.port != 0 && value.token.len() >= 32).then_some(value)
}

fn request(endpoint: &Endpoint, operation: &str, payload: &Value, timeout: Duration) -> Result<Value, String> {
    let client = reqwest::blocking::Client::builder()
        .no_proxy().redirect(reqwest::redirect::Policy::none()).timeout(timeout)
        .build().map_err(|e| e.to_string())?;
    let response = client.post(format!("http://127.0.0.1:{}/{}", endpoint.port, operation))
        .bearer_auth(&endpoint.token).json(payload).send().map_err(|e| e.to_string())?;
    let ok = response.status().is_success();
    let body = response.json::<Value>().map_err(|e| e.to_string())?;
    if !ok {
        return Err(body.get("error").and_then(Value::as_str).unwrap_or("Agent runtime request failed.").to_string());
    }
    Ok(body)
}

fn healthy(workspace: &Path) -> Option<Endpoint> {
    let ep = endpoint(workspace)?;
    request(&ep, "status", &json!({}), Duration::from_millis(750)).ok()?;
    Some(ep)
}

fn ensure(workspace: &Path) -> Result<Endpoint, String> {
    if let Some(ep) = healthy(workspace) {
        return Ok(ep);
    }
    let _guard = START.lock().map_err(|_| "Agent runtime startup lock failed")?;
    if let Some(ep) = healthy(workspace) {
        return Ok(ep);
    }
    let dir = workspace.join("agents/runtime");
    fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let log = OpenOptions::new().create(true).append(true).open(dir.join("daemon.log"))
        .map_err(|e| e.to_string())?;
    let mut command = Command::new(crate::workspace::python_executable(workspace));
    command.args(["-m", "sytra_runner.agent_runtime", "--workspace"])
        .arg(workspace).current_dir(workspace).env("PYTHONPATH", workspace.join("runner"))
        .stdin(Stdio::null()).stdout(log.try_clone().map_err(|e| e.to_string())?).stderr(log);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        // Detached, so routines continue when the desktop window is closed.
        command.creation_flags(0x0000_0008 | 0x0000_0200);
    }
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        command.process_group(0);
    }
    let mut child = command.spawn().map_err(|e| format!("Cannot start agent runtime: {e}"))?;
    let deadline = Instant::now() + Duration::from_secs(15);
    while Instant::now() < deadline {
        if let Some(ep) = healthy(workspace) {
            std::thread::spawn(move || { let _ = child.wait(); });
            return Ok(ep);
        }
        if let Ok(Some(status)) = child.try_wait() {
            // Another process may have won the workspace lock.
            if let Some(ep) = healthy(workspace) { return Ok(ep); }
            if !status.success() { break; }
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    Err(format!("Agent runtime did not start. See {}", dir.join("daemon.log").display()))
}

pub fn dispatch(workspace: &Path, operation: &str, payload: &Value) -> Result<Value, String> {
    if !matches!(operation, "status" | "enable" | "run" | "cancel" | "computer" | "computer_stop" | "startup") {
        return Err("Invalid agent runtime operation.".into());
    }
    let operation = if operation == "startup" {
        set_startup(workspace, payload.get("enabled").and_then(Value::as_bool).ok_or("Missing startup setting.")?)?;
        "status"
    } else { operation };
    let ep = ensure(workspace)?;
    let timeout = if operation == "computer" { Duration::from_secs(1000) } else if operation == "computer_stop" { Duration::from_secs(30) } else { Duration::from_secs(10) };
    let mut result = request(&ep, operation, payload, timeout)?;
    if result.get("jobs").is_some() {
        result["startup_supported"] = json!(cfg!(windows));
        result["startup_enabled"] = json!(startup_enabled(workspace));
    }
    Ok(result)
}

pub fn start_for_scheduled_agents(workspace: &Path) {
    if crate::chat_agents::list_agents(workspace).unwrap_or_default().iter().any(|agent| agent.routine_enabled) {
        let workspace = workspace.to_path_buf();
        std::thread::spawn(move || {
            if let Err(error) = ensure(&workspace) {
                eprintln!("Agent runtime: {error}");
            }
        });
    }
}
