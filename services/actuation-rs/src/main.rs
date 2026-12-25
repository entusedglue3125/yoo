use std::{
    env,
    io::{self, BufRead, Read, Write},
    path::PathBuf,
    thread,
    time::{Duration, Instant},
};

use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64};
use enigo::{
    Axis, Button, Coordinate, Direction, Enigo, Key, Keyboard, Mouse, Settings,
    agent::{Agent, Token},
};
use image::{ColorType, ImageEncoder, codecs::jpeg::JpegEncoder};
use serde::{Deserialize, Serialize};
use xcap::Monitor;

const BACKEND_NAME: &str = "yo-actuate";

#[derive(Debug, Deserialize)]
struct GuiActionRequest {
    action: String,
    #[serde(default)]
    x: Option<i32>,
    #[serde(default)]
    y: Option<i32>,
    #[serde(default)]
    end_x: Option<i32>,
    #[serde(default)]
    end_y: Option<i32>,
    #[serde(default = "default_button")]
    button: String,
    #[serde(default)]
    dx: i32,
    #[serde(default)]
    dy: i32,
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    keys: Vec<String>,
    #[serde(default = "default_true")]
    smooth: bool,
    #[serde(default)]
    dry_run: bool,
    #[serde(default)]
    dwell_ms: Option<u64>,
    #[serde(default)]
    tokens: Vec<Token>,
}

fn default_button() -> String {
    "left".to_string()
}

fn default_true() -> bool {
    true
}

#[derive(Debug, PartialEq, Eq)]
enum DaemonCommand {
    Ping,
    Cursor,
    Quit,
    Act(String), // raw JSON payload or parsed later
}

#[derive(Debug, Serialize)]
struct CursorResp {
    ok: bool,
    backend: &'static str,
    x: i32,
    y: i32,
}

#[derive(Debug, Serialize)]
struct CaptureResp {
    ok: bool,
    backend: &'static str,
    monitor: String,
    x: i32,
    y: i32,
    width: u32,
    height: u32,
    scale_factor: f32,
    output: Option<String>,
    image_base64: Option<String>,
    latency_ms: u128,
}

#[derive(Debug, Serialize)]
struct ActResp {
    ok: bool,
    backend: &'static str,
    action: String,
    dry_run: bool,
    injected: bool,
    cursor_before: (i32, i32),
    cursor_after: (i32, i32),
    latency_ms: u128,
    detail: String,
}

/// RAII guard that guarantees a pressed mouse button is released on Drop (error, panic, or early return).
struct ButtonGuard<'a> {
    enigo: &'a mut Enigo,
    button: Button,
    active: bool,
}

impl<'a> ButtonGuard<'a> {
    fn press(enigo: &'a mut Enigo, button: Button) -> Result<Self, String> {
        enigo
            .button(button, Direction::Press)
            .map_err(|e| format!("button press failed: {e}"))?;
        Ok(Self {
            enigo,
            button,
            active: true,
        })
    }

    fn release(&mut self) -> Result<(), String> {
        if self.active {
            self.active = false;
            self.enigo
                .button(self.button, Direction::Release)
                .map_err(|e| format!("button release failed: {e}"))?;
        }
        Ok(())
    }
}

impl Drop for ButtonGuard<'_> {
    fn drop(&mut self) {
        if self.active {
            let _ = self.enigo.button(self.button, Direction::Release);
            self.active = false;
        }
    }
}

/// RAII guard that guarantees pressed modifier keys are released in reverse order on Drop.
struct ModifierGuard<'a> {
    enigo: &'a mut Enigo,
    held: Vec<Key>,
}

impl<'a> ModifierGuard<'a> {
    fn new(enigo: &'a mut Enigo) -> Self {
        Self {
            enigo,
            held: Vec::new(),
        }
    }

    fn press(&mut self, key: Key) -> Result<(), String> {
        self.enigo
            .key(key, Direction::Press)
            .map_err(|e| format!("key press failed: {e}"))?;
        self.held.push(key);
        Ok(())
    }

    fn release_all(&mut self) -> Result<(), String> {
        let mut first_err: Option<String> = None;
        while let Some(key) = self.held.pop() {
            if let Err(e) = self.enigo.key(key, Direction::Release)
                && first_err.is_none()
            {
                first_err = Some(format!("key release failed: {e}"));
            }
        }
        match first_err {
            Some(err) => Err(err),
            None => Ok(()),
        }
    }
}

impl Drop for ModifierGuard<'_> {
    fn drop(&mut self) {
        while let Some(key) = self.held.pop() {
            let _ = self.enigo.key(key, Direction::Release);
        }
    }
}

fn parse_button(name: &str) -> Button {
    match name.to_lowercase().trim() {
        "right" => Button::Right,
        "middle" => Button::Middle,
        "back" => Button::Back,
        "forward" => Button::Forward,
        _ => Button::Left,
    }
}

/// Parse a key name into an Enigo `Key`.
/// Named keys are matched case-insensitively; single-character keys preserve exact casing
/// so callers distinguishing `'A'` vs `'a'` are respected.
fn parse_key(name: &str) -> Option<Key> {
    let trimmed = name.trim();
    let lower = trimmed.to_lowercase();
    match lower.as_str() {
        "ctrl" | "control" | "lctrl" => Some(Key::Control),
        "rctrl" => Some(Key::RControl),
        "alt" | "lalt" => Some(Key::Alt),
        "shift" | "lshift" => Some(Key::Shift),
        "rshift" => Some(Key::RShift),
        "super" | "meta" | "win" | "cmd" | "command" => Some(Key::Meta),
        "enter" | "return" => Some(Key::Return),
        "tab" => Some(Key::Tab),
        "esc" | "escape" => Some(Key::Escape),
        "space" => Some(Key::Space),
        "backspace" => Some(Key::Backspace),
        "delete" | "del" => Some(Key::Delete),
        "home" => Some(Key::Home),
        "end" => Some(Key::End),
        "pageup" | "pgup" => Some(Key::PageUp),
        "pagedown" | "pgdn" => Some(Key::PageDown),
        "up" => Some(Key::UpArrow),
        "down" => Some(Key::DownArrow),
        "left" => Some(Key::LeftArrow),
        "right" => Some(Key::RightArrow),
        "capslock" => Some(Key::CapsLock),
        "f1" => Some(Key::F1),
        "f2" => Some(Key::F2),
        "f3" => Some(Key::F3),
        "f4" => Some(Key::F4),
        "f5" => Some(Key::F5),
        "f6" => Some(Key::F6),
        "f7" => Some(Key::F7),
        "f8" => Some(Key::F8),
        "f9" => Some(Key::F9),
        "f10" => Some(Key::F10),
        "f11" => Some(Key::F11),
        "f12" => Some(Key::F12),
        _ => {
            let mut chars = trimmed.chars();
            if let (Some(ch), None) = (chars.next(), chars.next()) {
                Some(Key::Unicode(ch))
            } else {
                None
            }
        }
    }
}

fn smooth_move_steps(
    enigo: &mut Enigo,
    target_x: i32,
    target_y: i32,
    smooth: bool,
    steps: i32,
    step_delay_ms: u64,
) -> Result<(), String> {
    if !smooth {
        return enigo
            .move_mouse(target_x, target_y, Coordinate::Abs)
            .map_err(|e| format!("move_mouse failed: {e}"));
    }
    let (start_x, start_y) = enigo.location().unwrap_or((target_x, target_y));
    let n = steps.max(1);
    for i in 1..=n {
        let t = i as f32 / n as f32;
        // ease-out quadratic along straight start -> target segment
        let ease = 1.0 - (1.0 - t) * (1.0 - t);
        let px = start_x + ((target_x - start_x) as f32 * ease).round() as i32;
        let py = start_y + ((target_y - start_y) as f32 * ease).round() as i32;
        enigo
            .move_mouse(px, py, Coordinate::Abs)
            .map_err(|e| format!("move_mouse step failed: {e}"))?;
        thread::sleep(Duration::from_millis(step_delay_ms));
    }
    Ok(())
}

fn smooth_move(enigo: &mut Enigo, target_x: i32, target_y: i32, smooth: bool) -> Result<(), String> {
    smooth_move_steps(enigo, target_x, target_y, smooth, 8, 8)
}

fn ensure_enigo(slot: &mut Option<Enigo>) -> Result<&mut Enigo, String> {
    if slot.is_none() {
        let enigo = Enigo::new(&Settings::default()).map_err(|e| format!("Enigo init failed: {e}"))?;
        *slot = Some(enigo);
    }
    Ok(slot.as_mut().unwrap())
}

fn build_dry_run_resp(req: &GuiActionRequest, cursor_before: (i32, i32), t0: Instant) -> ActResp {
    let detail = match (req.x, req.y) {
        (Some(tx), Some(ty)) => format!(
            "Dry-run no-op for '{}' targeting ({tx}, {ty})",
            req.action
        ),
        _ => format!("Dry-run no-op for '{}'", req.action),
    };
    ActResp {
        ok: true,
        backend: BACKEND_NAME,
        action: req.action.clone(),
        dry_run: true,
        injected: false,
        cursor_before,
        cursor_after: cursor_before,
        latency_ms: t0.elapsed().as_millis(),
        detail,
    }
}

fn execute_action(req: GuiActionRequest, enigo_slot: &mut Option<Enigo>) -> Result<ActResp, String> {
    let t0 = Instant::now();
    let action_lower = req.action.to_lowercase();

    // Strict pure no-op for dry_run: no OS pointer/keyboard calls, no wiggle, no Enigo init required.
    if req.dry_run {
        let cursor_before = enigo_slot
            .as_ref()
            .and_then(|e| e.location().ok())
            .unwrap_or((0, 0));
        return Ok(build_dry_run_resp(&req, cursor_before, t0));
    }

    let enigo = ensure_enigo(enigo_slot)?;
    let cursor_before = enigo.location().unwrap_or((0, 0));
    let detail: String;

    match action_lower.as_str() {
        "move" => {
            let (tx, ty) = (
                req.x.ok_or("move requires x")?,
                req.y.ok_or("move requires y")?,
            );
            smooth_move(enigo, tx, ty, req.smooth)?;
            detail = format!("Moved cursor to ({tx}, {ty})");
        }
        "hover" => {
            let (tx, ty) = (
                req.x.ok_or("hover requires x")?,
                req.y.ok_or("hover requires y")?,
            );
            smooth_move(enigo, tx, ty, req.smooth)?;
            let dwell = req.dwell_ms.unwrap_or(220).min(3000);
            if dwell > 0 {
                thread::sleep(Duration::from_millis(dwell));
            }
            detail = format!("Hovered at ({tx}, {ty}) for {dwell}ms");
        }
        "click" => {
            if let (Some(tx), Some(ty)) = (req.x, req.y) {
                smooth_move(enigo, tx, ty, req.smooth)?;
            }
            let btn = parse_button(&req.button);
            enigo
                .button(btn, Direction::Click)
                .map_err(|e| format!("click failed: {e}"))?;
            detail = format!("Clicked {:?} at {:?}", btn, enigo.location().ok());
        }
        "double_click" => {
            if let (Some(tx), Some(ty)) = (req.x, req.y) {
                smooth_move(enigo, tx, ty, req.smooth)?;
            }
            let btn = parse_button(&req.button);
            enigo
                .button(btn, Direction::Click)
                .map_err(|e| format!("double_click 1 failed: {e}"))?;
            thread::sleep(Duration::from_millis(45));
            enigo
                .button(btn, Direction::Click)
                .map_err(|e| format!("double_click 2 failed: {e}"))?;
            detail = format!("Double-clicked {:?} at {:?}", btn, enigo.location().ok());
        }
        "right_click" => {
            if let (Some(tx), Some(ty)) = (req.x, req.y) {
                smooth_move(enigo, tx, ty, req.smooth)?;
            }
            enigo
                .button(Button::Right, Direction::Click)
                .map_err(|e| format!("right_click failed: {e}"))?;
            detail = format!("Right-clicked at {:?}", enigo.location().ok());
        }
        "drag" => {
            let (sx, sy) = (
                req.x.ok_or("drag requires start x")?,
                req.y.ok_or("drag requires start y")?,
            );
            let (ex, ey) = (
                req.end_x.ok_or("drag requires end_x")?,
                req.end_y.ok_or("drag requires end_y")?,
            );
            let btn = parse_button(&req.button);
            smooth_move(enigo, sx, sy, req.smooth)?;
            thread::sleep(Duration::from_millis(35));
            let mut guard = ButtonGuard::press(enigo, btn)?;
            thread::sleep(Duration::from_millis(45));
            smooth_move_steps(guard.enigo, ex, ey, true, 18, 9)?;
            thread::sleep(Duration::from_millis(45));
            guard.release()?;
            detail = format!("Dragged from ({sx}, {sy}) to ({ex}, {ey})");
        }
        "scroll" => {
            if let (Some(tx), Some(ty)) = (req.x, req.y) {
                smooth_move(enigo, tx, ty, req.smooth)?;
                thread::sleep(Duration::from_millis(20));
            }
            // App convention: dy < 0 scrolls DOWN, dy > 0 scrolls UP.
            // Enigo X11 convention: positive length = ScrollDown, negative = ScrollUp.
            let v_ticks = -req.dy;
            if v_ticks != 0 {
                let step = if v_ticks > 0 { 1 } else { -1 };
                for _ in 0..v_ticks.abs().min(40) {
                    enigo
                        .scroll(step, Axis::Vertical)
                        .map_err(|e| format!("scroll vertical failed: {e}"))?;
                    thread::sleep(Duration::from_millis(18));
                }
            }
            if req.dx != 0 {
                let step = if req.dx > 0 { 1 } else { -1 };
                for _ in 0..req.dx.abs().min(40) {
                    enigo
                        .scroll(step, Axis::Horizontal)
                        .map_err(|e| format!("scroll horizontal failed: {e}"))?;
                    thread::sleep(Duration::from_millis(18));
                }
            }
            detail = format!("Scrolled dx={}, dy={}", req.dx, req.dy);
        }
        "type_text" => {
            let txt = req.text.as_deref().ok_or("type_text requires text")?;
            enigo
                .text(txt)
                .map_err(|e| format!("type_text failed: {e}"))?;
            detail = format!("Typed {} chars", txt.chars().count());
        }
        "hotkey" => {
            if req.keys.is_empty() {
                return Err("hotkey requires non-empty keys list".to_string());
            }
            let mut parsed = Vec::with_capacity(req.keys.len());
            for k in &req.keys {
                parsed.push(parse_key(k).ok_or_else(|| format!("Unsupported key: {k}"))?);
            }
            if parsed.len() == 1 {
                enigo
                    .key(parsed[0], Direction::Click)
                    .map_err(|e| format!("key click failed: {e}"))?;
            } else {
                let mut guard = ModifierGuard::new(enigo);
                for &k in &parsed[..parsed.len() - 1] {
                    guard.press(k)?;
                }
                guard
                    .enigo
                    .key(*parsed.last().unwrap(), Direction::Click)
                    .map_err(|e| format!("key click failed: {e}"))?;
                guard.release_all()?;
            }
            detail = format!("Pressed keys {:?}", req.keys);
        }
        "enigo_tokens" => {
            for tok in &req.tokens {
                enigo
                    .execute(tok)
                    .map_err(|e| format!("token execute failed: {e}"))?;
            }
            detail = format!("Executed {} serde tokens", req.tokens.len());
        }
        other => return Err(format!("Unsupported action: {other}")),
    }

    let cursor_after = enigo.location().unwrap_or(cursor_before);
    Ok(ActResp {
        ok: true,
        backend: BACKEND_NAME,
        action: req.action,
        dry_run: false,
        injected: true,
        cursor_before,
        cursor_after,
        latency_ms: t0.elapsed().as_millis(),
        detail,
    })
}

fn parse_daemon_command(line: &str) -> Result<DaemonCommand, String> {
    let val: serde_json::Value =
        serde_json::from_str(line).map_err(|e| format!("Invalid daemon JSON: {e}"))?;
    let obj = val
        .as_object()
        .ok_or_else(|| "Daemon request must be a JSON object".to_string())?;

    let cmd = obj
        .get("cmd")
        .or_else(|| obj.get("op"))
        .and_then(|v| v.as_str())
        .map(|s| s.trim().to_lowercase());

    match cmd.as_deref() {
        Some("ping") => Ok(DaemonCommand::Ping),
        Some("cursor") => Ok(DaemonCommand::Cursor),
        Some("quit") | Some("exit") => Ok(DaemonCommand::Quit),
        Some("act") => {
            let payload_val = obj.get("payload").unwrap_or(&val);
            let raw = serde_json::to_string(payload_val)
                .map_err(|e| format!("Failed to serialize act payload: {e}"))?;
            Ok(DaemonCommand::Act(raw))
        }
        Some(other) => Err(format!("Unsupported daemon command: {other}")),
        None => {
            if obj.contains_key("action") {
                Ok(DaemonCommand::Act(line.to_string()))
            } else {
                Err("Daemon request requires 'cmd', 'op', or 'action'".to_string())
            }
        }
    }
}

fn cmd_daemon(args: &[String]) -> Result<(), String> {
    if args.iter().any(|a| a == "--help" || a == "-h") {
        println!(
            "yo-actuate daemon: persistent NDJSON stdin/stdout actuator\n\
             Commands: ping, cursor, act (with payload or action fields), quit"
        );
        return Ok(());
    }

    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = io::BufWriter::new(stdout.lock());
    let mut enigo_slot: Option<Enigo> = None;

    for line_res in stdin.lock().lines() {
        let line = line_res.map_err(|e| format!("stdin read failed: {e}"))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }

        let resp_json = match parse_daemon_command(trimmed) {
            Ok(DaemonCommand::Ping) => serde_json::json!({
                "ok": true,
                "pong": true,
                "backend": BACKEND_NAME,
            }),
            Ok(DaemonCommand::Cursor) => match ensure_enigo(&mut enigo_slot)
                .and_then(|e| e.location().map_err(|err| format!("location failed: {err}")))
            {
                Ok((x, y)) => serde_json::to_value(CursorResp {
                    ok: true,
                    backend: BACKEND_NAME,
                    x,
                    y,
                })
                .unwrap(),
                Err(err) => serde_json::json!({ "ok": false, "error": err }),
            },
            Ok(DaemonCommand::Quit) => {
                let bye = serde_json::json!({ "ok": true, "bye": true });
                writeln!(out, "{bye}").map_err(|e| format!("stdout write failed: {e}"))?;
                out.flush().map_err(|e| format!("stdout flush failed: {e}"))?;
                return Ok(());
            }
            Ok(DaemonCommand::Act(raw_payload)) => {
                match serde_json::from_str::<GuiActionRequest>(&raw_payload)
                    .map_err(|e| format!("Invalid action JSON: {e}"))
                    .and_then(|req| execute_action(req, &mut enigo_slot))
                {
                    Ok(act_resp) => serde_json::to_value(act_resp).unwrap(),
                    Err(err) => serde_json::json!({ "ok": false, "error": err }),
                }
            }
            Err(err) => serde_json::json!({ "ok": false, "error": err }),
        };

        writeln!(out, "{resp_json}").map_err(|e| format!("stdout write failed: {e}"))?;
        out.flush().map_err(|e| format!("stdout flush failed: {e}"))?;
    }

    Ok(())
}

fn cmd_cursor() -> Result<(), String> {
    let enigo = Enigo::new(&Settings::default()).map_err(|e| format!("Enigo init failed: {e}"))?;
    let (x, y) = enigo.location().map_err(|e| format!("location failed: {e}"))?;
    println!(
        "{}",
        serde_json::to_string(&CursorResp {
            ok: true,
            backend: BACKEND_NAME,
            x,
            y,
        })
        .unwrap()
    );
    Ok(())
}

fn cmd_capture(args: &[String]) -> Result<(), String> {
    let t0 = Instant::now();
    let mut output: Option<PathBuf> = None;
    let mut monitor_idx: Option<usize> = None;
    let mut want_base64 = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--output" if i + 1 < args.len() => {
                output = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--monitor" if i + 1 < args.len() => {
                monitor_idx = args[i + 1].parse::<usize>().ok();
                i += 2;
            }
            "--base64" => {
                want_base64 = true;
                i += 1;
            }
            _ => i += 1,
        }
    }

    let monitors = Monitor::all().map_err(|e| format!("xcap Monitor::all failed: {e}"))?;
    if monitors.is_empty() {
        return Err("No monitors detected by xcap".to_string());
    }
    let cursor_loc = Enigo::new(&Settings::default())
        .ok()
        .and_then(|e| e.location().ok());

    let mon = if let Some(idx) = monitor_idx {
        monitors.get(idx).unwrap_or(&monitors[0])
    } else if let Some((cx, cy)) = cursor_loc {
        monitors
            .iter()
            .find(|m| {
                let mx = m.x().unwrap_or(0);
                let my = m.y().unwrap_or(0);
                let mw = m.width().unwrap_or(0) as i32;
                let mh = m.height().unwrap_or(0) as i32;
                cx >= mx && cx < mx + mw && cy >= my && cy < my + mh
            })
            .or_else(|| monitors.iter().find(|m| m.is_primary().unwrap_or(false)))
            .unwrap_or(&monitors[0])
    } else {
        monitors
            .iter()
            .find(|m| m.is_primary().unwrap_or(false))
            .unwrap_or(&monitors[0])
    };

    let rgba = mon
        .capture_image()
        .map_err(|e| format!("xcap capture_image failed: {e}"))?;
    let w = rgba.width();
    let h = rgba.height();
    let mx = mon.x().unwrap_or(0);
    let my = mon.y().unwrap_or(0);
    let scale = mon.scale_factor().unwrap_or(1.0);
    let name = mon.name().unwrap_or_else(|_| "X11-Monitor".to_string());

    let mut encoded_b64 = None;
    if let Some(ref path) = output {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|e| format!("create_dir_all: {e}"))?;
        }
        rgba.save(path).map_err(|e| format!("image save failed: {e}"))?;
    }

    if want_base64 {
        let rgb = image::DynamicImage::ImageRgba8(rgba).to_rgb8();
        let mut buf = Vec::new();
        let enc = JpegEncoder::new_with_quality(&mut buf, 82);
        enc.write_image(rgb.as_raw(), w, h, ColorType::Rgb8.into())
            .map_err(|e| format!("jpeg encode failed: {e}"))?;
        encoded_b64 = Some(BASE64.encode(buf));
    }

    println!(
        "{}",
        serde_json::to_string(&CaptureResp {
            ok: true,
            backend: "xcap-x11",
            monitor: name,
            x: mx,
            y: my,
            width: w,
            height: h,
            scale_factor: scale,
            output: output.map(|p| p.to_string_lossy().to_string()),
            image_base64: encoded_b64,
            latency_ms: t0.elapsed().as_millis(),
        })
        .unwrap()
    );
    Ok(())
}

fn cmd_act(args: &[String]) -> Result<(), String> {
    let raw_json = if args.first().map(|s| s.as_str()) == Some("--stdin") {
        let mut buf = String::new();
        io::stdin()
            .read_to_string(&mut buf)
            .map_err(|e| format!("stdin read failed: {e}"))?;
        buf
    } else if let Some(first) = args.first() {
        first.clone()
    } else {
        return Err("Missing JSON payload (pass JSON arg or --stdin)".to_string());
    };

    let req: GuiActionRequest =
        serde_json::from_str(&raw_json).map_err(|e| format!("Invalid action JSON: {e}"))?;
    let mut enigo_slot: Option<Enigo> = None;
    let resp = execute_action(req, &mut enigo_slot)?;
    println!("{}", serde_json::to_string(&resp).unwrap());
    Ok(())
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let res = match args.first().map(|s| s.as_str()) {
        Some("daemon") => cmd_daemon(&args[1..]),
        Some("cursor") => cmd_cursor(),
        Some("capture") => cmd_capture(&args[1..]),
        Some("act") => cmd_act(&args[1..]),
        _ => Err("Usage: yo-actuate <daemon|cursor|capture|act> [args...]".to_string()),
    };

    if let Err(err) = res {
        println!("{}", serde_json::json!({ "ok": false, "error": err }));
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn serde_roundtrip_tokens_and_request() {
        let raw = r#"{"action":"enigo_tokens","tokens":[{"MoveMouse":[10,20,"Abs"]}]}"#;
        let req: GuiActionRequest = serde_json::from_str(raw).unwrap();
        assert_eq!(req.action, "enigo_tokens");
        assert_eq!(req.tokens.len(), 1);
    }

    #[test]
    fn dry_run_is_strict_noop() {
        let req: GuiActionRequest = serde_json::from_str(
            r#"{"action":"click","x":100,"y":200,"dry_run":true}"#,
        )
        .unwrap();
        let mut enigo_slot: Option<Enigo> = None;
        let resp = execute_action(req, &mut enigo_slot).expect("dry_run must succeed without X11");
        assert!(resp.ok);
        assert!(resp.dry_run);
        assert!(!resp.injected);
        assert!(enigo_slot.is_none(), "dry_run must not initialize Enigo");
        assert_eq!(resp.cursor_before, resp.cursor_after);
    }

    #[test]
    fn parse_daemon_commands() {
        assert_eq!(
            parse_daemon_command(r#"{"cmd":"ping"}"#).unwrap(),
            DaemonCommand::Ping
        );
        assert_eq!(
            parse_daemon_command(r#"{"op":"cursor"}"#).unwrap(),
            DaemonCommand::Cursor
        );
        assert_eq!(
            parse_daemon_command(r#"{"cmd":"quit"}"#).unwrap(),
            DaemonCommand::Quit
        );
        match parse_daemon_command(r#"{"cmd":"act","payload":{"action":"click","x":5,"y":6,"dry_run":true}}"#).unwrap() {
            DaemonCommand::Act(raw) => {
                let req: GuiActionRequest = serde_json::from_str(&raw).unwrap();
                assert_eq!(req.action, "click");
                assert_eq!(req.x, Some(5));
                assert!(req.dry_run);
            }
            other => panic!("expected Act, got {other:?}"),
        }
        match parse_daemon_command(r#"{"action":"move","x":1,"y":2}"#).unwrap() {
            DaemonCommand::Act(raw) => {
                let req: GuiActionRequest = serde_json::from_str(&raw).unwrap();
                assert_eq!(req.action, "move");
                assert_eq!(req.y, Some(2));
            }
            other => panic!("expected Act, got {other:?}"),
        }
    }

    #[test]
    fn parse_key_casing_and_named_keys() {
        assert_eq!(parse_key("CTRL"), Some(Key::Control));
        assert_eq!(parse_key("Enter"), Some(Key::Return));
        assert_eq!(parse_key("escape"), Some(Key::Escape));
        assert_eq!(parse_key("A"), Some(Key::Unicode('A')));
        assert_eq!(parse_key("a"), Some(Key::Unicode('a')));
        assert_eq!(parse_key("not_a_real_key"), None);
    }
}
