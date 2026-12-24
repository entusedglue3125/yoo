use std::{
    env,
    io::{self, Read},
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
    cursor_before: (i32, i32),
    cursor_after: (i32, i32),
    latency_ms: u128,
    detail: String,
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

fn parse_key(name: &str) -> Option<Key> {
    let lower = name.trim().to_lowercase();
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
            let mut chars = lower.chars();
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

fn cmd_cursor() -> Result<(), String> {
    let enigo = Enigo::new(&Settings::default()).map_err(|e| format!("Enigo init failed: {e}"))?;
    let (x, y) = enigo.location().map_err(|e| format!("location failed: {e}"))?;
    println!(
        "{}",
        serde_json::to_string(&CursorResp {
            ok: true,
            backend: "enigo-x11rb",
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
    let t0 = Instant::now();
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

    let mut enigo = Enigo::new(&Settings::default()).map_err(|e| format!("Enigo init failed: {e}"))?;
    let cursor_before = enigo.location().unwrap_or((0, 0));
    let action_lower = req.action.to_lowercase();

    let detail: String;
    if req.dry_run {
        if let (Some(tx), Some(ty)) = (req.x, req.y) {
            if action_lower == "move" || action_lower == "hover" {
                smooth_move(&mut enigo, tx, ty, req.smooth)?;
                detail = format!("Dry-run cursor {} to ({tx}, {ty})", if action_lower == "hover" { "hovered" } else { "moved" });
            } else {
                // Reversible micro-move check without mutating UI or displacing user's cursor permanently
                enigo
                    .move_mouse(cursor_before.0 + 2, cursor_before.1, Coordinate::Abs)
                    .map_err(|e| format!("dry_run probe failed: {e}"))?;
                thread::sleep(Duration::from_millis(12));
                enigo
                    .move_mouse(cursor_before.0, cursor_before.1, Coordinate::Abs)
                    .map_err(|e| format!("dry_run restore failed: {e}"))?;
                detail = format!(
                    "Dry-run verified X11 Enigo permission for '{}' targeting ({tx}, {ty})",
                    req.action
                );
            }
        } else {
            detail = format!("Dry-run verified X11 Enigo connection for '{}'", req.action);
        }
    } else {
        match action_lower.as_str() {
            "move" => {
                let (tx, ty) = (
                    req.x.ok_or("move requires x")?,
                    req.y.ok_or("move requires y")?,
                );
                smooth_move(&mut enigo, tx, ty, req.smooth)?;
                detail = format!("Moved cursor to ({tx}, {ty})");
            }
            "hover" => {
                let (tx, ty) = (
                    req.x.ok_or("hover requires x")?,
                    req.y.ok_or("hover requires y")?,
                );
                smooth_move(&mut enigo, tx, ty, req.smooth)?;
                let dwell = req.dwell_ms.unwrap_or(220).min(3000);
                if dwell > 0 {
                    thread::sleep(Duration::from_millis(dwell));
                }
                detail = format!("Hovered at ({tx}, {ty}) for {dwell}ms");
            }
            "click" => {
                if let (Some(tx), Some(ty)) = (req.x, req.y) {
                    smooth_move(&mut enigo, tx, ty, req.smooth)?;
                }
                let btn = parse_button(&req.button);
                enigo
                    .button(btn, Direction::Click)
                    .map_err(|e| format!("click failed: {e}"))?;
                detail = format!("Clicked {:?} at {:?}", btn, enigo.location().ok());
            }
            "double_click" => {
                if let (Some(tx), Some(ty)) = (req.x, req.y) {
                    smooth_move(&mut enigo, tx, ty, req.smooth)?;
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
                    smooth_move(&mut enigo, tx, ty, req.smooth)?;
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
                smooth_move(&mut enigo, sx, sy, req.smooth)?;
                thread::sleep(Duration::from_millis(35));
                enigo
                    .button(btn, Direction::Press)
                    .map_err(|e| format!("drag press failed: {e}"))?;
                thread::sleep(Duration::from_millis(45));
                smooth_move_steps(&mut enigo, ex, ey, true, 18, 9)?;
                thread::sleep(Duration::from_millis(45));
                enigo
                    .button(btn, Direction::Release)
                    .map_err(|e| format!("drag release failed: {e}"))?;
                detail = format!("Dragged from ({sx}, {sy}) to ({ex}, {ey})");
            }
            "scroll" => {
                if let (Some(tx), Some(ty)) = (req.x, req.y) {
                    smooth_move(&mut enigo, tx, ty, req.smooth)?;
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
                    for &k in &parsed[..parsed.len() - 1] {
                        enigo
                            .key(k, Direction::Press)
                            .map_err(|e| format!("key press failed: {e}"))?;
                    }
                    enigo
                        .key(*parsed.last().unwrap(), Direction::Click)
                        .map_err(|e| format!("key click failed: {e}"))?;
                    for &k in parsed[..parsed.len() - 1].iter().rev() {
                        enigo
                            .key(k, Direction::Release)
                            .map_err(|e| format!("key release failed: {e}"))?;
                    }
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
    }

    let cursor_after = enigo.location().unwrap_or(cursor_before);
    println!(
        "{}",
        serde_json::to_string(&ActResp {
            ok: true,
            backend: "enigo-x11rb",
            action: req.action,
            dry_run: req.dry_run,
            cursor_before,
            cursor_after,
            latency_ms: t0.elapsed().as_millis(),
            detail,
        })
        .unwrap()
    );
    Ok(())
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let res = match args.first().map(|s| s.as_str()) {
        Some("cursor") => cmd_cursor(),
        Some("capture") => cmd_capture(&args[1..]),
        Some("act") => cmd_act(&args[1..]),
        _ => Err("Usage: yo-actuate <cursor|capture|act> [args...]".to_string()),
    };

    if let Err(err) = res {
        println!(
            "{}",
            serde_json::json!({ "ok": false, "error": err })
        );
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
}
