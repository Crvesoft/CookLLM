//! NInfer 转换执行、实时日志与进度解析及进程树取消清理。

use std::{
    fs,
    io::{BufRead, BufReader},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::{atomic::Ordering, Mutex},
};
use tauri::{AppHandle, Emitter};
use tauri_plugin_dialog::DialogExt;

use crate::config::read_config;
use crate::process::emit_log;

use super::{
    bundle::find_bundle_root_at,
    effective_converter_dir,
    inspect::inspect_gguf_for_ninfer_impl,
    ConvertGuard, NinferConvertLogEvent, NinferConvertOptions, NinferConvertProgress,
    NinferConvertResult, ACTIVE_CONVERT_PID, CONVERT_CANCEL, CONVERT_RUNNING,
};

#[tauri::command]
pub(crate) async fn pick_ninfer_output_file(
    app: AppHandle,
    default_name: Option<String>,
    default_dir: Option<String>,
) -> Result<String, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let mut builder = app.dialog().file().add_filter("NInfer 模型 (*.ninfer)", &["ninfer"]);
        if let Some(name) = default_name.as_deref().filter(|s| !s.trim().is_empty()) {
            builder = builder.set_file_name(name.trim());
        }
        if let Some(dir) = default_dir.as_deref().map(Path::new).filter(|p| p.is_dir()) {
            builder = builder.set_directory(dir);
        }
        let Some(picked) = builder.blocking_save_file() else {
            return Ok(String::new());
        };
        let Some(path) = picked.as_path() else {
            return Ok(String::new());
        };
        let mut out = path.to_path_buf();
        if out
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| !e.eq_ignore_ascii_case("ninfer"))
            .unwrap_or(true)
        {
            out.set_extension("ninfer");
        }
        Ok(out.to_string_lossy().to_string())
    })
    .await
    .map_err(|e| format!("选择输出路径失败：{e}"))?
}

fn emit_convert_progress(
    app: &AppHandle,
    phase: &str,
    percent: u32,
    current: u32,
    total: u32,
    message: impl Into<String>,
) {
    let _ = app.emit(
        "ninfer-convert-progress",
        NinferConvertProgress {
            phase: phase.into(),
            percent: percent.min(100),
            current,
            total,
            message: message.into(),
        },
    );
}

fn emit_convert_log(app: &AppHandle, stream: &str, line: impl Into<String>) {
    let text = line.into();
    let _ = app.emit(
        "ninfer-convert-log",
        NinferConvertLogEvent {
            stream: stream.into(),
            line: text.clone(),
        },
    );
    emit_log(app, if stream == "stderr" { "stderr" } else { "system" }, text);
}

fn terminate_pid_tree(pid: u32) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        let _ = Command::new("taskkill")
            .args(["/PID", &pid.to_string(), "/T", "/F"])
            .creation_flags(0x08000000)
            .output();
    }
    #[cfg(not(windows))]
    {
        let _ = Command::new("kill").args(["-TERM", &pid.to_string()]).output();
    }
}

#[tauri::command]
pub(crate) async fn cancel_ninfer_convert() -> Result<(), String> {
    CONVERT_CANCEL.store(true, Ordering::Relaxed);
    let pid = ACTIVE_CONVERT_PID.lock().ok().and_then(|guard| *guard);
    if let Some(pid) = pid {
        let _ = tauri::async_runtime::spawn_blocking(move || terminate_pid_tree(pid)).await;
    }
    Ok(())
}

#[tauri::command]
pub(crate) async fn convert_gguf_to_ninfer(
    app: AppHandle,
    options: NinferConvertOptions,
) -> Result<NinferConvertResult, String> {
    if CONVERT_RUNNING
        .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
        .is_err()
    {
        return Err("已有模型转换任务正在进行中，请等待完成或先取消".into());
    }
    CONVERT_CANCEL.store(false, Ordering::Relaxed);

    let config = read_config(&app)?;
    let converter_dir = effective_converter_dir(&app, &config)?;

    tauri::async_runtime::spawn_blocking(move || {
        let _guard = ConvertGuard;

        let layout = find_bundle_root_at(&converter_dir).ok_or_else(|| {
            "NInfer 转换整合包尚未安装或文件不完整，请先下载安装转换整合包".to_string()
        })?;

        let inspection = inspect_gguf_for_ninfer_impl(&options.gguf_path)?;
        if !inspection.compatible {
            return Err(inspection
                .block_reason
                .unwrap_or_else(|| "该 GGUF 模型暂不兼容 NInfer v3 转换".into()));
        }

        let source_gguf = inspection
            .split_info
            .as_ref()
            .map(|g| g.primary_path.clone())
            .unwrap_or_else(|| options.gguf_path.clone());

        let out_path = PathBuf::from(options.output_path.trim());
        if options.output_path.trim().is_empty() {
            return Err("请指定输出的 .ninfer 文件路径".into());
        }
        if out_path.exists() {
            return Err(format!("输出文件已存在：{}", out_path.display()));
        }

        let mut cmd = Command::new(&layout.python_exe);
        cmd.current_dir(&layout.root)
            .env("PYTHONUTF8", "1")
            .env("PYTHONIOENCODING", "utf-8")
            .arg("-u")
            .arg(&layout.wrapper_py)
            .arg("--gguf")
            .arg(&source_gguf)
            .arg("--out")
            .arg(&out_path)
            .arg("--device")
            .arg("cpu")
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        if let Some(name) = options.instance_name.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            cmd.arg("--name").arg(name);
        }
        if let Some(aux) = options.aux_dir.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            cmd.arg("--aux-dir").arg(aux);
        }
        if options.auto_reconstruct {
            cmd.arg("--auto-reconstruct");
        }
        if options.include_mtp && inspection.has_mtp {
            cmd.arg("--include-mtp");
        }
        if let Some(vision) = options.vision_path.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            if !Path::new(vision).is_file() {
                return Err(format!("视觉模型文件不存在：{vision}"));
            }
            cmd.arg("--vision").arg(vision);
        }
        if let Some(dflash2) = options.dflash2_path.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            if !Path::new(dflash2).exists() {
                return Err(format!("DFlash2 草稿权重不存在：{dflash2}"));
            }
            cmd.arg("--dflash2").arg(dflash2);
        }
        if let Some(tpl) = options.chat_template_path.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            if !Path::new(tpl).is_file() {
                return Err(format!("对话模板文件不存在：{tpl}"));
            }
            cmd.arg("--chat-template").arg(tpl);
        }
        if options.proposal {
            cmd.arg("--proposal");
        }
        if let Some(recipe) = options.recipe.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            cmd.arg("--recipe").arg(recipe);
        }

        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x08000000);
        }

        emit_convert_progress(&app, "prepare", 1, 0, 0, "正在启动转换器...");
        let mut child = cmd.spawn().map_err(|e| format!("启动转换进程失败：{e}"))?;
        let pid = child.id();
        if let Ok(mut guard) = ACTIVE_CONVERT_PID.lock() {
            *guard = Some(pid);
        }

        let stdout = child.stdout.take();
        let stderr = child.stderr.take();

        let app_out = app.clone();
        let out_handle = std::thread::spawn(move || {
            let Some(stream) = stdout else { return };
            let reader = BufReader::new(stream);
            let mut saw_structured_tensor = false;
            for line in reader.lines().map_while(Result::ok) {
                if let Some(json_str) = line.strip_prefix("[COOKLLM_PROGRESS] ") {
                    if let Ok(val) = serde_json::from_str::<serde_json::Value>(json_str) {
                        let phase = val.get("phase").and_then(|v| v.as_str()).unwrap_or("convert");
                        let percent = val.get("percent").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
                        let current = val.get("current").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
                        let total = val.get("total").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
                        let msg = val.get("message").and_then(|v| v.as_str()).unwrap_or("");
                        if current > 0 && total > 0 {
                            saw_structured_tensor = true;
                        }
                        emit_convert_progress(&app_out, phase, percent, current, total, msg);
                        continue;
                    }
                }
                if !saw_structured_tensor {
                    if let Some((current, total, pct, msg)) = parse_tensor_progress_line(&line) {
                        emit_convert_progress(&app_out, "convert", pct, current, total, &msg);
                    }
                }
                emit_convert_log(&app_out, "stdout", line);
            }
        });

        let app_err = app.clone();
        let err_lines: std::sync::Arc<Mutex<Vec<String>>> = std::sync::Arc::new(Mutex::new(Vec::new()));
        let err_store = err_lines.clone();
        let err_handle = std::thread::spawn(move || {
            let Some(stream) = stderr else { return };
            let reader = BufReader::new(stream);
            for line in reader.lines().map_while(Result::ok) {
                if let Ok(mut list) = err_store.lock() {
                    if list.len() > 20 {
                        list.remove(0);
                    }
                    list.push(line.clone());
                }
                emit_convert_log(&app_err, "stderr", line);
            }
        });

        let status = child.wait().map_err(|e| format!("等待转换进程失败：{e}"))?;
        let _ = out_handle.join();
        let _ = err_handle.join();

        if CONVERT_CANCEL.load(Ordering::Relaxed) {
            return Err("[COOKLLM_CANCELLED] 转换已取消".into());
        }
        if !status.success() {
            let tail = err_lines
                .lock()
                .ok()
                .and_then(|list| {
                    list.iter()
                        .rev()
                        .find_map(|l| l.strip_prefix("[COOKLLM_ERROR] ").map(str::to_string))
                        .or_else(|| list.last().cloned())
                })
                .unwrap_or_else(|| format!("退出码 {:?}", status.code()));
            return Err(format!("转换失败：{tail}"));
        }

        if !out_path.is_file() {
            return Err("转换进程已退出，但未找到生成的 .ninfer 文件".into());
        }

        let mut parts = vec![out_path.to_string_lossy().to_string()];
        let mut total_size = fs::metadata(&out_path).map(|m| m.len()).unwrap_or(0);
        if let (Some(parent), Some(fname)) = (out_path.parent(), out_path.file_name().and_then(|n| n.to_str())) {
            let prefix = format!("{fname}.part-");
            let mut extra: Vec<_> = fs::read_dir(parent)
                .ok()
                .into_iter()
                .flatten()
                .flatten()
                .filter_map(|e| {
                    let p = e.path();
                    let name = p.file_name()?.to_str()?;
                    if name.starts_with(&prefix) && p.is_file() {
                        Some(p)
                    } else {
                        None
                    }
                })
                .collect();
            extra.sort();
            for p in extra {
                total_size += fs::metadata(&p).map(|m| m.len()).unwrap_or(0);
                parts.push(p.to_string_lossy().to_string());
            }
        }

        Ok(NinferConvertResult {
            output_path: out_path.to_string_lossy().to_string(),
            size_bytes: total_size,
            parts,
        })
    })
    .await
    .map_err(|e| format!("转换任务中断：{e}"))?
}

pub(super) fn parse_tensor_progress_line(line: &str) -> Option<(u32, u32, u32, String)> {
    let trimmed = line.trim();
    let rest = trimmed.strip_prefix('[')?;
    let (counts, after) = rest.split_once(']')?;
    let (cur_str, tot_str) = counts.split_once('/')?;
    let current: u32 = cur_str.trim().parse().ok()?;
    let total: u32 = tot_str.trim().parse().ok()?;
    if current == 0 || total == 0 || current > total {
        return None;
    }
    let label = after.trim().split(':').next().unwrap_or("").trim();
    if label.is_empty() {
        return None;
    }
    let pct = 10u32 + ((((current - 1) as u64 * 87) / total as u64) as u32);
    Some((current, total, pct.min(97), format!("[{current}/{total}] {label}")))
}
