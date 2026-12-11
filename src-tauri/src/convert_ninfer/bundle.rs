//! 转换器整合包生命周期管理：目录探测、GitHub 发布检查、按需下载校验、离线 zip 导入与卸载。

use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{Read, Write},
    path::{Component, Path, PathBuf},
    sync::atomic::Ordering,
};
use tauri::{AppHandle, Emitter};
use tauri_plugin_dialog::DialogExt;

use crate::app_update::{fetch_github_release_with_fallback, CancelFlag, CancelGuard};
use crate::config::{read_config, save_config};
use crate::now_ms;
use crate::system::{build_net_client, with_net_fallback, HF_UA};

use super::{
    default_converter_dir, effective_converter_dir, effective_converter_repo, ensure_dir_writable,
    normalize_github_repo, NinferConverterDownloadProgress, NinferConverterRelease,
    NinferConverterStatus, CONVERTER_DL_CANCEL, CONVERT_RUNNING,
};

pub(super) struct BundleLayout {
    pub(super) root: PathBuf,
    pub(super) python_exe: PathBuf,
    pub(super) wrapper_py: PathBuf,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct BundleManifest {
    #[serde(default)]
    version: Option<String>,
    #[serde(default)]
    upstream_commit: Option<String>,
    #[serde(default)]
    basalt_commit: Option<String>,
}

fn is_windows_lock_or_perm_err(err: &std::io::Error) -> bool {
    err.kind() == std::io::ErrorKind::PermissionDenied
        || matches!(err.raw_os_error(), Some(5) | Some(32))
}

fn rename_with_retry(src: &Path, dst: &Path) -> Result<(), std::io::Error> {
    let mut last_err = None;
    for attempt in 0..10 {
        match fs::rename(src, dst) {
            Ok(()) => return Ok(()),
            Err(err) if attempt < 9 && is_windows_lock_or_perm_err(&err) => {
                last_err = Some(err);
                std::thread::sleep(std::time::Duration::from_millis(200));
            }
            Err(err) => return Err(err),
        }
    }
    Err(last_err.unwrap_or_else(|| std::io::Error::new(std::io::ErrorKind::Other, "rename failed")))
}

fn copy_dir_tree(src: &Path, dst: &Path) -> Result<(), String> {
    fs::create_dir_all(dst).map_err(|e| format!("创建目标目录失败：{e}"))?;
    let entries = fs::read_dir(src).map_err(|e| format!("读取临时目录失败：{e}"))?;
    for entry in entries {
        let entry = entry.map_err(|e| format!("遍历临时目录失败：{e}"))?;
        let src_path = entry.path();
        let dst_path = dst.join(entry.file_name());
        if src_path.is_dir() {
            copy_dir_tree(&src_path, &dst_path)?;
        } else {
            // 优先使用轻量重命名；若文件正被 Windows Defender 只读扫描占用（os error 5/32），回退 fs::copy
            if let Err(err) = fs::rename(&src_path, &dst_path) {
                if !is_windows_lock_or_perm_err(&err) {
                    return Err(format!("移动文件 {} 失败：{err}", entry.file_name().to_string_lossy()));
                }
                let mut copied = false;
                let mut last = None;
                for attempt in 0..5 {
                    match fs::copy(&src_path, &dst_path) {
                        Ok(_) => {
                            copied = true;
                            break;
                        }
                        Err(copy_err) if attempt < 4 && is_windows_lock_or_perm_err(&copy_err) => {
                            last = Some(copy_err);
                            std::thread::sleep(std::time::Duration::from_millis(200));
                        }
                        Err(copy_err) => {
                            last = Some(copy_err);
                            break;
                        }
                    }
                }
                if !copied {
                    let detail = last.map(|e| e.to_string()).unwrap_or_else(|| "unknown error".into());
                    return Err(format!("复制文件 {} 失败：{detail}", entry.file_name().to_string_lossy()));
                }
            }
        }
    }
    Ok(())
}

pub(super) fn find_bundle_root_at(dir: &Path) -> Option<BundleLayout> {
    let py_name = if cfg!(windows) { "python.exe" } else { "python3" };
    let check = |candidate: &Path| -> Option<BundleLayout> {
        let wrapper = candidate.join("cookllm_convert.py");
        let tools_convert = candidate.join("tools").join("convert");
        if !wrapper.is_file() || !tools_convert.is_dir() {
            return None;
        }
        let py_candidates = [
            candidate.join("python").join(py_name),
            candidate.join(py_name),
            candidate.join(".venv").join("Scripts").join(py_name),
            candidate.join(".venv").join("bin").join(py_name),
        ];
        let python_exe = py_candidates.into_iter().find(|p| p.is_file())?;
        Some(BundleLayout {
            root: candidate.to_path_buf(),
            python_exe,
            wrapper_py: wrapper,
        })
    };

    if let Some(found) = check(dir) {
        return Some(found);
    }
    if let Ok(entries) = fs::read_dir(dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                if let Some(found) = check(&p) {
                    return Some(found);
                }
            }
        }
    }
    None
}

pub(super) fn normalize_version_str(raw: &str) -> String {
    raw.trim().trim_start_matches(['v', 'V']).to_ascii_lowercase()
}

fn parse_semver_tuple(raw: &str) -> Option<Vec<u64>> {
    let norm = normalize_version_str(raw);
    let core = norm.split(['-', '+']).next().unwrap_or("");
    if core.is_empty() {
        return None;
    }
    let parts: Option<Vec<u64>> = core.split('.').map(|s| s.parse::<u64>().ok()).collect();
    parts.filter(|v| !v.is_empty())
}

/// 判断本地整合包版本是否已不低于远端发布版本（避免本地为 v1.2.4 时对远端 v1.2.3 误报“可更新”降级）。
pub(super) fn is_converter_up_to_date(local: &str, remote: &str) -> bool {
    let a = normalize_version_str(local);
    let b = normalize_version_str(remote);
    if a.is_empty() || b.is_empty() {
        return false;
    }
    if let (Some(la), Some(rb)) = (parse_semver_tuple(&a), parse_semver_tuple(&b)) {
        let len = la.len().max(rb.len());
        for i in 0..len {
            let lv = *la.get(i).unwrap_or(&0);
            let rv = *rb.get(i).unwrap_or(&0);
            if lv != rv {
                return lv > rv;
            }
        }
        return true;
    }
    a == b
}

fn read_bundle_manifest(root: &Path) -> Option<BundleManifest> {
    let path = root.join("bundle-manifest.json");
    let text = fs::read_to_string(path).ok()?;
    let clean = text.trim_start_matches('\u{feff}').trim();
    serde_json::from_str(clean).ok()
}

pub(super) fn build_converter_status(dir: &Path, repo: String) -> NinferConverterStatus {
    let installed = dir.is_dir();
    if !installed {
        return NinferConverterStatus {
            installed: false,
            ready: false,
            install_dir: dir.to_string_lossy().to_string(),
            repo,
            local_version: None,
            upstream_commit: None,
            basalt_commit: None,
            python_path: None,
            supports_qwen4: false,
            supports_basalt: false,
            issues: vec!["尚未安装模型转换整合包".into()],
        };
    }

    if let Some(layout) = find_bundle_root_at(dir) {
        let supports_qwen4 = layout
            .root
            .join("tools")
            .join("convert")
            .join("qwen4_exp_gguf.py")
            .is_file();
        let supports_basalt = layout.root.join("cookllm_convert_basalt.py").is_file()
            && layout
                .root
                .join("basalt")
                .join("tools")
                .join("convert")
                .join("convert.py")
                .is_file();
        let manifest = read_bundle_manifest(&layout.root);
        let manifest_ver = manifest
            .as_ref()
            .and_then(|m| m.version.as_deref())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        let version_txt = fs::read_to_string(layout.root.join("version.txt"))
            .ok()
            .and_then(|s| s.lines().next().map(str::trim).map(str::to_string))
            .filter(|s| !s.is_empty());
        return NinferConverterStatus {
            installed: true,
            ready: true,
            install_dir: layout.root.to_string_lossy().to_string(),
            repo,
            local_version: manifest_ver.or(version_txt),
            upstream_commit: manifest.as_ref().and_then(|m| m.upstream_commit.clone()),
            basalt_commit: manifest.and_then(|m| m.basalt_commit),
            python_path: Some(layout.python_exe.to_string_lossy().to_string()),
            supports_qwen4,
            supports_basalt,
            issues: Vec::new(),
        };
    }

    let mut issues = Vec::new();
    let py_name = if cfg!(windows) { "python.exe" } else { "python3" };
    if !dir.join("python").join(py_name).is_file() && !dir.join(py_name).is_file() {
        issues.push(format!("未找到嵌入式 {py_name}"));
    }
    if !dir.join("cookllm_convert.py").is_file() {
        issues.push("缺少 cookllm_convert.py".into());
    }
    if !dir.join("tools").join("convert").is_dir() {
        issues.push("缺少 tools/convert 目录".into());
    }
    NinferConverterStatus {
        installed: true,
        ready: false,
        install_dir: dir.to_string_lossy().to_string(),
        repo,
        local_version: None,
        upstream_commit: None,
        basalt_commit: None,
        python_path: None,
        supports_qwen4: false,
        supports_basalt: false,
        issues,
    }
}

#[tauri::command]
pub(crate) async fn get_ninfer_converter_status(app: AppHandle) -> Result<NinferConverterStatus, String> {
    let config = read_config(&app)?;
    let dir = effective_converter_dir(&app, &config)?;
    let repo = effective_converter_repo(&config);
    tauri::async_runtime::spawn_blocking(move || build_converter_status(&dir, repo))
        .await
        .map_err(|e| format!("读取转换整合包状态中断：{e}"))
}

fn fetch_sha256_text(client: &reqwest::blocking::Client, url: &str) -> Option<String> {
    let text = with_net_fallback(client, url, false, |c, u| {
        let resp = c
            .get(u)
            .header("user-agent", HF_UA)
            .timeout(std::time::Duration::from_secs(20))
            .send()
            .map_err(|e| e.to_string())?;
        if !resp.status().is_success() {
            return Err(format!("HTTP {}", resp.status().as_u16()));
        }
        resp.text().map_err(|e| e.to_string())
    })
    .ok()?;
    let token = text.split_whitespace().next()?.trim().to_ascii_lowercase();
    if token.len() == 64 && token.chars().all(|c| c.is_ascii_hexdigit()) {
        Some(token)
    } else {
        None
    }
}

fn parse_converter_asset(
    client: &reqwest::blocking::Client,
    release: &serde_json::Value,
) -> Option<(String, String, u64, Option<String>)> {
    let assets = release.get("assets")?.as_array()?;
    let picked = assets
        .iter()
        .filter_map(|item| {
            let name = item.get("name")?.as_str()?.to_string();
            let lower = name.to_lowercase();
            if !lower.ends_with(".zip") {
                return None;
            }
            let url = item.get("browser_download_url")?.as_str()?.to_string();
            if url.is_empty() {
                return None;
            }
            let size = item.get("size").and_then(|v| v.as_u64()).unwrap_or(0);
            let digest = item
                .get("digest")
                .and_then(|v| v.as_str())
                .and_then(|s| s.strip_prefix("sha256:"))
                .map(str::to_string);
            let rank = if (lower.contains("cookllm-converter") || lower.contains("cookllm-ninfer-converter"))
                && lower.contains("win")
            {
                0
            } else if lower.contains("converter") && lower.contains("win") {
                1
            } else if lower.contains("win") {
                2
            } else {
                3
            };
            Some((rank, (url, name, size, digest)))
        })
        .min_by_key(|(rank, _)| *rank)
        .map(|(_, v)| v)?;

    let (url, name, size, mut digest) = picked;
    if digest.is_none() {
        let sha_name = format!("{}.sha256", name.to_lowercase());
        if let Some(sha_url) = assets.iter().find_map(|item| {
            let n = item.get("name")?.as_str()?;
            if n.to_lowercase() == sha_name {
                item.get("browser_download_url")?.as_str().map(str::to_string)
            } else {
                None
            }
        }) {
            digest = fetch_sha256_text(client, &sha_url);
        }
    }
    Some((url, name, size, digest))
}

#[tauri::command]
pub(crate) async fn check_ninfer_converter_release(
    app: AppHandle,
    repo: Option<String>,
) -> Result<NinferConverterRelease, String> {
    let config = read_config(&app)?;
    let target_repo = match repo {
        Some(raw) if !raw.trim().is_empty() => normalize_github_repo(&raw)?,
        _ => effective_converter_repo(&config),
    };
    let dir = effective_converter_dir(&app, &config)?;
    let network = config.network.clone().unwrap_or_default();

    tauri::async_runtime::spawn_blocking(move || {
        let status = build_converter_status(&dir, target_repo.clone());
        let client = build_net_client(&network)?;
        let api_url = format!("https://api.github.com/repos/{target_repo}/releases/latest");
        let release = fetch_github_release_with_fallback(&client, &api_url)?;
        let tag = release
            .get("tag_name")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_string();
        if tag.is_empty() {
            return Err("GitHub Release 响应中未包含 tag_name".into());
        }
        let release_url = release
            .get("html_url")
            .and_then(|v| v.as_str())
            .map(str::to_string)
            .unwrap_or_else(|| format!("https://github.com/{target_repo}/releases"));
        let release_notes = release
            .get("body")
            .and_then(|v| v.as_str())
            .map(str::to_string)
            .filter(|s| !s.trim().is_empty());
        let asset = parse_converter_asset(&client, &release);
        let (asset_url, asset_name, asset_size, asset_sha256) = asset
            .map(|(u, n, s, d)| (Some(u), Some(n), Some(s), d))
            .unwrap_or((None, None, None, None));
        let up_to_date = status.ready
            && status
                .local_version
                .as_deref()
                .map(|local| is_converter_up_to_date(local, &tag))
                .unwrap_or(false);
        Ok(NinferConverterRelease {
            tag,
            repo: target_repo,
            release_url,
            release_notes,
            asset_name,
            asset_url,
            asset_size,
            asset_sha256,
            up_to_date,
        })
    })
    .await
    .map_err(|e| format!("检查转换整合包发布失败：{e}"))?
}

fn emit_conv_dl_progress(
    app: &AppHandle,
    phase: &str,
    percent: u32,
    downloaded: u64,
    total: u64,
    speed_bps: u64,
    message: impl Into<String>,
) {
    let _ = app.emit(
        "ninfer-converter-download-progress",
        NinferConverterDownloadProgress {
            phase: phase.into(),
            percent: percent.min(100),
            downloaded,
            total,
            speed_bps,
            message: message.into(),
        },
    );
}

fn stream_download_converter_once(
    cancel: CancelFlag,
    client: &reqwest::blocking::Client,
    url: &str,
    dest: &Path,
    app: &AppHandle,
) -> Result<u64, String> {
    if cancel.cancelled() {
        return Err("下载已取消".into());
    }
    emit_conv_dl_progress(app, "download", 0, 0, 0, 0, "正在连接下载转换整合包...");
    let mut response = client
        .get(url)
        .header("user-agent", HF_UA)
        .timeout(std::time::Duration::from_secs(3600))
        .send()
        .map_err(|e| format!("下载请求失败：{e}"))?;
    if !response.status().is_success() {
        return Err(format!("HTTP {}", response.status().as_u16()));
    }
    let total = response.content_length().unwrap_or(0);
    let mut file = fs::File::create(dest).map_err(|e| format!("创建临时文件失败：{e}"))?;
    let mut downloaded: u64 = 0;
    let mut buffer = [0u8; 128 * 1024];
    let start_ms = now_ms();
    let mut last_emit_ms = start_ms;
    let mut last_speed_ms = start_ms;
    let mut last_speed_bytes = 0u64;
    let mut speed_bps = 0u64;

    loop {
        if cancel.cancelled() {
            drop(file);
            let _ = fs::remove_file(dest);
            return Err("下载已取消".into());
        }
        let n = response
            .read(&mut buffer)
            .map_err(|e| format!("下载读取中断：{e}"))?;
        if n == 0 {
            break;
        }
        file.write_all(&buffer[..n])
            .map_err(|e| format!("写入临时文件失败：{e}"))?;
        downloaded += n as u64;
        let now = now_ms();
        let dt = now.saturating_sub(last_speed_ms);
        if dt >= 500 {
            let instant = downloaded.saturating_sub(last_speed_bytes) * 1000 / dt;
            speed_bps = if speed_bps == 0 {
                instant
            } else {
                (speed_bps * 3 + instant * 7) / 10
            };
            last_speed_ms = now;
            last_speed_bytes = downloaded;
        }
        if now.saturating_sub(last_emit_ms) >= 200 {
            let percent = if total > 0 {
                ((downloaded as f64 / total as f64) * 100.0) as u32
            } else {
                0
            };
            let msg = if total > 0 {
                format!(
                    "{:.1} MB / {:.1} MB",
                    downloaded as f64 / (1024.0 * 1024.0),
                    total as f64 / (1024.0 * 1024.0)
                )
            } else {
                format!("{:.1} MB", downloaded as f64 / (1024.0 * 1024.0))
            };
            emit_conv_dl_progress(app, "download", percent, downloaded, total, speed_bps, msg);
            last_emit_ms = now;
        }
    }
    file.flush().map_err(|e| e.to_string())?;
    emit_conv_dl_progress(app, "download", 100, downloaded, total, 0, "下载完成");
    Ok(downloaded)
}

fn verify_sha256(path: &Path, expected_sha256: Option<&str>) -> Result<(), String> {
    let Some(expected) = expected_sha256.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(());
    };
    let mut file = fs::File::open(path).map_err(|e| format!("校验读取失败：{e}"))?;
    let mut hasher = Sha256::new();
    std::io::copy(&mut file, &mut hasher).map_err(|e| format!("计算 SHA-256 失败：{e}"))?;
    let actual: String = hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    if !actual.eq_ignore_ascii_case(expected) {
        return Err(format!("整合包 SHA-256 校验失败（期望 {expected}，实际 {actual}）"));
    }
    Ok(())
}

fn safe_zip_path(base: &Path, name: &str) -> Result<PathBuf, String> {
    let mut out = base.to_path_buf();
    for component in Path::new(name).components() {
        match component {
            Component::Normal(seg) => out.push(seg),
            _ => return Err(format!("压缩包内含非法路径：{name}")),
        }
    }
    Ok(out)
}

fn extract_converter_zip(
    cancel: Option<CancelFlag>,
    zip_path: &Path,
    extract_dir: &Path,
    app: &AppHandle,
) -> Result<(), String> {
    emit_conv_dl_progress(app, "extract", 0, 0, 0, 0, "正在解压转换整合包...");
    let file = fs::File::open(zip_path).map_err(|e| format!("打开整合包失败：{e}"))?;
    let mut archive = zip::ZipArchive::new(file).map_err(|e| format!("读取压缩包失败：{e}"))?;
    let total = archive.len();
    for i in 0..total {
        if cancel.map(|c| c.cancelled()).unwrap_or(false) {
            return Err("安装已取消".into());
        }
        let mut entry = archive.by_index(i).map_err(|e| format!("读取压缩条目失败：{e}"))?;
        let name = entry.name().to_string();
        let out_path = safe_zip_path(extract_dir, &name)?;
        if entry.is_dir() {
            fs::create_dir_all(&out_path).map_err(|e| format!("创建目录失败：{e}"))?;
            continue;
        }
        if let Some(parent) = out_path.parent() {
            fs::create_dir_all(parent).map_err(|e| format!("创建目录失败：{e}"))?;
        }
        let mut out = fs::File::create(&out_path).map_err(|e| format!("写入文件失败：{e}"))?;
        std::io::copy(&mut entry, &mut out).map_err(|e| format!("解压写入失败：{e}"))?;
        if i % 64 == 0 || i + 1 == total {
            let pct = if total > 0 { ((i + 1) * 100 / total) as u32 } else { 100 };
            emit_conv_dl_progress(app, "extract", pct, (i + 1) as u64, total as u64, 0, &name);
        }
    }
    emit_conv_dl_progress(app, "extract", 100, total as u64, total as u64, 0, "解压完成");
    Ok(())
}

fn cleanup_temp_dir_best_effort(dir: &Path) {
    for attempt in 0..5 {
        if !dir.exists() || fs::remove_dir_all(dir).is_ok() {
            return;
        }
        if attempt < 4 {
            std::thread::sleep(std::time::Duration::from_millis(200));
        }
    }
}

pub(super) fn install_extracted_bundle(
    extracted_dir: &Path,
    target_dir: &Path,
    tag: Option<&str>,
) -> Result<(), String> {
    let layout = find_bundle_root_at(extracted_dir).ok_or_else(|| {
        "压缩包内缺少有效转换器结构（需包含 python/python.exe、tools/convert 与 cookllm_convert.py）"
            .to_string()
    })?;
    let source_root = layout.root;

    if let Some(parent) = target_dir.parent() {
        ensure_dir_writable(parent, "创建目标父目录")?;
    }
    let backup = target_dir.with_extension(format!("old-{}", now_ms()));
    if target_dir.exists() {
        rename_with_retry(target_dir, &backup).map_err(|e| format!("备份旧转换器目录失败：{e}"))?;
    }
    if let Err(err) = rename_with_retry(&source_root, target_dir) {
        if is_windows_lock_or_perm_err(&err) {
            if let Err(copy_err) = copy_dir_tree(&source_root, target_dir) {
                let _ = fs::remove_dir_all(target_dir);
                if backup.exists() {
                    let _ = rename_with_retry(&backup, target_dir);
                }
                return Err(format!("写入转换器目录失败：{copy_err}"));
            }
        } else {
            if backup.exists() {
                let _ = rename_with_retry(&backup, target_dir);
            }
            return Err(format!("写入转换器目录失败：{err}"));
        }
    }
    if backup.exists() {
        cleanup_temp_dir_best_effort(&backup);
    }
    if let Some(t) = tag.map(str::trim).filter(|s| !s.is_empty()) {
        let _ = fs::write(target_dir.join("version.txt"), format!("{t}\n"));
    }
    Ok(())
}

#[tauri::command]
pub(crate) async fn download_ninfer_converter(
    app: AppHandle,
    repo: Option<String>,
    asset_url: Option<String>,
    asset_name: Option<String>,
    tag: Option<String>,
    sha256: Option<String>,
) -> Result<NinferConverterStatus, String> {
    if CONVERT_RUNNING.load(Ordering::Relaxed) {
        return Err("正在执行模型转换，请先停止转换后再更新整合包".into());
    }
    let mut config = read_config(&app)?;
    let target_repo = match repo {
        Some(raw) if !raw.trim().is_empty() => normalize_github_repo(&raw)?,
        _ => effective_converter_repo(&config),
    };
    let target_dir = effective_converter_dir(&app, &config)?;
    let default_dir = default_converter_dir(&app)?;
    let network = config.network.clone().unwrap_or_default();

    tauri::async_runtime::spawn_blocking(move || {
        let cancel = CancelFlag(&CONVERTER_DL_CANCEL);
        let _guard = CancelGuard(cancel);
        let client = build_net_client(&network)?;

        let (dl_url, dl_name, dl_tag, dl_sha) = match (asset_url, asset_name) {
            (Some(u), Some(n)) => (u, n, tag.unwrap_or_default(), sha256),
            _ => {
                let api_url = format!("https://api.github.com/repos/{target_repo}/releases/latest");
                let release = fetch_github_release_with_fallback(&client, &api_url)?;
                let resolved_tag = release
                    .get("tag_name")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .trim()
                    .to_string();
                let (u, n, _s, d) = parse_converter_asset(&client, &release)
                    .ok_or_else(|| format!("仓库 {target_repo} 的最新 Release 中未找到 Windows 整合包（.zip）"))?;
                (u, n, resolved_tag, d)
            }
        };

        let parsed = reqwest::Url::parse(dl_url.trim())
            .map_err(|_| "转换整合包下载地址无效".to_string())?;
        if parsed.scheme() != "https" || parsed.host_str() != Some("github.com") {
            return Err("转换整合包下载地址必须是 github.com HTTPS 链接".into());
        }

        let parent = target_dir
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| target_dir.clone());
        let temp_root = parent.join(".ninfer_converter_tmp");
        if temp_root.exists() {
            let _ = fs::remove_dir_all(&temp_root);
        }
        ensure_dir_writable(&temp_root, "创建临时目录")?;

        let safe_name = Path::new(&dl_name)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("converter.zip");
        let zip_path = temp_root.join(safe_name);
        let extract_dir = temp_root.join("extract");
        ensure_dir_writable(&extract_dir, "创建解压目录")?;

        let dl_res = with_net_fallback(&client, dl_url.trim(), false, |c, u| {
            stream_download_converter_once(cancel, c, u, &zip_path, &app)
        });
        if let Err(errors) = dl_res {
            let _ = fs::remove_dir_all(&temp_root);
            return Err(format!("下载失败（{}）", errors.join("；")));
        }

        if let Err(err) = verify_sha256(&zip_path, dl_sha.as_deref()) {
            let _ = fs::remove_dir_all(&temp_root);
            return Err(err);
        }
        if let Err(err) = extract_converter_zip(Some(cancel), &zip_path, &extract_dir, &app) {
            let _ = fs::remove_dir_all(&temp_root);
            return Err(err);
        }
        emit_conv_dl_progress(&app, "install", 95, 0, 0, 0, "正在部署转换整合包...");
        if let Err(err) = install_extracted_bundle(&extract_dir, &target_dir, Some(&dl_tag)) {
            cleanup_temp_dir_best_effort(&temp_root);
            return Err(err);
        }
        cleanup_temp_dir_best_effort(&temp_root);

        config.ninfer_converter_repo = Some(target_repo.clone());
        if target_dir == default_dir {
            config.ninfer_converter_dir = None;
        } else {
            config.ninfer_converter_dir = Some(target_dir.to_string_lossy().to_string());
        }
        save_config(app.clone(), config)?;

        emit_conv_dl_progress(&app, "done", 100, 0, 0, 0, "模型转换整合包已就绪");
        Ok(build_converter_status(&target_dir, target_repo))
    })
    .await
    .map_err(|e| format!("下载任务中断：{e}"))?
}

#[tauri::command]
pub(crate) fn cancel_ninfer_converter_download() -> Result<(), String> {
    CancelFlag(&CONVERTER_DL_CANCEL).cancel();
    Ok(())
}

#[tauri::command]
pub(crate) async fn import_ninfer_converter_zip(app: AppHandle) -> Result<Option<NinferConverterStatus>, String> {
    if CONVERT_RUNNING.load(Ordering::Relaxed) {
        return Err("正在执行模型转换，请先停止转换后再导入整合包".into());
    }
    let app_for_pick = app.clone();
    let Some(zip_path) = tauri::async_runtime::spawn_blocking(move || {
        app_for_pick
            .dialog()
            .file()
            .add_filter("CookLLM 转换整合包 (*.zip)", &["zip"])
            .blocking_pick_file()
            .and_then(|picked| picked.as_path().map(Path::to_path_buf))
    })
    .await
    .map_err(|e| format!("选择压缩包失败：{e}"))?
    else {
        return Ok(None);
    };

    let mut config = read_config(&app)?;
    let target_dir = effective_converter_dir(&app, &config)?;
    let default_dir = default_converter_dir(&app)?;
    let repo = effective_converter_repo(&config);

    let status = tauri::async_runtime::spawn_blocking(move || {
        let parent = target_dir
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| target_dir.clone());
        let temp_root = parent.join(".ninfer_converter_import_tmp");
        if temp_root.exists() {
            let _ = fs::remove_dir_all(&temp_root);
        }
        let extract_dir = temp_root.join("extract");
        ensure_dir_writable(&extract_dir, "创建临时解压目录")?;
        if let Err(err) = extract_converter_zip(None, &zip_path, &extract_dir, &app) {
            let _ = fs::remove_dir_all(&temp_root);
            return Err(err);
        }
        if let Err(err) = install_extracted_bundle(&extract_dir, &target_dir, None) {
            cleanup_temp_dir_best_effort(&temp_root);
            return Err(err);
        }
        cleanup_temp_dir_best_effort(&temp_root);
        if target_dir == default_dir {
            config.ninfer_converter_dir = None;
        } else {
            config.ninfer_converter_dir = Some(target_dir.to_string_lossy().to_string());
        }
        save_config(app.clone(), config)?;
        emit_conv_dl_progress(&app, "done", 100, 0, 0, 0, "本地转换整合包已导入");
        Ok::<NinferConverterStatus, String>(build_converter_status(&target_dir, repo))
    })
    .await
    .map_err(|e| format!("导入任务中断：{e}"))??;

    Ok(Some(status))
}

pub(super) fn resolve_custom_install_dir(picked: &Path) -> PathBuf {
    let is_ninfer_named = picked
        .file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n.eq_ignore_ascii_case("ninfer_converter"));
    let is_empty = fs::read_dir(picked)
        .map(|mut it| it.next().is_none())
        .unwrap_or(false);
    if is_ninfer_named || is_empty {
        picked.to_path_buf()
    } else {
        picked.join("ninfer_converter")
    }
}

#[tauri::command]
pub(crate) async fn pick_ninfer_converter_dir(app: AppHandle) -> Result<Option<NinferConverterStatus>, String> {
    if CONVERT_RUNNING.load(Ordering::Relaxed) {
        return Err("正在执行模型转换，请先停止转换后再更改目录".into());
    }
    let app_for_task = app.clone();
    tauri::async_runtime::spawn_blocking(move || {
        let Some(picked) = app_for_task.dialog().file().blocking_pick_folder() else {
            return Ok(None);
        };
        let Some(folder) = picked.as_path() else {
            return Ok(None);
        };
        let target = if let Some(layout) = find_bundle_root_at(folder) {
            layout.root
        } else {
            let candidate = resolve_custom_install_dir(folder);
            let check_dir = candidate.parent().unwrap_or(&candidate);
            ensure_dir_writable(check_dir, "检查所选安装目录写入权限")?;
            candidate
        };
        let mut config = read_config(&app_for_task)?;
        let default_dir = default_converter_dir(&app_for_task)?;
        if target == default_dir {
            config.ninfer_converter_dir = None;
        } else {
            config.ninfer_converter_dir = Some(target.to_string_lossy().to_string());
        }
        let repo = effective_converter_repo(&config);
        save_config(app_for_task, config)?;
        Ok(Some(build_converter_status(&target, repo)))
    })
    .await
    .map_err(|e| format!("更改转换器目录任务中断：{e}"))?
}

#[tauri::command]
pub(crate) async fn remove_ninfer_converter(app: AppHandle) -> Result<NinferConverterStatus, String> {
    if CONVERT_RUNNING.load(Ordering::Relaxed) {
        return Err("正在执行模型转换，请先停止转换后再卸载".into());
    }
    let app_for_task = app.clone();
    tauri::async_runtime::spawn_blocking(move || {
        let mut config = read_config(&app_for_task)?;
        let active_dir = effective_converter_dir(&app_for_task, &config)?;
        let default_dir = default_converter_dir(&app_for_task)?;
        let remove_safe = active_dir == default_dir
            || active_dir
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.eq_ignore_ascii_case("ninfer_converter"));
        if remove_safe && active_dir.exists() {
            fs::remove_dir_all(&active_dir).map_err(|e| format!("删除转换器目录失败：{e}"))?;
        } else if default_dir.exists() {
            fs::remove_dir_all(&default_dir).map_err(|e| format!("删除转换器目录失败：{e}"))?;
        }
        config.ninfer_converter_dir = None;
        let repo = effective_converter_repo(&config);
        save_config(app_for_task, config)?;
        Ok(build_converter_status(&default_dir, repo))
    })
    .await
    .map_err(|e| format!("卸载转换整合包任务中断：{e}"))?
}
