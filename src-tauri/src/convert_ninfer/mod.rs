//! GGUF → NInfer v3 转换后端：
//! - `bundle`: 可选转换器整合包的探测、GitHub 按需下载/校验/解压、本地导入与卸载；
//! - `inspect`: GGUF 文件头与分卷预检及 HF/ModelScope 轻量辅助配置拉取；
//! - `convert`: 受管子进程调度转换、实时进度解析与任务取消清理。

use serde::{Deserialize, Serialize};
use std::{
    fs,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering},
        Mutex,
    },
};
use tauri::{AppHandle, Manager};

use crate::config::AppConfig;
use crate::{now_ms, DetectedSplitGroup};

mod bundle;
mod convert;
mod inspect;
#[cfg(test)]
mod tests;

pub(crate) use bundle::*;
pub(crate) use convert::*;
pub(crate) use inspect::*;

pub(crate) const DEFAULT_CONVERTER_REPO: &str = "Crvesoft/cookllm-converter";
pub(super) const LEGACY_CONVERTER_REPO: &str = "Crvesoft/cookllm-ninfer-converter";

pub(super) static CONVERTER_DL_CANCEL: AtomicBool = AtomicBool::new(false);
pub(super) static DFLASH2_ACTIVE_CANCEL: Mutex<Option<std::sync::Arc<AtomicBool>>> = Mutex::new(None);
pub(super) static CONVERT_CANCEL: AtomicBool = AtomicBool::new(false);
pub(super) static ACTIVE_CONVERT_PID: Mutex<Option<u32>> = Mutex::new(None);
pub(super) static CONVERT_RUNNING: AtomicBool = AtomicBool::new(false);

pub(super) const AUX_REQUIRED_FILES: &[&str] = &[
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "generation_config.json",
];
pub(super) const AUX_OPTIONAL_FILES: &[&str] = &[
    "chat_template.jinja",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
    "LICENSE",
];

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct NinferConverterStatus {
    pub(super) installed: bool,
    pub(super) ready: bool,
    pub(super) install_dir: String,
    pub(super) repo: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) local_version: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) upstream_commit: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) basalt_commit: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) python_path: Option<String>,
    pub(super) supports_qwen4: bool,
    pub(super) supports_basalt: bool,
    pub(super) issues: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct NinferConverterRelease {
    pub(super) tag: String,
    pub(super) repo: String,
    pub(super) release_url: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) release_notes: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) asset_name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) asset_url: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) asset_size: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) asset_sha256: Option<String>,
    pub(super) up_to_date: bool,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct NinferConverterDownloadProgress {
    pub(super) phase: String,
    pub(super) percent: u32,
    pub(super) downloaded: u64,
    pub(super) total: u64,
    pub(super) speed_bps: u64,
    pub(super) message: String,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct NinferConvertInspection {
    pub(super) compatible: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) block_reason: Option<String>,
    pub(super) warnings: Vec<String>,
    pub(super) basalt_compatible: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) basalt_block_reason: Option<String>,
    pub(super) basalt_warnings: Vec<String>,
    pub(super) basalt_needs_hf_dir: bool,
    pub(super) basalt_bf16_proj_tensors: Vec<String>,
    pub(super) architecture: String,
    pub(super) parameters: String,
    pub(super) hidden_size: u32,
    pub(super) intermediate_size: u32,
    pub(super) block_count: u32,
    pub(super) attention_heads: u32,
    pub(super) kv_heads: u32,
    pub(super) head_dim: u32,
    pub(super) key_heads: u32,
    pub(super) value_heads: u32,
    pub(super) vocab_size: u32,
    pub(super) has_mtp: bool,
    pub(super) has_chat_template: bool,
    pub(super) has_tokenizer_kv: bool,
    pub(super) is_moe: bool,
    pub(super) expert_count: u32,
    pub(super) requires_ngram: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) detected_ngram_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) recommended_recipe: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) recommended_hf_repo: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) recommended_dflash2_repo: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) detected_dflash2_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) split_info: Option<DetectedSplitGroup>,
    pub(super) unsupported_tensors: Vec<String>,
    pub(super) tensor_count: usize,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct NinferAuxConfigFetchResult {
    pub(super) dir: String,
    pub(super) repo: String,
    pub(super) source: String,
    pub(super) files: Vec<String>,
    pub(super) missing_required: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct NinferConvertOptions {
    pub(super) gguf_path: String,
    pub(super) output_path: String,
    #[serde(default)]
    pub(super) instance_name: Option<String>,
    #[serde(default)]
    pub(super) aux_dir: Option<String>,
    #[serde(default)]
    pub(super) auto_reconstruct: bool,
    #[serde(default)]
    pub(super) include_mtp: bool,
    #[serde(default)]
    pub(super) ngram_path: Option<String>,
    #[serde(default)]
    pub(super) mtp_path: Option<String>,
    #[serde(default)]
    pub(super) vision_path: Option<String>,
    #[serde(default)]
    pub(super) dflash2_path: Option<String>,
    #[serde(default)]
    pub(super) chat_template_path: Option<String>,
    #[serde(default)]
    pub(super) proposal: bool,
    #[serde(default)]
    pub(super) recipe: Option<String>,
    #[serde(default)]
    pub(super) target_format: Option<String>,
    #[serde(default)]
    pub(super) sections_from_path: Option<String>,
    #[serde(default)]
    pub(super) compat_bf16: bool,
    #[serde(default)]
    pub(super) quantize_bf16_proj_q8: bool,
    #[serde(default)]
    pub(super) dspark_path: Option<String>,
    #[serde(default)]
    pub(super) dfly_path: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct NinferConvertProgress {
    pub(super) phase: String,
    pub(super) percent: u32,
    pub(super) current: u32,
    pub(super) total: u32,
    pub(super) message: String,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct NinferConvertLogEvent {
    pub(super) stream: String,
    pub(super) line: String,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct NinferConvertResult {
    pub(super) output_path: String,
    pub(super) size_bytes: u64,
    pub(super) parts: Vec<String>,
}

pub(super) struct ConvertGuard;
impl Drop for ConvertGuard {
    fn drop(&mut self) {
        if let Ok(mut guard) = ACTIVE_CONVERT_PID.lock() {
            *guard = None;
        }
        CONVERT_CANCEL.store(false, Ordering::Relaxed);
        CONVERT_RUNNING.store(false, Ordering::Relaxed);
    }
}

/// 规范化并校验 GitHub 仓库标识（支持 `owner/repo` 或 `https://github.com/owner/repo`）。
pub(crate) fn normalize_github_repo(raw: &str) -> Result<String, String> {
    let mut text = raw.trim().trim_end_matches('/');
    if text.is_empty() {
        return Ok(DEFAULT_CONVERTER_REPO.to_string());
    }
    if let Some(rest) = text
        .strip_prefix("https://github.com/")
        .or_else(|| text.strip_prefix("http://github.com/"))
    {
        text = rest.trim_end_matches(".git");
    }
    let parts: Vec<&str> = text.split('/').filter(|s| !s.is_empty()).collect();
    if parts.len() != 2 {
        return Err("GitHub 仓库格式无效，请填写 owner/repo（如 Crvesoft/cookllm-converter）".into());
    }
    let valid_seg = |seg: &str| {
        !seg.is_empty()
            && seg != "."
            && seg != ".."
            && seg
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.')
    };
    if !valid_seg(parts[0]) || !valid_seg(parts[1]) {
        return Err("GitHub 仓库名称包含非法字符".into());
    }
    Ok(format!("{}/{}", parts[0], parts[1]))
}

pub(super) fn exe_install_dir() -> Option<PathBuf> {
    let exe_path = std::env::current_exe().ok()?;
    let parent = exe_path.parent()?;
    (!parent.as_os_str().is_empty()).then(|| parent.to_path_buf())
}

/// 返回 CookLLM 当前可执行文件所在安装目录，确保转换整合包与缓存默认随程序安放（避免写入 C 盘 AppData）。
pub(super) fn cookllm_install_dir(app: &AppHandle) -> Result<PathBuf, String> {
    if let Some(dir) = exe_install_dir() {
        return Ok(dir);
    }
    app.path().app_data_dir().map_err(|e| e.to_string())
}

pub(super) fn default_converter_dir(app: &AppHandle) -> Result<PathBuf, String> {
    Ok(cookllm_install_dir(app)?.join("ninfer_converter"))
}

pub(super) fn ensure_dir_writable(dir: &Path, label: &str) -> Result<(), String> {
    let map_perm = |err: std::io::Error| {
        if err.kind() == std::io::ErrorKind::PermissionDenied {
            format!(
                "{label}失败：目标目录无写入权限（{}）。可点击「选择 / 更改目录」改选其他磁盘可写目录，或以管理员身份运行。",
                dir.display()
            )
        } else {
            format!("{label}失败：{err}")
        }
    };
    fs::create_dir_all(dir).map_err(map_perm)?;
    let probe = dir.join(format!(".cookllm_probe_{}_{}", std::process::id(), now_ms()));
    fs::write(&probe, b"ok").map_err(map_perm)?;
    let _ = fs::remove_file(&probe);
    Ok(())
}

pub(super) fn effective_converter_dir(app: &AppHandle, config: &AppConfig) -> Result<PathBuf, String> {
    if let Some(custom) = config
        .ninfer_converter_dir
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return Ok(PathBuf::from(custom));
    }
    default_converter_dir(app)
}

pub(super) fn effective_converter_repo(config: &AppConfig) -> String {
    match config
        .ninfer_converter_repo
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .and_then(|raw| normalize_github_repo(raw).ok())
    {
        Some(repo) if repo.eq_ignore_ascii_case(LEGACY_CONVERTER_REPO) => {
            DEFAULT_CONVERTER_REPO.to_string()
        }
        Some(repo) => repo,
        None => DEFAULT_CONVERTER_REPO.to_string(),
    }
}
