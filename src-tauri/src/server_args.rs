use std::path::PathBuf;
use std::process::Command;

use tauri::{AppHandle, Manager};

use crate::config::read_config;
use crate::engines::{
    detect_engine_type, find_basalt_python, find_basalt_root, find_polystrata_kvmem_root,
    find_polystrata_terminal_dir, resolve_venv_base_python, VENV_SITECUSTOMIZE_SRC,
};

/// NInfer 结构化请求日志的增量读取游标：offset 指向下一次读取起点
pub(crate) struct RequestLogTail {
    pub(crate) path: PathBuf,
    pub(crate) offset: u64,
}

/// 一次服务启动所需的完整命令行计划：参数构建与进程生命周期解耦。
pub(crate) struct ServerLaunchPlan {
    pub(crate) command: Command,
    pub(crate) engine_type: String,
    pub(crate) engine_name: String,
    pub(crate) engine_backend: Option<String>,
    pub(crate) model_id: String,
    pub(crate) model_name: String,
    pub(crate) profile_id: String,
    pub(crate) profile_name: String,
    pub(crate) port: u16,
    /// 引擎实际监听的地址与生效的 API Key（extra_args 中显式 --api-key 优先）
    pub(crate) host: String,
    pub(crate) api_key: Option<String>,
    pub(crate) request_log: Option<RequestLogTail>,
}

/// 解析引擎实际生效的 API Key：extra_args 中的 --api-key 优先，其次取预设密钥。
/// 代理需要与命令行完全一致的密钥，否则补上的鉴权头会被引擎拒绝。
pub(crate) fn resolve_api_key(extra_args: &str, profile_key: Option<&str>) -> Option<String> {
    let tokens = shlex::split(extra_args).unwrap_or_default();
    let mut iter = tokens.iter();
    while let Some(token) = iter.next() {
        let value: Option<&str> = if token == "--api-key" {
            iter.next().map(String::as_str)
        } else {
            token.strip_prefix("--api-key=")
        };
        if let Some(value) = value {
            let value = value.trim();
            // 显式 --api-key 但值为空：命令行不会再注入预设密钥，代理也必须按“无密钥”处理
            return if value.is_empty() { None } else { Some(value.to_string()) };
        }
    }
    profile_key.map(str::trim).filter(|key| !key.is_empty()).map(str::to_string)
}

/// 把历史预设里的加载模式收敛到当前 llama.cpp 仅接受的枚举值：
/// direct 是旧版 UI 对 dio 的叫法，ragged/row 从未被支持，统一退回 auto。
fn normalized_load_mode(mode: &str) -> &'static str {
    match mode.trim().to_lowercase().as_str() {
        "none" => "none",
        "mmap" => "mmap",
        "mlock" => "mlock",
        "mmap+mlock" => "mmap+mlock",
        "dio" | "direct" => "dio",
        _ => "auto",
    }
}

/// 自动发现官方 device-profiles.json 并智能同步/补全硬件优化路由到隔离缓存中。
/// 既保持了不同引擎路径之间的隔离防踩踏，又确保官方精心校准的 67 条 SM120/CUDA 优化内核路线（如 GDN 与 Attention 路由）100% 生效。
fn sync_official_device_profile_routes(engine_path: &str, isolated_path: &std::path::Path, target_schema: i64) {
    use std::path::{Path, PathBuf};
    let engine_file = Path::new(engine_path);
    let engine_dir = match engine_file.parent() {
        Some(d) => d,
        None => return,
    };

    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Some(parent) = engine_dir.parent() {
        candidates.push(parent.join("config").join("device-profiles.json"));
        candidates.push(parent.join("device-profiles.json"));
    }
    candidates.push(engine_dir.join("config").join("device-profiles.json"));
    candidates.push(engine_dir.join("device-profiles.json"));

    if let Ok(local_app_data) = std::env::var("LOCALAPPDATA") {
        let base = Path::new(&local_app_data).join("NInferManager");
        if let Ok(entries) = std::fs::read_dir(&base) {
            for entry in entries.flatten() {
                let sub = entry.path().join("config").join("device-profiles.json");
                if sub.is_file() {
                    candidates.push(sub);
                }
            }
        }
    }

    let official_path = match candidates.into_iter().find(|p| p.is_file()) {
        Some(p) => p,
        None => {
            if isolated_path.is_file() {
                ensure_device_profile_schema(isolated_path, target_schema);
            }
            return;
        }
    };

    if !isolated_path.is_file() {
        let _ = std::fs::copy(&official_path, isolated_path);
        ensure_device_profile_schema(isolated_path, target_schema);
        return;
    }

    let official_content = match std::fs::read_to_string(&official_path) {
        Ok(c) => c,
        Err(_) => {
            ensure_device_profile_schema(isolated_path, target_schema);
            return;
        }
    };
    let official_json: serde_json::Value = match serde_json::from_str(&official_content) {
        Ok(j) => j,
        Err(_) => {
            ensure_device_profile_schema(isolated_path, target_schema);
            return;
        }
    };

    let isolated_content = match std::fs::read_to_string(isolated_path) {
        Ok(c) => c,
        Err(_) => {
            ensure_device_profile_schema(isolated_path, target_schema);
            return;
        }
    };
    let mut isolated_json: serde_json::Value = match serde_json::from_str(&isolated_content) {
        Ok(j) => j,
        Err(_) => {
            ensure_device_profile_schema(isolated_path, target_schema);
            return;
        }
    };

    let mut changed = false;
    if let (Some(off_devices), Some(iso_devices)) = (
        official_json.get("devices").and_then(|v| v.as_array()),
        isolated_json.get_mut("devices").and_then(|v| v.as_array_mut()),
    ) {
        for off_dev in off_devices {
            let hw_class = off_dev.get("hardware_class").and_then(|v| v.as_str()).unwrap_or("");
            if hw_class.is_empty() {
                continue;
            }
            let off_routes = match off_dev.get("routes").and_then(|v| v.as_object()) {
                Some(r) => r,
                None => continue,
            };

            let iso_dev = iso_devices.iter_mut().find(|d| {
                d.get("hardware_class").and_then(|v| v.as_str()) == Some(hw_class)
            });

            if let Some(target_dev) = iso_dev {
                if let Some(iso_routes) = target_dev.get_mut("routes").and_then(|v| v.as_object_mut()) {
                    for (route_key, route_val) in off_routes {
                        let need_update = match iso_routes.get(route_key) {
                            None => true,
                            Some(val) => val != route_val,
                        };
                        if need_update {
                            iso_routes.insert(route_key.clone(), route_val.clone());
                            changed = true;
                        }
                    }
                }
            } else {
                iso_devices.push(off_dev.clone());
                changed = true;
            }
        }
    }

    if changed {
        if let Ok(serialized) = serde_json::to_string_pretty(&isolated_json) {
            let _ = std::fs::write(isolated_path, serialized);
        }
    }
    ensure_device_profile_schema(isolated_path, target_schema);
}

/// 自动发现引擎目录自带或 NInferManager 配置的官方 chat_template.jinja 对话模板绝对路径。
fn find_official_chat_template(engine_path: &str) -> Option<std::path::PathBuf> {
    use std::path::{Path, PathBuf};
    let engine_file = Path::new(engine_path);
    let engine_dir = engine_file.parent()?;

    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Some(parent) = engine_dir.parent() {
        candidates.push(parent.join("config").join("chat_template.jinja"));
        candidates.push(parent.join("chat_template.jinja"));
    }
    candidates.push(engine_dir.join("config").join("chat_template.jinja"));
    candidates.push(engine_dir.join("chat_template.jinja"));

    if let Ok(local_app_data) = std::env::var("LOCALAPPDATA") {
        let base = Path::new(&local_app_data).join("NInferManager");
        if let Ok(entries) = std::fs::read_dir(&base) {
            for entry in entries.flatten() {
                let sub = entry.path().join("config").join("chat_template.jinja");
                if sub.is_file() {
                    candidates.push(sub);
                }
            }
        }
    }

    candidates.into_iter().find(|p| p.is_file())
}

/// 确保 device-profiles.json 符合引擎所需的 schema_version 规范（标准 ninfer 为 1，ninfer_kvmem 为 2）。
/// 彻底修复不同引擎版本间 schema 不兼容导致引擎报
/// "not a ninfer.device-route-profiles v1 document" 或 "this build reads only version 2; recalibrate"
/// 并触发持续数十秒满载重复标定的严重缺陷。
pub(crate) fn ensure_device_profile_schema(path: &std::path::Path, expected_version: i64) {
    if let Ok(content) = std::fs::read_to_string(path) {
        if let Ok(mut json) = serde_json::from_str::<serde_json::Value>(&content) {
            let is_device_route = json.get("schema")
                .and_then(|v| v.as_str())
                .map(|s| s == "ninfer.device-route-profiles")
                .unwrap_or(false);
            let version = json.get("schema_version").and_then(|v| v.as_i64()).unwrap_or(0);
            if is_device_route && version != expected_version {
                json["schema_version"] = serde_json::json!(expected_version);
                if let Ok(serialized) = serde_json::to_string_pretty(&json) {
                    let _ = std::fs::write(path, serialized);
                }
            }
        }
    }
}

/// 自动发现引擎目录自带或 NInferManager 配置的官方 device-profiles.json 硬件标定文件绝对路径。
fn find_official_device_profile(engine_path: &str, is_kvmem: bool) -> Option<std::path::PathBuf> {
    use std::path::{Path, PathBuf};
    let engine_file = Path::new(engine_path);
    let engine_dir = engine_file.parent()?;

    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Some(parent) = engine_dir.parent() {
        candidates.push(parent.join("config").join("device-profiles.json"));
        candidates.push(parent.join("device-profiles.json"));
    }
    candidates.push(engine_dir.join("config").join("device-profiles.json"));
    candidates.push(engine_dir.join("device-profiles.json"));

    // 注意：LOCALAPPDATA/NInferManager 属于标准 Ninfer 官方管理器的配置目录（schema_version: 1），
    // 仅在标准 ninfer 引擎下作为候选；对于 ninfer_kvmem 绝不直接返回此路径，避免互相踩踏与 schema 冲突。
    if !is_kvmem {
        if let Ok(local_app_data) = std::env::var("LOCALAPPDATA") {
            let base = Path::new(&local_app_data).join("NInferManager");
            if let Ok(entries) = std::fs::read_dir(&base) {
                for entry in entries.flatten() {
                    let sub = entry.path().join("config").join("device-profiles.json");
                    if sub.is_file() {
                        candidates.push(sub);
                    }
                }
            }
        }
    }

    let found = candidates.into_iter().find(|p| p.is_file());
    if let Some(ref p) = found {
        let expected_schema = if is_kvmem { 2 } else { 1 };
        ensure_device_profile_schema(p, expected_schema);
    }
    found
}

/// 在原版 PolyStrata 的 terminal/strata-*.json 中查找同模型已有的 expert-profile.txt
fn find_existing_polystrata_expert_profile(terminal_dir: &std::path::Path, model_path: &str) -> Option<String> {
    let target_norm = model_path.replace('\\', "/").to_ascii_lowercase();
    let entries = std::fs::read_dir(terminal_dir).ok()?;
    for entry in entries.flatten() {
        let p = entry.path();
        if !p.is_file() {
            continue;
        }
        let name = p.file_name()?.to_string_lossy().to_ascii_lowercase();
        if !name.starts_with("strata-") || !name.ends_with(".json") {
            continue;
        }
        let Ok(content) = std::fs::read_to_string(&p) else { continue };
        let Ok(json) = serde_json::from_str::<serde_json::Value>(&content) else { continue };
        let Some(args) = json.get("args").and_then(|v| v.as_array()) else { continue };
        let mut matched_model = false;
        let mut found_profile: Option<String> = None;
        let mut i = 0;
        while i + 1 < args.len() {
            let flag = args[i].as_str().unwrap_or("");
            let val = args[i + 1].as_str().unwrap_or("");
            if flag == "--model" && val.replace('\\', "/").to_ascii_lowercase() == target_norm {
                matched_model = true;
            } else if flag == "--expert-profile" && !val.trim().is_empty() {
                found_profile = Some(val.trim().to_string());
            }
            i += 1;
        }
        if matched_model {
            if let Some(ep) = found_profile {
                if std::path::Path::new(&ep).is_file() {
                    return Some(ep);
                }
            }
        }
    }
    None
}

/// 收集原版 PolyStrata 所需的 CUDA / ROCm 动态库目录（供 config.json 的 lib_dirs 与 CLI 探测使用）。
/// 与 PolyStrata 官方 `engine_lib_dirs()` 保持一致：优先读取同级 `BUILD.json` 的 `lib_dirs` / `cuda_dirs`
/// （确保本地编译版优先加载编译时对应版本的 CUDA DLL，而非 `.venv` 内旧版 wheel），再补充 `rocm/bin` 与 `.venv` 目录。
fn collect_polystrata_lib_dirs(terminal_dir: &std::path::Path, worker_dir: &std::path::Path) -> Vec<String> {
    let mut dirs: Vec<String> = Vec::new();
    let push_unique = |dirs: &mut Vec<String>, candidate: std::path::PathBuf| {
        if !candidate.is_dir() {
            return;
        }
        let s = candidate.to_string_lossy().to_string();
        let already = dirs.iter().any(|existing| {
            if cfg!(windows) {
                existing.eq_ignore_ascii_case(&s)
            } else {
                existing == &s
            }
        });
        if !already {
            dirs.push(s);
        }
    };

    let build_json = worker_dir.join("BUILD.json");
    if build_json.is_file() {
        if let Ok(content) = std::fs::read_to_string(&build_json) {
            if let Ok(info) = serde_json::from_str::<serde_json::Value>(&content) {
                if let Some(arr) = info.get("lib_dirs").and_then(|v| v.as_array()) {
                    let root_canon = std::fs::canonicalize(worker_dir).ok();
                    for item in arr {
                        let Some(raw) = item.as_str().map(str::trim).filter(|s| !s.is_empty()) else {
                            continue;
                        };
                        let p = std::path::Path::new(raw);
                        if p.is_absolute() {
                            push_unique(&mut dirs, p.to_path_buf());
                        } else {
                            let mut cand = worker_dir.to_path_buf();
                            for comp in p.components() {
                                cand.push(comp);
                            }
                            if let (Some(root), Ok(cand_canon)) = (&root_canon, std::fs::canonicalize(&cand)) {
                                if cand_canon.starts_with(root) {
                                    push_unique(&mut dirs, cand);
                                }
                            }
                        }
                    }
                }
                if let Some(arr) = info.get("cuda_dirs").and_then(|v| v.as_array()) {
                    for item in arr {
                        if let Some(raw) = item.as_str().map(str::trim).filter(|s| !s.is_empty()) {
                            push_unique(&mut dirs, std::path::PathBuf::from(raw));
                        }
                    }
                }
            }
        }
    }

    push_unique(&mut dirs, worker_dir.join("rocm").join("bin"));

    let nvidia_pkg = if cfg!(windows) {
        terminal_dir.join(".venv").join("Lib").join("site-packages").join("nvidia")
    } else {
        terminal_dir.join(".venv").join("lib")
    };
    if nvidia_pkg.is_dir() {
        if let Ok(entries) = std::fs::read_dir(&nvidia_pkg) {
            for entry in entries.flatten() {
                let p = entry.path();
                if !p.is_dir() {
                    continue;
                }
                let bin_x64 = p.join("bin").join("x86_64");
                let bin_plain = p.join("bin");
                if bin_x64.is_dir() {
                    push_unique(&mut dirs, bin_x64);
                } else if bin_plain.is_dir() {
                    push_unique(&mut dirs, bin_plain);
                }
            }
        }
    }
    dirs
}

/// 运行引擎 `--help` 并返回原始输出（仅当输出含 `--model` 或 `usage` 时视为有效帮助文本，避免缺 DLL 等环境异常误判）
fn read_binary_help_output(
    exe_path: &std::path::Path,
    work_dir: Option<&std::path::Path>,
    extra_lib_dirs: &[String],
) -> Option<String> {
    let mut probe = Command::new(exe_path);
    probe.arg("--help");
    if let Some(dir) = work_dir {
        probe.current_dir(dir);
    }

    // 注入运行时 DLL 搜索目录，避免探测 strata-poly.exe 等依赖外置 CUDA/ROCm DLL 的二进制时缺库失败或弹窗
    let mut search_dirs: Vec<std::path::PathBuf> = extra_lib_dirs
        .iter()
        .map(std::path::PathBuf::from)
        .filter(|p| p.is_dir())
        .collect();
    if let Some(dir) = work_dir {
        if dir.is_dir() && !search_dirs.iter().any(|p| p == dir) {
            search_dirs.push(dir.to_path_buf());
        }
    }
    if !search_dirs.is_empty() {
        let mut path_entries = search_dirs.clone();
        if let Some(existing) = std::env::var_os("PATH") {
            path_entries.extend(std::env::split_paths(&existing));
        }
        if let Ok(joined) = std::env::join_paths(&path_entries) {
            probe.env("PATH", joined);
        }
        #[cfg(not(windows))]
        {
            let mut ld_entries = search_dirs;
            if let Some(existing) = std::env::var_os("LD_LIBRARY_PATH") {
                ld_entries.extend(std::env::split_paths(&existing));
            }
            if let Ok(joined) = std::env::join_paths(&ld_entries) {
                probe.env("LD_LIBRARY_PATH", joined);
            }
        }
    }

    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        probe.creation_flags(0x08000000);
    }

    // Windows 兜底：探测期间临时屏蔽系统级缺 DLL 模态弹窗（SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX），
    // 防止在环境缺库时阻塞后台线程等待用户点击确定。
    #[cfg(windows)]
    struct ThreadErrorModeGuard {
        prev: u32,
        active: bool,
    }
    #[cfg(windows)]
    impl ThreadErrorModeGuard {
        fn suppress_dialogs() -> Self {
            #[link(name = "kernel32")]
            extern "system" {
                fn SetThreadErrorMode(new_mode: u32, old_mode: *mut u32) -> i32;
            }
            const SEM_FAILCRITICALERRORS: u32 = 0x0001;
            const SEM_NOGPFAULTERRORBOX: u32 = 0x0002;
            let mut prev: u32 = 0;
            let ok = unsafe { SetThreadErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX, &mut prev) != 0 };
            Self { prev, active: ok }
        }
    }
    #[cfg(windows)]
    impl Drop for ThreadErrorModeGuard {
        fn drop(&mut self) {
            if self.active {
                #[link(name = "kernel32")]
                extern "system" {
                    fn SetThreadErrorMode(new_mode: u32, old_mode: *mut u32) -> i32;
                }
                let mut ignored: u32 = 0;
                unsafe {
                    SetThreadErrorMode(self.prev, &mut ignored);
                }
            }
        }
    }

    #[cfg(windows)]
    let _error_mode_guard = ThreadErrorModeGuard::suppress_dialogs();

    let out = probe.output().ok()?;
    let mut text = String::from_utf8_lossy(&out.stdout).into_owned();
    if !out.stderr.is_empty() {
        text.push('\n');
        text.push_str(&String::from_utf8_lossy(&out.stderr));
    }
    let lower = text.to_ascii_lowercase();
    if !lower.contains("--model") && !lower.contains("usage") {
        return None;
    }
    Some(text)
}

/// 探测引擎可执行文件是否支持指定 CLI 参数（避免旧版引擎因不识别参数崩溃报错）
fn binary_supports_cli_flag(
    exe_path: &std::path::Path,
    work_dir: Option<&std::path::Path>,
    extra_lib_dirs: &[String],
    flag: &str,
) -> bool {
    match read_binary_help_output(exe_path, work_dir, extra_lib_dirs) {
        Some(text) => text.contains(flag),
        None => true,
    }
}

/// 解析原版 PolyStrata 精选草稿词表（`--draft-vocab-file`）：支持内置语种预设（cjk/en/latin/fr/cyrillic/arabic）或自定义文件路径。
fn resolve_polystrata_draft_vocab_file(
    terminal_dir: &std::path::Path,
    spec: Option<&str>,
) -> Result<Option<String>, String> {
    let Some(raw) = spec.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(None);
    };
    let lower = raw.to_ascii_lowercase();
    if matches!(lower.as_str(), "auto" | "off" | "none") {
        return Ok(None);
    }
    let preset_file = match lower.as_str() {
        "cjk" => Some("draft_vocab.bin"),
        "en" => Some("draft_vocab_en.bin"),
        "latin" => Some("draft_vocab_latin.bin"),
        "fr" => Some("draft_vocab_fr.bin"),
        "cyrillic" => Some("draft_vocab_cyrillic.bin"),
        "arabic" => Some("draft_vocab_arabic.bin"),
        _ => None,
    };
    if let Some(fname) = preset_file {
        let candidate = terminal_dir.join("data").join(fname);
        if candidate.is_file() {
            return Ok(Some(candidate.to_string_lossy().to_string()));
        }
        return Ok(None);
    }
    let custom_path = std::path::Path::new(raw);
    if !custom_path.is_file() {
        return Err(format!("草稿词表文件（--draft-vocab-file）不存在：{raw}"));
    }
    Ok(Some(raw.to_string()))
}

/// 检查目录是否为有效的 DMTP 权重目录（包含 config.json 且含至少一个 .safetensors 文件）
fn is_valid_dmtp_dir(dir: &std::path::Path) -> bool {
    if !dir.is_dir() || !dir.join("config.json").is_file() {
        return false;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return false;
    };
    entries.flatten().any(|e| {
        e.path()
            .extension()
            .and_then(|s| s.to_str())
            .map(|ext| ext.eq_ignore_ascii_case("safetensors"))
            .unwrap_or(false)
    })
}

/// 在模型同级/上级目录及 PolyStrata `terminal/models` 目录中自动发现 DMTP 权重目录（用于 `dmtpDir` 为空或 `auto` 时）
fn find_polystrata_dmtp_dir(model_path: &str, terminal_dir: &std::path::Path) -> Option<String> {
    let mut search_roots: Vec<std::path::PathBuf> = Vec::new();
    let model_p = std::path::Path::new(model_path);
    if let Some(parent) = model_p.parent() {
        search_roots.push(parent.to_path_buf());
        if let Some(grand) = parent.parent() {
            search_roots.push(grand.to_path_buf());
        }
    }
    search_roots.push(terminal_dir.join("models"));
    for root in search_roots {
        let Ok(entries) = std::fs::read_dir(&root) else {
            continue;
        };
        let mut candidates: Vec<std::path::PathBuf> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.is_dir()
                    && p.file_name()
                        .and_then(|n| n.to_str())
                        .map(|n| n.to_ascii_lowercase().contains("dmtp"))
                        .unwrap_or(false)
                    && is_valid_dmtp_dir(p)
            })
            .collect();
        candidates.sort();
        if let Some(found) = candidates.into_iter().next() {
            return Some(found.to_string_lossy().to_string());
        }
    }
    None
}

/// 构建原版 PolyStrata `strata-config.json` 的 `vision` 配置块及是否需要开启顶层 `vram_elastic`。
/// 兼容 `v0.2.20-poly.13+` 按需弹性 GPU 视觉（`elastic` + `elastic_idle_s` + `vram_elastic`）以及旧版 `server.py`。
#[allow(clippy::too_many_arguments)]
fn build_polystrata_vision_config(
    vision_worker: &str,
    mmproj: &str,
    model_path: &str,
    vision_residency: Option<&str>,
    no_mmproj_offload: bool,
    vision_cpu: Option<bool>,
    vision_max_merged: Option<u32>,
    vision_idle_seconds: Option<u32>,
    is_hip: bool,
    supports_elastic_vision: bool,
    parallel: u32,
) -> (serde_json::Value, bool) {
    let explicit_res = vision_residency
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_ascii_lowercase);
    let is_cpu = no_mmproj_offload
        || vision_cpu.unwrap_or(false)
        || explicit_res.as_deref() == Some("cpu");

    let mut vis = serde_json::json!({
        "exe": vision_worker,
        "mmproj": mmproj,
        "model": model_path,
        "gpu": !is_cpu,
    });
    if let Some(max_tok) = vision_max_merged.filter(|&v| v > 0) {
        vis["max_tokens"] = serde_json::json!(max_tok.min(16384));
    }

    if is_cpu || !supports_elastic_vision {
        return (vis, false);
    }

    // 未显式指定时默认按需弹性（对齐 PolyStrata v0.2.20-poly.13+ CUDA 默认行为；HIP 下默认常驻）
    let want_elastic = match explicit_res.as_deref() {
        Some("resident") => false,
        Some("overlay") => !is_hip,
        _ => !is_hip,
    };

    if want_elastic {
        vis["elastic"] = serde_json::json!(true);
        if let Some(idle_s) = vision_idle_seconds.filter(|&v| v > 0) {
            vis["elastic_idle_s"] = serde_json::json!(idle_s.min(3600));
        }
        let enable_vram_elastic = parallel <= 1;
        (vis, enable_vram_elastic)
    } else {
        // 显式写入 elastic: false，防止新版 server.py 的 VISION_ON_DEMAND_BY_DEFAULT 覆盖用户的「常驻显存」选择
        vis["elastic"] = serde_json::json!(false);
        (vis, false)
    }
}

/// 判断 Basalt 模型是否属于已移除 `--kv q4_0`（统一改用 `nvfp4`）的架构（Qwen4-35B-A3B / Qwen3.8-Flash-Next）。
fn is_basalt_q4_removed_model(model_arch: &str, model_path: &str) -> bool {
    let hint = format!("{model_arch} {model_path}").to_ascii_lowercase();
    hint.contains("qwen4")
        || hint.contains("flash-next")
        || hint.contains("flash_next")
        || hint.contains("qwen3.8-flash")
        || hint.contains("qwen38")
}

/// 判断是否为 Basalt Muse Glimmer 1.5（稠密模型，不支持专家卸载 / 弹性 KV / 显式 --drafter / 数值 --kv-resident）
fn is_basalt_muse_model(model_arch: &str, model_path: &str) -> bool {
    let hint = format!("{model_arch} {model_path}").to_ascii_lowercase();
    hint.contains("museglimmer") || hint.contains("muse glimmer") || hint.contains("muse-glimmer") || hint.contains("muse_glimmer")
}

/// 规范化 Basalt `--kv` 格式：
/// - v0.8.0 起 Qwen4-35B-A3B 与 Flash-Next 移除 `q4_0`（原为 `nvfp4` 别名），自动映射为 `nvfp4` 防拒启；
/// - Muse Glimmer 1.5 仅接受 `fp16` / `fp8` / `int8` / `nvfp4`（官方推荐 int8），旧的 q4_0/k8v4/k8v5 分别归一到 nvfp4/int8。
fn resolve_basalt_kv_type(raw_kv: Option<&str>, model_arch: &str, model_path: &str) -> String {
    let normalized = raw_kv
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_ascii_lowercase)
        .unwrap_or_else(|| "int8".to_string());
    if is_basalt_muse_model(model_arch, model_path) {
        return match normalized.as_str() {
            "fp16" | "fp8" | "int8" | "nvfp4" => normalized,
            "q4_0" | "q4" => "nvfp4".to_string(),
            "k8v4" | "k8v5" => "int8".to_string(),
            _ => "int8".to_string(),
        };
    }
    if normalized == "q4_0" && is_basalt_q4_removed_model(model_arch, model_path) {
        "nvfp4".to_string()
    } else {
        normalized
    }
}

/// 解析 Basalt 视觉模式：仅支持 dynamic / off / cpu；
/// 已下线的 GPU 常驻（旧的 `gpu` / `resident` / 纯数字编号）统一回退 dynamic，空值或非法值同样回退 dynamic。
fn resolve_basalt_vision(raw_vision: Option<&str>) -> String {
    match raw_vision.map(str::trim) {
        Some("off") => "off".to_string(),
        Some("cpu") => "cpu".to_string(),
        _ => "dynamic".to_string(),
    }
}

/// 引擎内编码视觉的架构（Muse Glimmer / Hy4-flash / Gemma 4）只支持 `--vision dynamic` 或 off，
/// 传 cpu 或 GPU 编号会被引擎拒绝；这里统一收敛到 dynamic，避免按旧模型配置启动失败。
fn is_basalt_dynamic_only_vision_model(model_arch: &str, model_path: &str) -> bool {
    let hint = format!("{model_arch} {model_path}").to_ascii_lowercase();
    is_basalt_muse_model(model_arch, model_path)
        || hint.contains("hy4")
        || hint.contains("gemma")
}
fn resolve_basalt_vision_for_model(raw_vision: Option<&str>, model_arch: &str, model_path: &str) -> String {
    if is_basalt_dynamic_only_vision_model(model_arch, model_path) {
        return match raw_vision.map(str::trim) {
            Some("off") => "off".to_string(),
            _ => "dynamic".to_string(),
        };
    }
    resolve_basalt_vision(raw_vision)
}

/// 探测 Basalt 安装目录是否支持指定服务端配置键：
/// v0.8.0+ 所有参数集中声明于 `data/flags.toml`；旧版（<= v0.7.3）声明于 `serve/config.py`。
fn basalt_supports_config_key(basalt_root: &std::path::Path, key: &str) -> bool {
    if let Ok(flags_toml) = std::fs::read_to_string(basalt_root.join("data").join("flags.toml")) {
        if flags_toml.contains(key) {
            return true;
        }
    }
    let serve_config_py =
        std::fs::read_to_string(basalt_root.join("serve").join("config.py")).unwrap_or_default();
    serve_config_py.contains(&format!("\"{key}\""))
}

/// 校验路径是否为纯 ASCII（KVMem PolyStrata 官方明确要求运行包与模型路径不含中文字符）
fn ensure_ascii_path(label: &str, path: &str) -> Result<(), String> {
    if !path.is_ascii() {
        return Err(format!(
            "PolyStrata 要求{label}为纯英文路径（不能包含中文或非 ASCII 字符），请移至全英文目录后重试：{path}"
        ));
    }
    Ok(())
}

/// 启动前统一校验模型主体、分卷完整度、`.part` 残留及 GGUF 二进制完整性；
/// 覆盖前端点击、托盘启动、全局快捷键与前端预检，返回最终用于启动的主文件路径。
pub(crate) fn validate_launch_model_files(
    registry: Option<&crate::downloads::DownloadRegistry>,
    model_path: &str,
    mmproj_path: Option<&str>,
    draft_path: Option<&str>,
    ple_path: Option<&str>,
) -> Result<String, String> {
    let trimmed = model_path.trim();
    if trimmed.is_empty() {
        return Err("模型文件路径为空".into());
    }
    let model_p = std::path::Path::new(trimmed);
    if registry.map(|r| r.is_downloading_path(model_p)).unwrap_or(false) {
        return Err("模型或分卷仍在下载中，请等待下载全部完成后再启动".into());
    }
    if crate::downloads::has_incomplete_part_for_path(model_p) {
        return Err("模型或分卷尚未下载完整（存在未完成的 .part 缓存文件），请先在下载任务中继续完成或清理后再启动".into());
    }

    let ple_trimmed = ple_path.map(str::trim).filter(|p| !p.is_empty());

    let resolved_model_path = if trimmed.to_ascii_lowercase().ends_with(".gguf") {
        if let Some(group) = crate::find_split_group_impl(model_p) {
            if !group.missing_parts.is_empty() {
                // 当已配置外置 PLE / N-gram 表（--ple / --ple-gguf）且仅缺最后一卷时，允许由外置表直接补齐启动
                let covered_by_ple = ple_trimmed.is_some()
                    && group.missing_parts.len() == 1
                    && group.missing_parts[0] == group.total;
                if !covered_by_ple {
                    let missing = group.missing_parts.iter().map(u32::to_string).collect::<Vec<_>>().join(", ");
                    return Err(format!(
                        "分卷不完整：共 {} 卷，已找到 {} 卷，缺失第 {} 卷，请补齐或通过「关联分卷」指定外置 N-gram 表后再启动",
                        group.total, group.found, missing
                    ));
                }
            }
            for part in &group.parts {
                let part_p = std::path::Path::new(part);
                if registry.map(|r| r.is_downloading_path(part_p)).unwrap_or(false)
                    || crate::downloads::has_incomplete_part_for_path(part_p)
                {
                    return Err("模型分卷仍在下载中或存在未完成的 .part 缓存文件，请等待下载完成后再启动".into());
                }
                crate::verify_gguf_file_complete(part_p)?;
            }
            group.primary_path
        } else {
            if !model_p.exists() {
                return Err(format!("模型文件不存在：{}", trimmed));
            }
            crate::verify_gguf_file_complete(model_p)?;
            trimmed.to_string()
        }
    } else if trimmed.to_ascii_lowercase().ends_with(".ninfer") {
        if !model_p.exists() {
            return Err(format!("模型文件不存在：{}", trimmed));
        }
        use std::io::Read as _;
        let mut magic = [0u8; 6];
        let mut f = std::fs::File::open(model_p)
            .map_err(|e| format!("无法打开模型文件 {}：{e}", trimmed))?;
        if f.read_exact(&mut magic).is_err() || &magic != b"NINFER" {
            return Err(format!("NInfer 模型文件头损坏或不完整：{}", trimmed));
        }
        trimmed.to_string()
    } else {
        if !model_p.exists() {
            return Err(format!("模型文件不存在：{}", trimmed));
        }
        trimmed.to_string()
    };

    if let Some(mmproj) = mmproj_path.map(str::trim).filter(|p| !p.is_empty()) {
        let mp = std::path::Path::new(mmproj);
        if registry.map(|r| r.is_downloading_path(mp)).unwrap_or(false)
            || crate::downloads::has_incomplete_part_for_path(mp)
        {
            return Err("图像识别模型（mmproj）仍在下载中或尚未完成，请等待下载完成后再启动".into());
        }
        if !mp.exists() {
            return Err(format!("图像识别模型（mmproj）不存在：{}", mmproj));
        }
        if mmproj.to_ascii_lowercase().ends_with(".gguf") {
            crate::verify_gguf_file_complete(mp)?;
        }
    }

    if let Some(draft) = draft_path.map(str::trim).filter(|p| !p.is_empty()) {
        let dp = std::path::Path::new(draft);
        if registry.map(|r| r.is_downloading_path(dp)).unwrap_or(false)
            || crate::downloads::has_incomplete_part_for_path(dp)
        {
            return Err("草稿模型（-md）仍在下载中或尚未完成，请等待下载完成后再启动".into());
        }
        if !dp.exists() {
            return Err(format!("Draft/DFlash 草稿模型不存在：{}", draft));
        }
        if draft.to_ascii_lowercase().ends_with(".gguf") {
            crate::verify_gguf_file_complete(dp)?;
        }
    }

    if let Some(ple) = ple_trimmed {
        let pp = std::path::Path::new(ple);
        if registry.map(|r| r.is_downloading_path(pp)).unwrap_or(false)
            || crate::downloads::has_incomplete_part_for_path(pp)
        {
            return Err("外置 PLE / N-gram 嵌入表仍在下载中或尚未完成，请等待下载完成后再启动".into());
        }
        if !pp.exists() {
            return Err(format!("外置 PLE / N-gram 嵌入表文件不存在：{}", ple));
        }
        if ple.to_ascii_lowercase().ends_with(".gguf") {
            crate::verify_gguf_file_complete(pp)?;
        }
    }

    Ok(resolved_model_path)
}

pub(crate) fn build_server_launch(app: &AppHandle, model_id: &str, profile_id: &str) -> Result<ServerLaunchPlan, String> {
    let config = read_config(app)?;
    let model = config.models.iter().find(|item| item.id == model_id).cloned().ok_or("未找到模型配置")?;
    let profile = model.profiles.iter().find(|item| item.id == profile_id)
        .or_else(|| config.profiles.iter().find(|item| item.id == profile_id))
        .cloned().ok_or("未找到运行预设")?;

    // 对外模型名：重命名（displayName）优先，无重命名时回退默认名；
    // API 请求（--alias / --model-id）、托盘与状态栏均以此为准
    let model_display_name = model
        .display_name
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(model.name.as_str())
        .to_string();

    let is_basalt_model = model.path.to_ascii_lowercase().ends_with(".basalt");
    let (chosen_path, engine_display_name, engine_display_backend) = if let Some(ref eid) = profile.engine_id.filter(|s| !s.trim().is_empty()) {
        let engine = config.engines.iter().find(|e| &e.id == eid)
            .ok_or_else(|| format!("未找到预设关联的引擎分支（ID: {}），请在预设中重新选择引擎或在设置中恢复该分支", eid))?;
        if is_basalt_model && detect_engine_type(&engine.path) != "basalt" {
            if let Some(basalt_eng) = config.engines.iter().find(|e| detect_engine_type(&e.path) == "basalt") {
                (basalt_eng.path.clone(), basalt_eng.name.clone(), basalt_eng.backend.clone())
            } else {
                return Err("当前模型为 .basalt 格式，必须使用 Basalt 引擎运行。请先前往「设置 → 引擎管理」添加 basalt.exe，再启动该模型。".into());
            }
        } else {
            (engine.path.clone(), engine.name.clone(), engine.backend.clone())
        }
    } else if is_basalt_model {
        if let Some(basalt_eng) = config.engines.iter().find(|e| detect_engine_type(&e.path) == "basalt") {
            (basalt_eng.path.clone(), basalt_eng.name.clone(), basalt_eng.backend.clone())
        } else if detect_engine_type(&config.server_path) == "basalt" {
            let active_eng = config.active_engine_id.as_ref()
                .and_then(|aid| config.engines.iter().find(|e| &e.id == aid));
            let name = active_eng.map(|e| e.name.clone()).unwrap_or_else(|| "Basalt".to_string());
            let backend = active_eng.and_then(|e| e.backend.clone());
            (config.server_path.clone(), name, backend)
        } else {
            return Err("当前模型为 .basalt 格式，但尚未安装或登记 Basalt 引擎。请先前往「设置 → 引擎管理」添加 basalt.exe，再启动该模型。".into());
        }
    } else {
        let active_eng = config.active_engine_id.as_ref()
            .and_then(|aid| config.engines.iter().find(|e| &e.id == aid));
        let name = active_eng.map(|e| e.name.clone()).unwrap_or_else(|| "默认引擎".to_string());
        let backend = active_eng.and_then(|e| e.backend.clone());
        (config.server_path.clone(), name, backend)
    };

    if chosen_path.trim().is_empty() {
        return Err("请先在设置中指定 Server 可执行文件（如 llama-server.exe 或分支版本）".into());
    }
    if !PathBuf::from(&chosen_path).exists() {
        return Err(format!("引擎 Server 文件不存在：{}", chosen_path));
    }

    let engine_type = detect_engine_type(&chosen_path);
    let effective_api_key = resolve_api_key(&profile.extra_args, profile.api_key.as_deref());
    let mmproj_path = profile.mmproj_path.as_deref().filter(|p| !p.trim().is_empty());
    let mtp_draft_path = profile.mtp_draft_path.as_deref().filter(|p| !p.trim().is_empty());
    let resolved_spec_mode = profile.spec_type.as_deref().unwrap_or_else(|| {
        if profile.mtp {
            "mtp"
        } else if mtp_draft_path.is_some() {
            "draft"
        } else {
            "none"
        }
    });
    let required_draft_path = if engine_type == "polystrata" {
        // 原版 PolyStrata：draft（--draft-model）与 dflash（--dflash2）都需要指定草稿文件或目录；内置 MTP 与 DMTP 不走 mtp_draft_path
        if resolved_spec_mode == "draft" {
            let draft = mtp_draft_path.ok_or_else(|| {
                "已启用外置草稿模型（--draft-model），但未指定草稿模型路径".to_string()
            })?;
            Some(draft)
        } else if resolved_spec_mode == "dflash" {
            let draft = mtp_draft_path.ok_or_else(|| {
                "已启用 DFlash 2 投机解码（--dflash2），但未指定 DFlash2 权重目录或文件路径".to_string()
            })?;
            Some(draft)
        } else {
            None
        }
    } else if engine_type == "polystrata_kvmem" {
        // KVMem PolyStrata：仅在「外置草稿（draft）」模式下要求草稿 GGUF；内置 MTP / DMTP 无需 mtp_draft_path
        if resolved_spec_mode == "draft" {
            let draft = mtp_draft_path.ok_or_else(|| {
                "已启用外置草稿模型（--draft-model），但未指定草稿模型 GGUF 路径".to_string()
            })?;
            Some(draft)
        } else {
            None
        }
    } else if engine_type != "ninfer"
        && engine_type != "ninfer_kvmem"
        && engine_type != "basalt"
        && (resolved_spec_mode == "dflash" || resolved_spec_mode == "draft")
    {
        let draft = mtp_draft_path.ok_or_else(|| {
            if resolved_spec_mode == "dflash" {
                "已启用 DFlash 投机采样，但未指定伴随草稿模型路径（-md）".to_string()
            } else {
                "已启用外置草稿模型，但未指定草稿模型路径（-md）".to_string()
            }
        })?;
        Some(draft)
    } else {
        None
    };

    let ple_path = model.ple_path.as_deref().map(str::trim).filter(|p| !p.is_empty());

    // 启动前校验：分卷完整、无活跃下载与 .part 残片、GGUF 张量边界未截断（在杀掉旧进程之前返回明确错误）
    let registry = app.try_state::<crate::downloads::DownloadRegistry>();
    let model_path = validate_launch_model_files(
        registry.as_deref(),
        &model.path,
        mmproj_path,
        required_draft_path,
        ple_path,
    )?;

    // 解析 extra_args 用于防冲突去重检测与后续参数拼接
    let extra_tokens = shlex::split(&profile.extra_args).unwrap_or_default();
    let has_extra_arg = |flag: &str| -> bool {
        extra_tokens.iter().any(|arg| arg == flag || arg.starts_with(&format!("{flag}=")))
    };

    // NInfer 结构化请求日志 tail 游标（第 14 节填充；llama.cpp / polystrata 引擎保持 None）
    let mut ninfer_request_log_tail: Option<RequestLogTail> = None;
    let mut effective_host = profile.host.clone();

    let mut command = if engine_type == "basalt" {
        if !model_path.to_ascii_lowercase().ends_with(".basalt") {
            return Err(format!(
                "Basalt 引擎仅支持 .basalt 单文件格式模型，请导入或从社区下载 .basalt 模型包（当前文件：{model_path}）"
            ));
        }
        let exe_path = std::path::Path::new(&chosen_path);
        let exe_dir = exe_path
            .parent()
            .ok_or_else(|| format!("无法解析 Basalt 可执行文件所在目录：{chosen_path}"))?;
        let basalt_root = find_basalt_root(exe_path).ok_or_else(|| {
            format!(
                "未在 Basalt 目录树中找到 serve/server.py（当前选择：{chosen_path}），请确认导入的是完整的 Basalt 目录"
            )
        })?;
        let python_exe = find_basalt_python(&basalt_root).ok_or_else(|| {
            format!(
                "未找到 Basalt 虚拟环境 Python 3.12+（期望位于 {}\\.venv），请先在引擎管理中执行「初始化环境」或在目录内运行 uv sync",
                basalt_root.display()
            )
        })?;
        let resolved_py = resolve_venv_base_python(&python_exe);
        let launch_python = resolved_py.executable;
        let venv_dir = resolved_py.venv_dir;
        let venv_site_packages = resolved_py.site_packages;

        // 快速校验虚拟环境 Python 版本满足 Basalt serve >= 3.12 硬性要求
        {
            let mut ver_cmd = Command::new(&launch_python);
            ver_cmd
                .env_remove("__PYVENV_LAUNCHER__")
                .env_remove("PYTHONHOME")
                .env_remove("PYTHONPATH")
                .arg("--version");
            #[cfg(windows)]
            {
                use std::os::windows::process::CommandExt;
                ver_cmd.creation_flags(0x08000000);
            }
            if let Ok(out) = ver_cmd.output() {
                let text = format!(
                    "{} {}",
                    String::from_utf8_lossy(&out.stdout),
                    String::from_utf8_lossy(&out.stderr)
                );
                if let Some(ver_token) = text.split_whitespace().find(|t| t.contains('.')) {
                    let nums: Vec<u32> = ver_token
                        .split('.')
                        .filter_map(|p| p.parse::<u32>().ok())
                        .collect();
                    if nums.len() >= 2 && (nums[0] < 3 || (nums[0] == 3 && nums[1] < 12)) {
                        return Err(format!(
                            "Basalt 服务需要 Python 3.12 或更高版本，当前虚拟环境为 Python {}.{}（{}），请升级 .venv 至 Python 3.12+",
                            nums[0],
                            nums[1],
                            python_exe.display()
                        ));
                    }
                }
            }
        }

        let app_dir = app
            .path()
            .app_data_dir()
            .map_err(|e| format!("无法获取应用数据目录：{e}"))?;
        let model_hash = {
            use std::collections::hash_map::DefaultHasher;
            use std::hash::{Hash, Hasher};
            let mut h = DefaultHasher::new();
            model_path.to_lowercase().hash(&mut h);
            format!("{:016x}", h.finish())
        };
        let configs_dir = app_dir.join("basalt_configs");
        let _ = std::fs::create_dir_all(&configs_dir);
        let config_path = configs_dir.join(format!("launch_{model_hash}.json"));

        let ep_save_path = profile
            .expert_profile_path
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| s.to_string())
            .unwrap_or_else(|| {
                let ep_dir = app_dir.join("basalt_expert_profiles");
                let _ = std::fs::create_dir_all(&ep_dir);
                ep_dir.join(format!("{model_hash}.prof")).to_string_lossy().to_string()
            });

        let kv_val = resolve_basalt_kv_type(profile.kv_dtype.as_deref(), &model.architecture, &model_path);
        let gpu_index = profile.device_index.unwrap_or(0);
        let is_muse = is_basalt_muse_model(&model.architecture, &model_path);
        let vision_val = resolve_basalt_vision_for_model(profile.basalt_vision.as_deref(), &model.architecture, &model_path);
        let max_running = profile.parallel.clamp(1, 64);
        let max_context = profile.context_size.max(1024);
        let vram_reserve = profile
            .vram_reserve_mib
            .filter(|&v| v > 0)
            .map(|v| v.clamp(256, 8192));
        let ple_io = profile
            .basalt_ple_io
            .as_deref()
            .map(str::trim)
            .filter(|s| matches!(*s, "direct" | "ram"));
        let ple_row_cache = profile.basalt_ple_row_cache.filter(|&v| v > 0);
        let resident_budget_gib = profile.basalt_resident_budget_gib.filter(|&v| v > 0);
        let pool_workers = profile.basalt_pool_workers.filter(|&v| v > 0);
        let fit_max_tokens = profile.basalt_fit_max_tokens.unwrap_or(true);
        let explicit_resident_experts = profile.basalt_resident_experts == Some(true);
        let media_cache_enabled = profile.basalt_media_cache.unwrap_or(true);
        let thinking_max_codeblocks = profile.basalt_thinking_max_codeblocks.filter(|&v| v > 0);
        // 检测当前 Basalt 前端是否支持 media-cache / thinking-max-codeblocks（兼容 v0.8.0+ data/flags.toml 与旧版 serve/config.py）
        let supports_media_cache = basalt_supports_config_key(&basalt_root, "media-cache");
        let supports_thinking_max_codeblocks =
            basalt_supports_config_key(&basalt_root, "thinking-max-codeblocks");

        let mut model_entry = serde_json::json!({
            "alias": model_display_name,
            "model": model_path,
            "gpu": gpu_index.to_string(),
            "kv": kv_val,
            "max-context": max_context,
            "max-running": max_running,
            "fit-max-tokens": fit_max_tokens,
            "vision": vision_val,
            "temperature": profile.temperature,
            "top-p": profile.top_p,
        });
        if vision_val == "dynamic" && media_cache_enabled && supports_media_cache {
            model_entry["media-cache"] = serde_json::json!(true);
        }
        if profile.min_p > 0.0 {
            model_entry["min-p"] = serde_json::json!(profile.min_p);
        }
        if let Some(tk) = profile.top_k {
            if tk > 0 {
                model_entry["top-k"] = serde_json::json!(tk);
            }
        }
        if let Some(seed) = profile.seed {
            if seed >= 0 {
                model_entry["seed"] = serde_json::json!(seed);
            }
        }
        let effort = profile.reasoning_effort.trim().to_lowercase();
        if matches!(effort.as_str(), "none" | "low" | "medium" | "high" | "xhigh" | "max") {
            model_entry["reasoning-effort"] = serde_json::json!(effort);
        }
        if let Some(budget) = profile.reasoning_budget {
            if budget > 0 {
                model_entry["reasoning-budget-tokens"] = serde_json::json!(budget);
            }
        }
        if let Some(max_cb) = thinking_max_codeblocks {
            if !supports_thinking_max_codeblocks {
                return Err(
                    "当前 Basalt 引擎版本不支持 --thinking-max-codeblocks（需 Basalt v0.7.2+）。请更新 Basalt 引擎，或在预设中将「思考代码块上限」设为 0。".into(),
                );
            }
            model_entry["thinking-max-codeblocks"] = serde_json::json!(max_cb);
        }

        // 将可能随架构变化的引擎开关放在顶层 engine 中，Basalt 会自动忽略不适用于当前架构的字段而不报错；
        // 未显式开启或设为 0/auto 的高级参数一律省略，交给引擎内置自适应默认值（避免误传 ple-row-cache=0 禁用缓存）。
        let mut engine_obj = if is_muse {
            serde_json::json!({})
        } else {
            serde_json::json!({
                "expert-profile-save": ep_save_path,
            })
        };
        if !is_muse && explicit_resident_experts {
            engine_obj["resident-experts"] = serde_json::json!(true);
        }
        if let Some(vr) = vram_reserve {
            engine_obj["vram-reserve-mib"] = serde_json::json!(vr);
        }
        if !is_muse {
            if let Some(mode) = ple_io {
                engine_obj["ple-io"] = serde_json::json!(mode);
            }
            if ple_io != Some("ram") {
                if let Some(rc) = ple_row_cache {
                    engine_obj["ple-row-cache"] = serde_json::json!(rc);
                }
            }
            if let Some(bg) = resident_budget_gib {
                engine_obj["resident-budget-gib"] = serde_json::json!(bg);
            }
            if let Some(pw) = pool_workers {
                engine_obj["pool-workers"] = serde_json::json!(pw);
            }
            // Muse 的 --kv-resident 只接受 host/auto，数值 N 会被拒绝；宁可不传，使用默认全显存 KV
            if let Some(kv_res) = profile.basalt_kv_resident {
                if kv_res >= 20_480 && kv_res < max_context {
                    engine_obj["kv-resident"] = serde_json::json!(kv_res);
                }
            }
        }
        let drafter_mode = profile.basalt_drafter.as_deref().unwrap_or("auto");
        // --drafter 仅 Qwen4-35B-A3B 支持（flags.toml models = ["qwen4exp"]），其他架构只允许通过 --spec 控制开关/窗口
        let explicit_drafter_supported = {
            let hint = format!("{} {}", model.architecture, model_path).to_ascii_lowercase();
            hint.contains("qwen4")
        };
        match drafter_mode {
            "off" => {
                engine_obj["spec"] = serde_json::json!(0);
            }
            "dflash2" | "mtp" | "dmtp" if explicit_drafter_supported => {
                engine_obj["drafter"] = serde_json::json!(drafter_mode);
                if let Some(sp) = profile.basalt_spec {
                    engine_obj["spec"] = serde_json::json!(sp);
                }
            }
            _ => {
                if let Some(sp) = profile.basalt_spec {
                    engine_obj["spec"] = serde_json::json!(sp);
                }
            }
        }

        let cfg_json = serde_json::json!({
            "version": 2,
            "models": [model_entry],
            "engine": engine_obj,
            "server": {
                "host": profile.host,
                "port": profile.port,
            }
        });
        let serialized = serde_json::to_string_pretty(&cfg_json)
            .map_err(|e| format!("序列化 Basalt 启动配置失败：{e}"))?;
        std::fs::write(&config_path, serialized)
            .map_err(|e| format!("写入 Basalt 启动配置失败：{e}"))?;

        // 直接以解析后的底层 Python 启动 `serve.server --engine-bin <basalt.exe>`，
        // 彻底绕开 Windows `uv venv` trampoline 跳板及 MSI 安装后继承 RedirectionGuard 时
        // `pyvenv.cfg` 目录联接（Junction）触发 `<frozen getpath> OSError(22)` 的问题，
        // 同时让 CookLLM 直接托管 serve.server 进程树，停止服务时无孤儿残留。
        let mut cmd = Command::new(&launch_python);
        cmd.current_dir(&basalt_root);
        cmd.env_remove("__PYVENV_LAUNCHER__");
        cmd.env_remove("PYTHONHOME");
        cmd.env("PYTHONUNBUFFERED", "1");
        cmd.env("PYTHONUTF8", "1");
        if let Some(ref vd) = venv_dir {
            cmd.env("VIRTUAL_ENV", vd);
        }
        if let Some(ref sp) = venv_site_packages {
            // 通过轻量 sitecustomize.py 调用 site.addsitedir 将 .venv\Lib\site-packages 及 .pth
            // 插入 sys.path 前部：既完整激活虚拟环境，又完全避免触发 CPython 读取含 Junction 的 pyvenv.cfg。
            let boot_dir = app_dir.join("basalt_py_bootstrap");
            let _ = std::fs::create_dir_all(&boot_dir);
            let sc_path = boot_dir.join("sitecustomize.py");
            let need_write = std::fs::read_to_string(&sc_path)
                .map(|existing| existing != VENV_SITECUSTOMIZE_SRC)
                .unwrap_or(true);
            if need_write {
                let _ = std::fs::write(&sc_path, VENV_SITECUSTOMIZE_SRC);
            }
            cmd.env("COOKLLM_VENV_SITE_PACKAGES", sp);
            let mut new_pp = boot_dir.into_os_string();
            if let Some(existing_pp) = std::env::var_os("PYTHONPATH") {
                if !existing_pp.is_empty() {
                    #[cfg(windows)]
                    new_pp.push(";");
                    #[cfg(not(windows))]
                    new_pp.push(":");
                    new_pp.push(existing_pp);
                }
            }
            cmd.env("PYTHONPATH", new_pp);
        } else if venv_dir.is_some() {
            cmd.env("__PYVENV_LAUNCHER__", &python_exe);
        }

        // 自动补充 CUDA 13 运行时 DLL 目录到 PATH（若 exe 同级缺少 cublas64_13.dll，复用本机 CUDA 或其他引擎自带目录）
        #[cfg(windows)]
        if !exe_dir.join("cublas64_13.dll").is_file() {
            let mut extra_cuda_dirs: Vec<std::path::PathBuf> = Vec::new();
            for eng in &config.engines {
                if let Some(parent) = std::path::Path::new(&eng.path).parent() {
                    if parent.join("cublas64_13.dll").is_file() {
                        extra_cuda_dirs.push(parent.to_path_buf());
                    }
                    let rt_cuda = parent.join("runtime").join("cuda");
                    if rt_cuda.join("cublas64_13.dll").is_file() {
                        extra_cuda_dirs.push(rt_cuda);
                    }
                }
            }
            if let Ok(cuda_path) = std::env::var("CUDA_PATH") {
                for sub in ["bin\\x64", "bin"] {
                    let cand = std::path::PathBuf::from(&cuda_path).join(sub);
                    if cand.join("cublas64_13.dll").is_file() {
                        extra_cuda_dirs.push(cand);
                    }
                }
            }
            if !extra_cuda_dirs.is_empty() {
                let mut new_path = std::ffi::OsString::new();
                for d in &extra_cuda_dirs {
                    new_path.push(d.as_os_str());
                    new_path.push(";");
                }
                new_path.push(std::env::var_os("PATH").unwrap_or_default());
                cmd.env("PATH", new_path);
            }
        }

        cmd.arg("-m").arg("serve.server")
            .arg("--engine-bin").arg(&chosen_path)
            .arg("--config").arg(&config_path);
        // Basalt v2 规定 api-key 只能通过命令行传入，不得写入配置文件
        if let Some(ref key) = effective_api_key {
            if !has_extra_arg("--api-key") {
                cmd.arg("--api-key").arg(key);
            }
        }
        if !extra_tokens.is_empty() {
            cmd.args(&extra_tokens);
        }
        cmd
    } else if engine_type == "polystrata_kvmem" {
        let worker_path = std::path::Path::new(&chosen_path);
        let worker_dir = worker_path
            .parent()
            .ok_or_else(|| format!("无法解析 PolyStrata Worker 所在目录：{chosen_path}"))?;
        let poly_root = find_polystrata_kvmem_root(worker_path).ok_or_else(|| {
            format!(
                "未在 KVMem PolyStrata 目录树中找到 tools/polystrata/server.py（当前选择：{chosen_path}），请确认导入的是官方 KVMem PolyStrata 完整解压包"
            )
        })?;
        let server_py = poly_root.join("tools").join("polystrata").join("server.py");
        let source_dir = poly_root.join("backends").join("polystrata");
        if !source_dir.is_dir() {
            return Err(format!(
                "缺少 PolyStrata 前端目录：{}，请确认运行包解压完整",
                source_dir.display()
            ));
        }

        let bundled_python = if cfg!(windows) {
            poly_root.join("runtime").join("python").join("python.exe")
        } else {
            poly_root.join("runtime").join("python").join("bin").join("python3")
        };
        if !bundled_python.is_file() {
            return Err(format!(
                "未找到 PolyStrata 内置便携 Python（{}），请下载官方完整预编译包",
                bundled_python.display()
            ));
        }

        // 官方硬约束：运行包与模型文件路径不能包含中文等非 ASCII 字符
        ensure_ascii_path("PolyStrata 运行包目录", &poly_root.to_string_lossy())?;
        ensure_ascii_path("模型文件路径", &model_path)?;
        if let Some(mmproj) = mmproj_path {
            ensure_ascii_path("视觉模型（mmproj）路径", mmproj)?;
        }
        if let Some(draft) = mtp_draft_path {
            ensure_ascii_path("草稿模型路径", draft)?;
        }

        let rocm_dir = worker_dir.join("rocm");
        let is_hip = crate::engines::is_polystrata_hip_dir(worker_dir);
        let poly_backend = if is_hip { "hip" } else { "cuda" };
        let device_index = profile.device_index.unwrap_or(0) as usize;
        let is_qwen4 = model.architecture.eq_ignore_ascii_case("qwen4exp")
            || model.architecture.to_ascii_lowercase().contains("qwen4");
        // 读取一次 server.py 源码做能力探测，兼顾 v0.20.poly2+ 新特性与旧版 KVMem PolyStrata 兼容
        let server_py_src = std::fs::read_to_string(&server_py).unwrap_or_default();
        let supports_dmtp = server_py_src.contains("--dmtp-dir");
        let supports_recent = server_py_src.contains("--recent");
        let supports_cache_min = server_py_src.contains("--cache-min-tokens");
        let supports_reasoning_close_retry = server_py_src.contains("--reasoning-close-retry");
        let supports_draft_screen = server_py_src.contains("--draft-screen");
        let supports_leviathan = server_py_src.contains("--leviathan");
        let supports_external_mtp_gguf = server_py_src.contains("external_mtp_gguf");
        let supports_vision_elastic = server_py_src.contains("--vision-elastic");
        let supports_vision_idle = server_py_src.contains("--vision-idle-s");

        // 拆分 extra_args：首个 `--` 之前为 server.py wrapper 参数，之后为透传给 strata-poly 的原生 worker 参数
        let (wrapper_extra, worker_extra): (&[String], &[String]) =
            if let Some(sep) = extra_tokens.iter().position(|t| t == "--") {
                (&extra_tokens[..sep], &extra_tokens[sep + 1..])
            } else {
                (&extra_tokens[..], &[])
            };
        let has_wrapper_arg = |flag: &str| -> bool {
            wrapper_extra.iter().any(|arg| arg == flag || arg.starts_with(&format!("{flag}=")))
        };
        let has_worker_arg = |flag: &str| -> bool {
            worker_extra.iter().any(|arg| arg == flag || arg.starts_with(&format!("{flag}=")))
        };

        let mut cmd = Command::new(&bundled_python);
        cmd.current_dir(&poly_root);
        cmd.env("PYTHONUNBUFFERED", "1");
        cmd.env("PYTHONUTF8", "1");
        cmd.env("STRATA_REQUEST_LINES", "1");

        if is_hip {
            let rocm_bin = rocm_dir.join("bin");
            if rocm_bin.is_dir() {
                cmd.env("ROCM_PATH", &rocm_dir);
                cmd.env("HIP_PATH", &rocm_dir);
                let current_path = std::env::var_os("PATH").unwrap_or_default();
                let mut new_path = rocm_bin.into_os_string();
                #[cfg(windows)]
                new_path.push(";");
                #[cfg(not(windows))]
                new_path.push(":");
                new_path.push(&current_path);
                cmd.env("PATH", new_path);
            }
        } else {
            cmd.env("CUDA_DEVICE_ORDER", "PCI_BUS_ID");
        }

        if let Some(ref key) = effective_api_key {
            cmd.env("STRATA_API_KEY", key);
        }

        // 1. 启动入口与核心资产
        cmd.arg(&server_py)
            .arg("--source").arg(&source_dir)
            .arg("--worker").arg(worker_path)
            .arg("--model").arg(&model_path)
            .arg("--backend").arg(poly_backend);

        // 2. GPU 选择：NVIDIA CUDA 需要完整 GPU UUID，AMD HIP 使用非负设备序号
        if !has_wrapper_arg("--gpu") {
            let gpu_arg = if is_hip {
                device_index.to_string()
            } else {
                crate::system::query_nvidia_gpu_uuid(device_index).ok_or_else(|| {
                    format!(
                        "PolyStrata CUDA 版需要 NVIDIA GPU UUID，但未能通过 nvidia-smi 获取第 {device_index} 号显卡的 UUID；请确认 NVIDIA 驱动正常，或在附加参数中手动指定 --gpu GPU-xxxx"
                    )
                })?
            };
            cmd.arg("--gpu").arg(gpu_arg);
        }

        // 3. 网络监听与对外模型别名（tools/polystrata/server.py 硬约束：非回环地址必须提供 STRATA_API_KEY）
        let is_loopback_host = |h: &str| -> bool {
            let trimmed = h.trim();
            trimmed.is_empty()
                || trimmed == "127.0.0.1"
                || trimmed.eq_ignore_ascii_case("localhost")
                || trimmed == "::1"
        };
        let mut sanitized_wrapper_extra: Vec<String> = Vec::with_capacity(wrapper_extra.len());
        let mut extra_host_forced_loopback = false;
        let mut extra_has_host = false;
        {
            let mut i = 0;
            while i < wrapper_extra.len() {
                let tok = &wrapper_extra[i];
                if tok == "--host" {
                    extra_has_host = true;
                    let next_val = wrapper_extra.get(i + 1).map(String::as_str).unwrap_or("");
                    if effective_api_key.is_none() && !is_loopback_host(next_val) {
                        sanitized_wrapper_extra.push("--host".into());
                        sanitized_wrapper_extra.push("127.0.0.1".into());
                        effective_host = "127.0.0.1".into();
                        extra_host_forced_loopback = true;
                    } else {
                        sanitized_wrapper_extra.push(tok.clone());
                        if let Some(val) = wrapper_extra.get(i + 1) {
                            sanitized_wrapper_extra.push(val.clone());
                            effective_host = val.clone();
                        }
                    }
                    i += 2;
                    continue;
                } else if let Some(val) = tok.strip_prefix("--host=") {
                    extra_has_host = true;
                    if effective_api_key.is_none() && !is_loopback_host(val) {
                        sanitized_wrapper_extra.push("--host=127.0.0.1".into());
                        effective_host = "127.0.0.1".into();
                        extra_host_forced_loopback = true;
                    } else {
                        sanitized_wrapper_extra.push(tok.clone());
                        effective_host = val.to_string();
                    }
                    i += 1;
                    continue;
                }
                sanitized_wrapper_extra.push(tok.clone());
                i += 1;
            }
        }
        if extra_host_forced_loopback {
            crate::process::emit_log(
                app,
                "system",
                "KVMem PolyStrata 未设置 API Key 时仅允许本机监听，已自动将附加参数中的 --host 切换为 127.0.0.1（如需局域网访问请填写 API Key）",
            );
        }
        if !extra_has_host {
            let host_trimmed = profile.host.trim();
            let bound_host = if !is_loopback_host(host_trimmed) && effective_api_key.is_none() {
                crate::process::emit_log(
                    app,
                    "system",
                    format!(
                        "KVMem PolyStrata 未设置 API Key 时仅允许本机监听，已自动将 {host_trimmed} 切换为 127.0.0.1（如需局域网访问请在预设中填写 API Key）"
                    ),
                );
                "127.0.0.1"
            } else if host_trimmed.is_empty() {
                "127.0.0.1"
            } else {
                host_trimmed
            };
            effective_host = bound_host.to_string();
            cmd.arg("--host").arg(bound_host);
        }
        if !has_wrapper_arg("--port") {
            cmd.arg("--port").arg(profile.port.to_string());
        }
        if !has_wrapper_arg("--model-alias") {
            cmd.arg("--model-alias").arg(&model_display_name);
        }

        // 4. 上下文、并发与 KVMem 分层显存预算（block=32 对齐，满足 Context >= Budget + Reserve）
        if !has_wrapper_arg("--kvmem-block-tokens") {
            cmd.arg("--kvmem-block-tokens").arg("32");
        }
        let raw_budget = profile.kvmem_budget.unwrap_or(16384);
        let aligned_budget = ((raw_budget / 32) * 32).max(64);
        let raw_reserve = profile.kvmem_gen_reserve.unwrap_or(2048);
        let aligned_reserve = ((raw_reserve / 32) * 32).max(32);
        let effective_context = profile.context_size.max(aligned_budget.saturating_add(aligned_reserve));
        if !has_wrapper_arg("--context") {
            cmd.arg("--context").arg(effective_context.to_string());
        }
        let concurrency = profile.parallel.clamp(1, 8);
        if !has_wrapper_arg("--concurrency") {
            cmd.arg("--concurrency").arg(concurrency.to_string());
        }
        if !has_wrapper_arg("--budget") {
            cmd.arg("--budget").arg(aligned_budget.to_string());
        }
        if !has_wrapper_arg("--reserve") {
            cmd.arg("--reserve").arg(aligned_reserve.to_string());
        }
        let mut aligned_sink_val = 0u32;
        if !has_wrapper_arg("--sink") {
            if let Some(sink) = profile.kvmem_sink_tokens.filter(|&n| n > 0) {
                let max_sink = aligned_budget.saturating_sub(32);
                if max_sink >= 32 {
                    let aligned_sink = ((sink / 32) * 32).clamp(32, max_sink);
                    aligned_sink_val = aligned_sink;
                    cmd.arg("--sink").arg(aligned_sink.to_string());
                }
            }
        }
        if supports_recent && !has_wrapper_arg("--recent") {
            if let Some(recent) = profile.kvmem_recent_tokens.filter(|&n| n > 0) {
                let max_recent = aligned_budget.saturating_sub(aligned_sink_val).saturating_sub(32);
                if max_recent >= 32 {
                    let aligned_recent = ((recent / 32) * 32).clamp(32, max_recent);
                    cmd.arg("--recent").arg(aligned_recent.to_string());
                }
            }
        }
        if supports_cache_min && !has_wrapper_arg("--cache-min-tokens") {
            if let Some(cache_min) = profile.kvmem_cache_min_tokens.filter(|&n| n > 0) {
                cmd.arg("--cache-min-tokens").arg(cache_min.to_string());
            }
        }
        if !has_wrapper_arg("--host-mib") {
            let host_mib = profile.kvmem_host_mib.unwrap_or(12288);
            cmd.arg("--host-mib").arg(host_mib.to_string());
        }
        if !has_wrapper_arg("--prefill") {
            let prefill = profile.prefill_chunk.unwrap_or_else(|| {
                if profile.batch_size > 0 {
                    profile.batch_size
                } else if supports_dmtp {
                    1024
                } else {
                    512
                }
            });
            cmd.arg("--prefill").arg(prefill.max(1).to_string());
        }
        if !has_wrapper_arg("--max-tokens") {
            // 0 = 不单设输出上限（对齐 v0.20.poly1 官方预设，防止截断 Qwen4 等长思考输出）
            let max_tokens = profile.default_max_tokens.unwrap_or(0).min(effective_context);
            cmd.arg("--max-tokens").arg(max_tokens.to_string());
        }
        if !has_wrapper_arg("--retained-sessions") {
            let default_sessions = (concurrency + 1).max(2);
            let sessions = profile.kvmem_sessions.unwrap_or(default_sessions).clamp(1, 16);
            cmd.arg("--retained-sessions").arg(sessions.to_string());
        }
        if !has_wrapper_arg("--vram-reserve-mib") {
            let vram_reserve = profile.vram_reserve_mib.unwrap_or(256).clamp(256, 65536);
            cmd.arg("--vram-reserve-mib").arg(vram_reserve.to_string());
        }

        // 5. KV 缓存格式（支持 f16 / q8_0 / fp8 / int8 / int8k；缺省 q8_0 对齐 v0.20.poly1 极速/质量预设）
        if !has_wrapper_arg("--kv-type") {
            let raw_kv = profile
                .kv_dtype
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or(profile.cache_type_k.as_str())
                .to_ascii_lowercase();
            let kv_type = match raw_kv.as_str() {
                "f16" | "fp16" => "f16",
                "q8_0" => "q8_0",
                "fp8" => "fp8",
                "int8" => "int8",
                "int8k" => "int8k",
                _ => "q8_0",
            };
            if is_qwen4 && kv_type != "f16" && kv_type != "q8_0" {
                return Err(format!(
                    "Qwen4 在 KVMem PolyStrata 下仅支持 q8_0 或 f16 KV 缓存格式（当前配置为 {kv_type}），请在预设中修改 KV 缓存格式"
                ));
            }
            cmd.arg("--kv-type").arg(kv_type);
        }

        // 6. 投机采样（none 关闭 / mtp 内置 MTP 1..3 / dmtp Qwen4 DMTP 1..7 / draft 外置草稿或同架构外部 MTP GGUF）
        if is_qwen4 && resolved_spec_mode == "draft" && !supports_external_mtp_gguf {
            return Err(
                "当前 KVMem PolyStrata 版本暂不支持 Qwen4 外置 MTP GGUF 覆盖（需升级至 v0.20.poly2 及以上）；请升级引擎或改选「内置 MTP / DMTP」"
                    .into(),
            );
        }
        if resolved_spec_mode == "dmtp" {
            if !supports_dmtp {
                return Err(
                    "当前 KVMem PolyStrata 版本暂不支持 DMTP 投机解码（需升级至 v0.20.poly2 及以上）；请升级引擎或改选「内置 MTP」"
                        .into(),
                );
            }
            if concurrency > 1 {
                return Err(
                    "DMTP 投机解码仅支持单并发模式，请将预设中的「并发槽位」调整为 1 后重试".into(),
                );
            }
        }
        let spec_enabled = resolved_spec_mode == "mtp"
            || resolved_spec_mode == "dmtp"
            || resolved_spec_mode == "draft";
        let mtp_drafts = resolve_kvmem_poly_drafts(
            resolved_spec_mode,
            profile.draft_tokens,
            profile.spec_draft_n_max,
            supports_dmtp,
        );
        if !has_wrapper_arg("--mtp-drafts") {
            cmd.arg("--mtp-drafts").arg(mtp_drafts.to_string());
        }
        if resolved_spec_mode == "dmtp" {
            if !has_wrapper_arg("--draft-method") {
                cmd.arg("--draft-method").arg("dmtp");
            }
            if !has_wrapper_arg("--dmtp-dir") {
                let dmtp_raw = profile
                    .dmtp_dir
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .unwrap_or("auto");
                if dmtp_raw.eq_ignore_ascii_case("auto") {
                    cmd.arg("--dmtp-dir").arg("auto");
                } else {
                    ensure_ascii_path("DMTP 草稿权重目录", dmtp_raw)?;
                    let dmtp_path = std::path::Path::new(dmtp_raw);
                    if !dmtp_path.is_dir() || !dmtp_path.join("config.json").is_file() {
                        return Err(format!(
                            "DMTP 权重目录无效（缺少 config.json）：{dmtp_raw}"
                        ));
                    }
                    let has_safetensors = dmtp_path.join("model.safetensors").is_file()
                        || std::fs::read_dir(dmtp_path)
                            .ok()
                            .into_iter()
                            .flatten()
                            .flatten()
                            .any(|e| {
                                let p = e.path();
                                p.is_file()
                                    && p.extension()
                                        .and_then(|ext| ext.to_str())
                                        .map(|ext| ext.eq_ignore_ascii_case("safetensors"))
                                        .unwrap_or(false)
                            });
                    if !has_safetensors {
                        return Err(format!(
                            "DMTP 权重目录缺少 .safetensors 权重文件：{dmtp_raw}"
                        ));
                    }
                    cmd.arg("--dmtp-dir").arg(dmtp_raw);
                }
            }
            if !has_wrapper_arg("--dmtp-weights") {
                if let Some(raw_w) = profile.dmtp_weights.as_deref().map(str::trim) {
                    let w = raw_w.to_ascii_lowercase();
                    if matches!(w.as_str(), "nvfp4" | "q8" | "bf16") {
                        cmd.arg("--dmtp-weights").arg(w);
                    }
                }
            }
            if !has_wrapper_arg("--dmtp-full-window") {
                if let Some(raw_fw) = profile
                    .dmtp_full_window
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    let fw = raw_fw.to_ascii_lowercase();
                    if fw == "auto" || fw.chars().all(|c| c.is_ascii_digit()) {
                        cmd.arg("--dmtp-full-window").arg(fw);
                    }
                }
            }
        }
        if resolved_spec_mode == "draft" {
            if let Some(draft) = mtp_draft_path {
                if !has_wrapper_arg("--draft-model") {
                    cmd.arg("--draft-model").arg(draft);
                }
            }
        }
        if spec_enabled && mtp_drafts > 0 {
            if profile.draft_screen == Some(true)
                && supports_draft_screen
                && !has_wrapper_arg("--draft-screen")
            {
                cmd.arg("--draft-screen");
            }
            if profile.leviathan == Some(true)
                && supports_leviathan
                && !has_wrapper_arg("--leviathan")
            {
                cmd.arg("--leviathan");
            }
        }

        // 7. 深度思考控制（遵循 server.py 互斥规则：thinking-mode=off 时不传非 none 的 reasoning-effort）
        let reasoning_mode = profile.reasoning.trim().to_ascii_lowercase();
        let is_thinking_off = reasoning_mode == "off" || reasoning_mode == "force-off" || reasoning_mode == "none";
        let is_thinking_on = reasoning_mode == "on" || reasoning_mode == "force-on";
        if !has_wrapper_arg("--thinking-mode") {
            let mode_val = if is_thinking_off {
                "off"
            } else if is_thinking_on {
                "on"
            } else {
                "default"
            };
            cmd.arg("--thinking-mode").arg(mode_val);
        }
        if !is_thinking_off {
            if !has_wrapper_arg("--reasoning-effort") {
                let eff = profile.reasoning_effort.trim().to_ascii_lowercase();
                let valid = match eff.as_str() {
                    "minimal" | "low" | "medium" | "high" | "xhigh" | "max" => Some(eff.as_str()),
                    "none" if !is_thinking_on => Some("none"),
                    _ => None,
                };
                if let Some(v) = valid {
                    cmd.arg("--reasoning-effort").arg(v);
                }
            }
            if let Some(budget) = profile.reasoning_budget {
                if budget >= 0 && !has_wrapper_arg("--thinking-budget") {
                    cmd.arg("--thinking-budget").arg(budget.to_string());
                }
            }
            if !has_wrapper_arg("--preserve-thinking") && !has_wrapper_arg("--no-preserve-thinking") {
                if profile.preserve_thinking.unwrap_or(true) {
                    cmd.arg("--preserve-thinking");
                } else {
                    cmd.arg("--no-preserve-thinking");
                }
            }
            if supports_reasoning_close_retry
                && !has_wrapper_arg("--reasoning-close-retry")
                && !has_wrapper_arg("--no-reasoning-close-retry")
            {
                if profile.reasoning_close_retry == Some(false) {
                    cmd.arg("--no-reasoning-close-retry");
                }
            }
        }

        // 8. 自定义 Jinja 对话模板
        if let Some(ref tpl) = profile.chat_template_path {
            let p = tpl.trim();
            if !p.is_empty() && !has_wrapper_arg("--chat-template-file") {
                cmd.arg("--chat-template-file").arg(p);
            }
        }

        // 9. 多模态视觉（mmproj + strata-vision / strata-vision-hip；v0.20.poly1 新增 NVIDIA 单卡 GPU Overlay）
        if let Some(mmproj) = mmproj_path {
            if !has_wrapper_arg("--mmproj") {
                let raw_residency = profile.vision_residency.as_deref().map(str::trim).unwrap_or("");
                let vision_residency = if profile.no_mmproj_offload
                    || profile.vision_cpu.unwrap_or(false)
                    || raw_residency.eq_ignore_ascii_case("cpu")
                {
                    "cpu"
                } else if raw_residency.eq_ignore_ascii_case("overlay") {
                    "overlay"
                } else {
                    "resident"
                };
                if vision_residency == "overlay" {
                    if is_hip {
                        return Err(
                            "PolyStrata AMD HIP 版暂不支持 GPU Overlay 视觉（按需加载与自动卸载），请将视觉放置位置改选为 CPU 或 GPU 常驻"
                                .into(),
                        );
                    }
                    if !supports_vision_elastic {
                        return Err(
                            "当前 KVMem PolyStrata 版本暂不支持 GPU Overlay 视觉（需升级至 v0.20.poly1 及以上），请升级引擎或改用 GPU 常驻 / CPU 模式"
                                .into(),
                        );
                    }
                }
                let vision_device = if vision_residency == "cpu" { "cpu" } else { "gpu" };
                let vision_worker = if is_hip && vision_device == "gpu" {
                    let hip_vis = worker_dir.join("strata-vision-hip.exe");
                    if hip_vis.is_file() { hip_vis } else { worker_dir.join("strata-vision.exe") }
                } else {
                    worker_dir.join("strata-vision.exe")
                };
                if !vision_worker.is_file() {
                    return Err(format!(
                        "已配置视觉模型（mmproj），但未在 PolyStrata 目录找到视觉编码器：{}",
                        vision_worker.display()
                    ));
                }
                cmd.arg("--vision-worker").arg(&vision_worker)
                    .arg("--mmproj").arg(mmproj)
                    .arg("--vision-device").arg(vision_device);
                if vision_residency == "overlay" && !has_wrapper_arg("--vision-elastic") {
                    cmd.arg("--vision-elastic");
                }
                if supports_vision_idle
                    && (vision_residency == "overlay" || vision_residency == "cpu")
                    && !has_wrapper_arg("--vision-idle-s")
                {
                    if let Some(idle_s) = profile.vision_idle_seconds.filter(|&s| s > 0) {
                        cmd.arg("--vision-idle-s").arg(idle_s.to_string());
                    }
                }
                if let Some(max_tokens) = profile.vision_max_merged {
                    if max_tokens > 0 && !has_wrapper_arg("--vision-tokens") {
                        cmd.arg("--vision-tokens").arg(max_tokens.clamp(1, 16384).to_string());
                    }
                }
            }
        }

        // 10. 用户附加参数与原生 worker 性能调优（wrapper 参数在前，`--` 后接原生 strata-poly 参数）
        if !sanitized_wrapper_extra.is_empty() {
            cmd.args(&sanitized_wrapper_extra);
        }
        let mut final_worker_args: Vec<String> = worker_extra.to_vec();
        let is_gemma4 = model.architecture.to_ascii_lowercase().contains("gemma");

        // CPU 卸载专家计算线程数（未指定时交由 strata-poly 默认 70% 核心）
        if !has_worker_arg("--threads") && profile.threads > 0 {
            final_worker_args.push("--threads".into());
            final_worker_args.push(profile.threads.to_string());
        }
        // 内存专家池上限（默认 -1 走 mmap 直读最快且零额外常驻内存，仅在用户显式配置时覆盖）
        if !has_worker_arg("--ram-experts-mib") {
            if let Some(ram_experts) = profile.ram_experts_mib {
                if ram_experts != -1 {
                    final_worker_args.push("--ram-experts-mib".into());
                    final_worker_args.push(ram_experts.to_string());
                }
            }
        }
        // 自动托管按模型持久化的专家热度配置（--expert-profile），冷启动即预加载热点专家到显存
        if !has_worker_arg("--expert-profile") {
            let resolved_ep = if let Some(custom) = profile
                .expert_profile_path
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                ensure_ascii_path("专家热度文件路径", custom)?;
                Some(custom.to_string())
            } else {
                use std::collections::hash_map::DefaultHasher;
                use std::hash::{Hash, Hasher};
                let mut hasher = DefaultHasher::new();
                model_path.to_ascii_lowercase().hash(&mut hasher);
                let model_hash = format!("{:016x}", hasher.finish());
                let app_dir_opt = app.path().app_data_dir().ok();
                let ep_base = match app_dir_opt {
                    Some(ref d) if d.to_string_lossy().is_ascii() => d.join("polystrata_expert_profiles"),
                    _ => poly_root.join(".cookllm_expert_profiles"),
                };
                let ep_dir = ep_base.join(&model_hash);
                if std::fs::create_dir_all(&ep_dir).is_ok() {
                    Some(ep_dir.join("expert-profile.txt").to_string_lossy().to_string())
                } else {
                    None
                }
            };
            if let Some(ep) = resolved_ep {
                final_worker_args.push("--expert-profile".into());
                final_worker_args.push(ep);
            }
        }
        // 专家调度加速（显著提升 35B MoE 跨显存卸载时的 Decode TPS；Gemma 4 引擎不支持 --cache-bias，自动跳过）
        if !is_gemma4 && !has_worker_arg("--cache-bias") {
            if let Some(bias) = profile.poly_cache_bias {
                if bias > 0.0 {
                    final_worker_args.push("--cache-bias".into());
                    final_worker_args.push(bias.to_string());
                }
            }
        }
        if !has_worker_arg("--tail-skip") {
            if let Some(skip) = profile.poly_tail_skip {
                if skip > 0 {
                    final_worker_args.push("--tail-skip".into());
                    final_worker_args.push(skip.to_string());
                }
            }
        }
        if !has_worker_arg("--defer-rank") {
            if let Some(rank) = profile.poly_defer_rank {
                if rank >= 0 {
                    final_worker_args.push("--defer-rank".into());
                    final_worker_args.push(rank.to_string());
                }
            }
        }
        // Windows CUDA 默认启用官方弹性专家显存借用（v0.20.poly2+ 使用自适应 auto，旧版回退 128 MiB）
        if !is_hip
            && resolved_spec_mode != "draft"
            && !has_worker_arg("--elastic-experts")
            && !has_worker_arg("--elastic-experts-headroom")
        {
            final_worker_args.push("--elastic-experts-headroom".into());
            if !has_worker_arg("--elastic-headroom-mib") {
                final_worker_args.push("--elastic-headroom-mib".into());
                final_worker_args.push(resolve_kvmem_poly_elastic_headroom(supports_dmtp).into());
            }
            if !has_worker_arg("--elastic-physical-reserve-mib") {
                final_worker_args.push("--elastic-physical-reserve-mib".into());
                final_worker_args.push("512".into());
            }
        }
        if let Some(ple) = ple_path {
            if !has_worker_arg("--ple-gguf") && !has_worker_arg("--shard") {
                let mut probe_lib_dirs: Vec<String> = Vec::new();
                let rocm_bin = rocm_dir.join("bin");
                if rocm_bin.is_dir() {
                    probe_lib_dirs.push(rocm_bin.to_string_lossy().to_string());
                }
                if !binary_supports_cli_flag(worker_path, Some(worker_dir), &probe_lib_dirs, "--ple-gguf") {
                    return Err(
                        "当前 PolyStrata 引擎版本暂不支持外置 PLE 参数（--ple-gguf）。请升级支持该参数的引擎版本，或在「关联分卷」中切换为「硬链接补全分卷」模式。"
                            .into(),
                    );
                }
                ensure_ascii_path("外置 PLE / N-gram 表路径", ple)?;
                final_worker_args.push("--ple-gguf".into());
                final_worker_args.push(ple.to_string());
            }
        }
        if !final_worker_args.is_empty() {
            cmd.arg("--").args(&final_worker_args);
        }

        cmd
    } else if engine_type == "polystrata" {
        // 原版 PolyStrata（simplexai-labs/PolyStrata）：动态生成 strata-config.json 并拉起 terminal/serve/server.py
        let worker_path = std::path::Path::new(&chosen_path);
        let worker_dir = worker_path
            .parent()
            .ok_or_else(|| format!("无法解析 PolyStrata Worker 所在目录：{chosen_path}"))?;
        let terminal_dir = find_polystrata_terminal_dir(worker_path).ok_or_else(|| {
            format!(
                "未在 PolyStrata 目录树中找到 serve/server.py（当前选择：{chosen_path}），请确认导入的是完整的 PolyStrata 目录"
            )
        })?;
        let serve_py = terminal_dir.join("serve").join("server.py");

        let python_candidates = if cfg!(windows) {
            vec![
                terminal_dir.join(".venv").join("Scripts").join("python.exe"),
                terminal_dir.join("runtime").join("python").join("python.exe"),
            ]
        } else {
            vec![
                terminal_dir.join(".venv").join("bin").join("python3"),
                terminal_dir.join(".venv").join("bin").join("python"),
            ]
        };
        let python_exe = python_candidates
            .into_iter()
            .find(|p| p.is_file())
            .ok_or_else(|| {
                format!(
                    "未找到原版 PolyStrata 虚拟环境 Python（期望位于 {}\\.venv），请先运行 PolyStrata 的 START-HERE 完成环境初始化",
                    terminal_dir.display()
                )
            })?;

        let app_dir = app
            .path()
            .app_data_dir()
            .map_err(|e| format!("无法获取应用数据目录：{e}"))?;

        // 1. 按模型路径哈希准备本地 Tokenizer 缓存（缺 vocab.json 时调用 strata_tokenizer.py 从 GGUF 自动导出）
        // 注意：strata_tokenizer.py --out <parent> 会在 <parent>/tokenizer/ 下写入 vocab.json
        use std::hash::{Hash, Hasher};
        let mut model_hasher = std::collections::hash_map::DefaultHasher::new();
        model_path.to_lowercase().hash(&mut model_hasher);
        let model_hash = format!("{:016x}", model_hasher.finish());
        let tok_parent = app_dir.join("polystrata_tokenizers").join(&model_hash);
        let tok_nested = tok_parent.join("tokenizer");
        if !tok_nested.join("vocab.json").is_file()
            && !tok_parent.join("vocab.json").is_file()
            && model_path.to_ascii_lowercase().ends_with(".gguf")
        {
            let tok_script = terminal_dir.join("tools").join("strata_tokenizer.py");
            if tok_script.is_file() {
                let _ = std::fs::create_dir_all(&tok_parent);
                let mut tok_cmd = Command::new(&python_exe);
                tok_cmd
                    .current_dir(&terminal_dir)
                    .arg(&tok_script)
                    .arg("--gguf").arg(&model_path)
                    .arg("--out").arg(&tok_parent);
                #[cfg(windows)]
                {
                    use std::os::windows::process::CommandExt;
                    tok_cmd.creation_flags(0x08000000);
                }
                let out = tok_cmd
                    .output()
                    .map_err(|e| format!("导出 PolyStrata Tokenizer 失败：{e}"))?;
                let has_vocab = tok_nested.join("vocab.json").is_file()
                    || tok_parent.join("vocab.json").is_file();
                if !out.status.success() || !has_vocab {
                    let stderr = String::from_utf8_lossy(&out.stderr);
                    let stdout = String::from_utf8_lossy(&out.stdout);
                    let detail = if !stderr.trim().is_empty() {
                        stderr.trim().to_string()
                    } else {
                        stdout.trim().to_string()
                    };
                    return Err(format!(
                        "从 GGUF 导出 PolyStrata Tokenizer 失败：{detail}"
                    ));
                }
            }
        }
        let tok_dir = if tok_nested.join("vocab.json").is_file() {
            tok_nested
        } else {
            tok_parent
        };

        // 2. 组装 worker_args（传递给 strata-poly.exe），提前收集动态库目录供 CLI 探测与 config.json 共用
        let lib_dirs = collect_polystrata_lib_dirs(&terminal_dir, worker_dir);
        let is_hip = worker_dir.join("rocm").join("bin").join("amdhip64_7.dll").is_file()
            || worker_dir.join("amdhip64_7.dll").is_file();
        // 延迟单次执行 `strata-poly --help` 探测新特性支持，避免旧版引擎因不识别参数启动崩溃
        let mut cached_poly_help: Option<Option<String>> = None;
        let mut poly_supports = |flag: &str| -> bool {
            let help_ref = cached_poly_help
                .get_or_insert_with(|| read_binary_help_output(worker_path, Some(worker_dir), &lib_dirs));
            match help_ref {
                Some(text) => text.contains(flag),
                None => true,
            }
        };
        let is_basinkv = profile.poly_kv_offload.as_deref().map(str::trim) == Some("basinkv")
            || has_extra_arg("--basinkv")
            || has_extra_arg("--kv-sparse");
        let mut worker_args: Vec<String> = vec![
            "--model".into(),
            model_path.clone(),
            "--max-context".into(),
            profile.context_size.to_string(),
        ];
        if let Some(ple) = ple_path {
            if !has_extra_arg("--ple-gguf") && !has_extra_arg("--shard") {
                if !poly_supports("--ple-gguf") {
                    return Err(
                        "当前 PolyStrata 引擎版本暂不支持外置 PLE 参数（--ple-gguf）。请升级支持该参数的引擎版本，或在「关联分卷」中切换为「硬链接补全分卷」模式。"
                            .into(),
                    );
                }
                worker_args.push("--ple-gguf".into());
                worker_args.push(ple.to_string());
            }
        }
        // BasinKV 自带 FP16 显存热窗 + 量化主机层，与 --kv 互斥，开启时必须省略 --kv
        if !is_basinkv && !has_extra_arg("--kv") {
            let raw_kv = profile
                .kv_dtype
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or(profile.cache_type_k.as_str())
                .to_ascii_lowercase();
            let kv_val = match raw_kv.as_str() {
                "f16" | "fp16" => "fp16",
                "q8_0" => "q8_0",
                "q4_0" => "q4_0",
                "nvfp4" | "fp4" => "nvfp4",
                "fp8" => "fp8",
                "int8" => "int8",
                "int8k" => "int8k",
                _ => "q8_0",
            };
            if kv_val == "nvfp4" {
                if is_hip {
                    return Err(
                        "原版 PolyStrata 的 --kv nvfp4 目前仅支持 NVIDIA CUDA，AMD HIP 显卡请改用 q8_0 / q4_0 / int8 / fp16。"
                            .into(),
                    );
                }
                if !poly_supports("nvfp4") {
                    return Err(
                        "当前 PolyStrata 引擎版本暂不支持 --kv nvfp4（需 v0.2.20-poly.12 及以上）。请在引擎管理中升级 PolyStrata，或将 KV 缓存格式改回 q8_0。"
                            .into(),
                    );
                }
            }
            worker_args.push("--kv".into());
            worker_args.push(kv_val.into());
        }
        if !has_extra_arg("--prompt-batch") {
            let prefill = profile.prefill_chunk.unwrap_or(profile.batch_size);
            if prefill > 0 {
                worker_args.push("--prompt-batch".into());
                worker_args.push(prefill.to_string());
            }
        }
        if !has_extra_arg("--threads") && profile.threads > 0 {
            worker_args.push("--threads".into());
            worker_args.push(profile.threads.to_string());
        }
        if !has_extra_arg("--conversation-cache-mib") {
            worker_args.push("--conversation-cache-mib".into());
            worker_args.push("auto".into());
        }
        if !has_extra_arg("--vram-reserve-mib") {
            let vram_reserve = profile.vram_reserve_mib.unwrap_or(768);
            worker_args.push("--vram-reserve-mib".into());
            worker_args.push(vram_reserve.to_string());
        }
        if !has_extra_arg("--ram-experts-mib") {
            let ram_experts = profile.ram_experts_mib.unwrap_or(-1);
            worker_args.push("--ram-experts-mib".into());
            worker_args.push(ram_experts.to_string());
        }
        if !has_extra_arg("--expert-profile") {
            let resolved_ep = profile
                .expert_profile_path
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .or_else(|| find_existing_polystrata_expert_profile(&terminal_dir, &model_path))
                .unwrap_or_else(|| {
                    let ep_dir = app_dir.join("polystrata_expert_profiles").join(&model_hash);
                    let _ = std::fs::create_dir_all(&ep_dir);
                    ep_dir.join("expert-profile.txt").to_string_lossy().to_string()
                });
            worker_args.push("--expert-profile".into());
            worker_args.push(resolved_ep);
        }
        if !has_extra_arg("--cache-bias") {
            if let Some(bias) = profile.poly_cache_bias {
                if bias > 0.0 {
                    worker_args.push("--cache-bias".into());
                    worker_args.push(bias.to_string());
                }
            }
        }
        if !has_extra_arg("--tail-skip") {
            if let Some(skip) = profile.poly_tail_skip {
                if skip > 0 {
                    worker_args.push("--tail-skip".into());
                    worker_args.push(skip.to_string());
                }
            }
        }
        if !has_extra_arg("--defer-rank") {
            if let Some(rank) = profile.poly_defer_rank {
                if rank >= 0 {
                    worker_args.push("--defer-rank".into());
                    worker_args.push(rank.to_string());
                }
            }
        }
        // 长历史 KV 卸载至系统内存（默认 off 全放显存；resident 流式卸载 --kv-resident；basinkv 稀疏卸载 --basinkv）
        if !has_extra_arg("--kv-resident") && !has_extra_arg("--basinkv") && !has_extra_arg("--kv-sparse") {
            match profile.poly_kv_offload.as_deref().map(str::trim).unwrap_or("off") {
                "resident" => {
                    let keep = profile.poly_kv_resident.unwrap_or(16384).max(256);
                    worker_args.push("--kv-resident".into());
                    worker_args.push(keep.to_string());
                }
                "basinkv" => {
                    worker_args.push("--basinkv".into());
                    if !has_extra_arg("--basinkv-resident") {
                        let raw = profile.poly_kv_resident.unwrap_or(2048);
                        let aligned = ((raw / 256) * 256).max(256);
                        worker_args.push("--basinkv-resident".into());
                        worker_args.push(aligned.to_string());
                    }
                }
                _ => {}
            }
        }
        // 投机采样：none 关闭（--no-draft）；mtp 内置 MTP；dflash 原生 DFlash2（--dflash2）；
        // dmtp 级联 DMTP（--dmtp + 可选权重格式/窗口上限）；draft 外置草稿（--draft-model）
        // 启用时支持 --window（默认 8）与 --lookup（N-gram 匹配，默认 3，0 关闭）
        let poly_spec_active = matches!(resolved_spec_mode, "mtp" | "dflash" | "dmtp" | "draft");
        if poly_spec_active {
            if let Some(win) = profile.draft_tokens {
                if win >= 1 && !has_extra_arg("--window") {
                    worker_args.push("--window".into());
                    worker_args.push(win.clamp(1, 32).to_string());
                }
            }
            if let Some(lookup) = profile.ngram_draft_tokens {
                if !has_extra_arg("--lookup") {
                    worker_args.push("--lookup".into());
                    worker_args.push(lookup.min(32).to_string());
                }
            }
            match resolved_spec_mode {
                "dflash" => {
                    if let Some(draft) = mtp_draft_path {
                        if !has_extra_arg("--dflash2") && !has_extra_arg("--draft-model") {
                            let flag = if poly_supports("--dflash2") { "--dflash2" } else { "--draft-model" };
                            worker_args.push(flag.into());
                            worker_args.push(draft.to_string());
                        }
                    }
                }
                "dmtp" => {
                    if !has_extra_arg("--dmtp") {
                        if !poly_supports("--dmtp") {
                            return Err(
                                "当前 PolyStrata 引擎版本暂不支持原生 DMTP（--dmtp，需 v0.2.20-poly.13 及以上）。请在引擎管理中升级 PolyStrata，或切换回内置 MTP / DFlash 2。"
                                    .into(),
                            );
                        }
                        let raw_dmtp = profile.dmtp_dir.as_deref().map(str::trim).unwrap_or("");
                        let resolved_dmtp = if raw_dmtp.is_empty() || raw_dmtp.eq_ignore_ascii_case("auto") {
                            find_polystrata_dmtp_dir(&model_path, &terminal_dir).ok_or_else(|| {
                                "已启用原生 DMTP 投机解码（--dmtp），未在模型同级目录自动找到 DMTP 权重目录，请手动选择包含 config.json 与 model.safetensors 的 DMTP 目录。"
                                    .to_string()
                            })?
                        } else {
                            let dp = std::path::Path::new(raw_dmtp);
                            if !dp.is_dir() {
                                return Err(format!("DMTP 权重目录不存在：{raw_dmtp}"));
                            }
                            raw_dmtp.to_string()
                        };
                        worker_args.push("--dmtp".into());
                        worker_args.push(resolved_dmtp);
                    }
                    if !has_extra_arg("--dmtp-weights") {
                        if let Some(w) = profile
                            .dmtp_weights
                            .as_deref()
                            .map(str::trim)
                            .filter(|s| matches!(*s, "nvfp4" | "q8" | "bf16"))
                        {
                            if poly_supports("--dmtp-weights") {
                                worker_args.push("--dmtp-weights".into());
                                worker_args.push(w.into());
                            }
                        }
                    }
                    if !has_extra_arg("--dmtp-full-window") {
                        if let Some(fw) = profile
                            .dmtp_full_window
                            .as_deref()
                            .map(str::trim)
                            .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("auto"))
                        {
                            if poly_supports("--dmtp-full-window") {
                                worker_args.push("--dmtp-full-window".into());
                                worker_args.push(fw.into());
                            }
                        }
                    }
                }
                "draft" => {
                    if let Some(draft) = mtp_draft_path {
                        if !has_extra_arg("--draft-model") && !has_extra_arg("--dflash2") {
                            worker_args.push("--draft-model".into());
                            worker_args.push(draft.to_string());
                        }
                    }
                }
                _ => {}
            }

            // Qwen4 106K 中英草稿词表（--draft-vocab-file）与 4-bit 草稿头（--draft-head-q4）：适用于 MTP 与 DFlash2
            if matches!(resolved_spec_mode, "mtp" | "dflash") {
                if !has_extra_arg("--draft-vocab-file") && !has_extra_arg("--draft-vocab") {
                    if let Some(vocab_path) = resolve_polystrata_draft_vocab_file(
                        &terminal_dir,
                        profile.poly_draft_vocab.as_deref(),
                    )? {
                        if poly_supports("--draft-vocab-file") {
                            worker_args.push("--draft-vocab-file".into());
                            worker_args.push(vocab_path);
                        }
                    }
                }
                if profile.poly_draft_head_q4 == Some(true)
                    && profile.draft_screen != Some(true)
                    && !has_extra_arg("--draft-head-q4")
                    && !has_extra_arg("--draft-screen")
                    && poly_supports("--draft-head-q4")
                {
                    worker_args.push("--draft-head-q4".into());
                }
            }
            if profile.draft_screen == Some(true)
                && !has_extra_arg("--draft-screen")
                && poly_supports("--draft-screen")
            {
                worker_args.push("--draft-screen".into());
            }
            if profile.leviathan == Some(true)
                && !has_extra_arg("--leviathan")
                && poly_supports("--leviathan")
            {
                worker_args.push("--leviathan".into());
            }
        } else if !has_extra_arg("--no-draft") {
            worker_args.push("--no-draft".into());
        }
        if !extra_tokens.is_empty() {
            worker_args.extend(extra_tokens.iter().cloned());
        }

        // 3. 写入临时 strata-config.json
        let gpu_index = profile.device_index.unwrap_or(0);

        let configs_dir = app_dir.join("polystrata_configs");
        let _ = std::fs::create_dir_all(&configs_dir);
        let config_path = configs_dir.join(format!("launch_{model_hash}.json"));
        let logs_dir = app_dir.join("engine_logs");
        let _ = std::fs::create_dir_all(&logs_dir);
        let poly_log_path = logs_dir.join(format!("polystrata_{model_hash}.log"));

        let mut cfg_json = serde_json::json!({
            "exe": chosen_path,
            "args": worker_args,
            "cwd": terminal_dir.to_string_lossy().to_string(),
            "tokenizer": tok_dir.to_string_lossy().to_string(),
            "model_name": model_display_name,
            "display_name": model_display_name,
            "log": poly_log_path.to_string_lossy().to_string(),
            "lib_dirs": lib_dirs,
            "port": profile.port,
            "gpu": gpu_index,
            "backend": if is_hip { "hip" } else { "cuda" },
            "answer_room": false
        });
        let arch_hint = format!("{} {}", model.architecture, model_path).to_ascii_lowercase();
        if arch_hint.contains("qwen4") {
            cfg_json["arch"] = serde_json::json!("qwen4exp");
        }

        // 4. 服务端默认推理配置（客户端未显式传参时生效；客户端请求优先级更高）
        let reasoning_mode = profile.reasoning.trim().to_ascii_lowercase();
        let is_thinking_off = reasoning_mode == "off" || reasoning_mode == "force-off" || reasoning_mode == "none";
        if is_thinking_off {
            cfg_json["reasoning_effort"] = serde_json::json!("none");
        } else {
            let eff = profile.reasoning_effort.trim().to_ascii_lowercase();
            match eff.as_str() {
                "minimal" | "low" | "medium" | "high" | "xhigh" | "max" => {
                    cfg_json["reasoning_effort"] = serde_json::json!(eff);
                }
                _ => {}
            }
            if let Some(budget) = profile.reasoning_budget {
                if budget > 0 {
                    cfg_json["reasoning_budget_tokens"] = serde_json::json!(budget);
                }
            }
            if let Some(preserve) = profile.preserve_thinking {
                cfg_json["preserve_thinking"] = serde_json::json!(preserve);
            }
        }

        // 5. 服务端默认采样配置（config.sampling 区块；客户端未显式传参时生效，客户端请求优先级更高）
        let mut sampling_obj = serde_json::Map::new();
        if profile.temperature.is_finite() && profile.temperature >= 0.0 {
            sampling_obj.insert("temperature".into(), serde_json::json!(profile.temperature));
        }
        if profile.top_p.is_finite() && profile.top_p > 0.0 && profile.top_p <= 1.0 {
            sampling_obj.insert("top_p".into(), serde_json::json!(profile.top_p));
        }
        if profile.min_p.is_finite() && profile.min_p >= 0.0 && profile.min_p <= 1.0 {
            sampling_obj.insert("min_p".into(), serde_json::json!(profile.min_p));
        }
        if let Some(topk) = profile.top_k {
            sampling_obj.insert("top_k".into(), serde_json::json!(topk));
        }
        if let Some(seed) = profile.seed {
            if seed >= 0 {
                sampling_obj.insert("seed".into(), serde_json::json!(seed));
            }
        }
        if !sampling_obj.is_empty() {
            cfg_json["sampling"] = serde_json::Value::Object(sampling_obj);
        }

        if let Some(mmproj) = mmproj_path {
            let vision_cpu = profile.no_mmproj_offload
                || profile.vision_cpu.unwrap_or(false)
                || profile.vision_residency.as_deref().map(|s| s.trim().eq_ignore_ascii_case("cpu")).unwrap_or(false);
            let vision_worker = if is_hip && !vision_cpu {
                let hip_vis = worker_dir.join("strata-vision-hip.exe");
                if hip_vis.is_file() { hip_vis } else { worker_dir.join("strata-vision.exe") }
            } else {
                worker_dir.join("strata-vision.exe")
            };
            if !vision_worker.is_file() {
                return Err(format!(
                    "已配置视觉模型（mmproj），但未在 PolyStrata 目录找到视觉编码器：{}",
                    vision_worker.display()
                ));
            }
            let serve_py_text = std::fs::read_to_string(&serve_py).unwrap_or_default();
            let supports_elastic_vision =
                serve_py_text.contains("elastic_idle_s") || serve_py_text.contains("vram_elastic");
            let (vision_json, enable_vram_elastic) = build_polystrata_vision_config(
                &vision_worker.to_string_lossy(),
                mmproj,
                &model_path,
                profile.vision_residency.as_deref(),
                profile.no_mmproj_offload,
                profile.vision_cpu,
                profile.vision_max_merged,
                profile.vision_idle_seconds,
                is_hip,
                supports_elastic_vision,
                profile.parallel,
            );
            cfg_json["vision"] = vision_json;
            if enable_vram_elastic {
                cfg_json["vram_elastic"] = serde_json::json!(true);
            }
        }

        let serialized = serde_json::to_string_pretty(&cfg_json)
            .map_err(|e| format!("序列化 PolyStrata 启动配置失败：{e}"))?;
        std::fs::write(&config_path, serialized)
            .map_err(|e| format!("写入 PolyStrata 启动配置失败：{e}"))?;

        let mut cmd = Command::new(&python_exe);
        cmd.current_dir(&terminal_dir);
        cmd.env("PYTHONUNBUFFERED", "1");
        cmd.env("PYTHONUTF8", "1");
        cmd.env("STRATA_REQUEST_LINES", "1");
        if let Some(ref key) = effective_api_key {
            cmd.env("STRATA_API_KEY", key);
        }
        cmd.arg(&serve_py)
            .arg("--engine").arg("strata")
            .arg("--config").arg(&config_path)
            .arg("--host").arg(&profile.host)
            .arg("--port").arg(profile.port.to_string())
            .arg("--gpu").arg(gpu_index.to_string());
        if profile.parallel > 1 {
            cmd.arg("--parallel").arg(profile.parallel.clamp(1, 8).to_string());
        }
        cmd
    } else {
        let mut cmd = Command::new(&chosen_path);
        // 自动将子进程工作目录（Cwd）切换到引擎根目录（如 E:\AI\ninfer-run），
        // 确保与 NInferManager 官方启动机制 100% 一致，使相对路径（如 config/...）与引擎模块平滑加载
        if let Some(engine_dir) = std::path::Path::new(&chosen_path).parent() {
            let working_dir = if (engine_type == "ninfer" || engine_type == "ninfer_kvmem")
                && engine_dir.parent().map(|p| p.join("config").is_dir()).unwrap_or(false)
            {
                engine_dir.parent().unwrap()
            } else {
                engine_dir
            };
            cmd.current_dir(working_dir);

            // 自动探测并注入 unified 包自带的 runtime/cuda 动态库目录至 PATH，
            // 解决 CUDA 13/12 等外部 cuBLAS 依赖 (如 cublas64_13.dll、cublasLt64_13.dll) 缺失导致的弹窗与退出
            let mut current_ancestor = Some(engine_dir);
            let mut found_cuda_dir = None;
            for _ in 0..4 {
                if let Some(dir) = current_ancestor {
                    let cand = dir.join("runtime").join("cuda");
                    if cand.is_dir() {
                        found_cuda_dir = Some(cand);
                        break;
                    }
                    current_ancestor = dir.parent();
                } else {
                    break;
                }
            }
            if let Some(cuda_dir) = found_cuda_dir {
                let current_path = std::env::var_os("PATH").unwrap_or_default();
                let mut new_path = cuda_dir.into_os_string();
                #[cfg(windows)]
                new_path.push(";");
                #[cfg(not(windows))]
                new_path.push(":");
                new_path.push(&current_path);
                cmd.env("PATH", new_path);
            }
        }
        cmd
    };

    if engine_type == "polystrata" || engine_type == "polystrata_kvmem" || engine_type == "basalt" {
        // PolyStrata / KVMem PolyStrata / Basalt 参数已在上方构造完毕
    } else if engine_type == "ninfer" || engine_type == "ninfer_kvmem" {
        // 0. 注入官方关键环境变量：跳过 Qwen 非必需的 Prefill 网格强制重排
        command.env("NINFER_PREFILL_ALIGN", "0");

        // 1. 模型路径：必须作为首个位置参数，绝对不能加 -m
        command.arg(&model_path);

        // 1.5 对外 API 模型名：重命名优先；用户 extra_args 显式传 --model-id 时不覆盖
        if !has_extra_arg("--model-id") {
            command.arg("--model-id").arg(&model_display_name);
        }

        // 2. 基础网络监听与鉴权
        command
            .arg("--host").arg(&profile.host)
            .arg("--port").arg(profile.port.to_string())
            .arg("--cors");

        if let Some(ref key) = profile.api_key {
            let trimmed = key.trim();
            if !trimmed.is_empty() && !has_extra_arg("--api-key") {
                command.arg("--api-key").arg(trimmed);
            }
        }

        // 3. 上下文与槽位
        command
            .arg("--max-context").arg(profile.context_size.to_string())
            .arg("--max-concurrency").arg(profile.parallel.clamp(1, 8).to_string());

        // 3.5 默认输出上限 (--default-max-tokens)：
        // - 标准 NInfer (engine_type == "ninfer")：官方服务端硬编码缺省为 8192；若用户配置 0 (不设限) 或未设置，
        //   必须显式传 `--default-max-tokens 0` 才能生效为「生成直到上下文耗尽」，否则长思考/长输出会在 8192 token 处被截断报 output limit 并显示 Reasoning Cancelled。
        // - NInfer-KVMem (engine_type == "ninfer_kvmem")：要求参数必须为正数 (若传 0 会报 “--default-max-tokens must be positive”)，
        //   且 KVMem 服务端在缺省不传时会自动采用全局最大可用配额；因此 KVMem 仅当 tokens > 0 时才传递。
        if !has_extra_arg("--default-max-tokens") {
            let tokens = profile.default_max_tokens.unwrap_or(0);
            if engine_type == "ninfer" {
                command.arg("--default-max-tokens").arg(tokens.to_string());
            } else if tokens > 0 {
                command.arg("--default-max-tokens").arg(tokens.to_string());
            }
        }

        // 4. 预填充分块
        let prefill_chunk = profile.prefill_chunk.unwrap_or_else(|| {
            let b = profile.batch_size;
            if b > 0 && b % 128 == 0 { b } else { 256 }
        });
        command.arg("--prefill-chunk").arg(prefill_chunk.to_string());

        // 5. 快速预填充核函数（默认关闭）
        if profile.fast_prefill_kernel.unwrap_or(false) && !has_extra_arg("--fast-prefill-kernel") {
            command.arg("--fast-prefill-kernel");
        }

        // 5.5 GDN 循环状态 FP16（Swift / Qwen3.8 等 GDN 架构模型默认开启，大幅降低 Decode 显存读写带宽）
        if profile.gdn_state_fp16.unwrap_or(true) && !has_extra_arg("--gdn-state-fp16") {
            command.arg("--gdn-state-fp16");
        }

        // 5.6 混合前缀缓存优化与快照槽位（--use-alt-prefix-caching）
        // 注意：ninfer-kvmem-server 引擎独占接管会话历史缓存（exclusive ownership of history caching），
        // 传递 --use-alt-prefix-caching 或 --device-snapshot-slots 会与 KVMem 专属分层调度器冲突并导致拒启，
        // 因此前缀缓存与快照槽位仅在标准 ninfer 引擎下传递。
        if engine_type == "ninfer" {
            if profile.use_alt_prefix_caching.unwrap_or(true) && !has_extra_arg("--use-alt-prefix-caching") {
                command.arg("--use-alt-prefix-caching");
            }
            if let Some(slots) = profile.device_snapshot_slots {
                if slots > 0 && !has_extra_arg("--device-snapshot-slots") {
                    command.arg("--device-snapshot-slots").arg(slots.to_string());
                }
            }
        }

        // 6. KV 数据类型量化
        if !has_extra_arg("--kv-dtype") {
            let kv_dtype = profile.kv_dtype.as_deref().unwrap_or("k8v4").trim();
            if !kv_dtype.is_empty() {
                command.arg("--kv-dtype").arg(kv_dtype.to_lowercase());
            }
        }

        // 7. GPU 设备索引与硬件调优
        let device = profile.device_index.unwrap_or(0);
        command.arg("--device").arg(device.to_string());

        let device_profile = profile.device_profile.as_deref().unwrap_or("off");
        if !has_extra_arg("--device-profile") {
            command.arg("--device-profile").arg(device_profile);
        }

        // 7.2 设备 profile 文件路径 (--device-profile-path FILE)
        // 防踩踏隔离策略：若用户未显式传 --device-profile-path，且选择了 auto/calibrate 硬件标定，
        // 则按当前引擎执行程序的绝对路径计算隔离存储文件。
        // 同时自动发现官方 device-profiles.json 并智能同步/补全到隔离文件，按引擎架构匹配对应的 schema_version（标准 ninfer 为 1，KVMem 为 2），
        // 确保官方精心校准的 67 条 SM120/CUDA 优化内核路线（如 GDN 与 Attention 路由）100% 生效，启动即加载无需重标定。
        let is_kvmem = engine_type == "ninfer_kvmem";
        let target_schema: i64 = if is_kvmem { 2 } else { 1 };

        if let Some(ref path) = profile.device_profile_path {
            let p = path.trim();
            if !p.is_empty() && !has_extra_arg("--device-profile-path") {
                ensure_device_profile_schema(std::path::Path::new(p), target_schema);
                command.arg("--device-profile-path").arg(p);
            }
        } else if device_profile != "off" && !has_extra_arg("--device-profile-path") {
            if let Some(official_device_profile) = find_official_device_profile(&chosen_path, is_kvmem) {
                // 若发现官方自带或 NInferManager 配置的 device-profiles.json，直接以绝对路径传递，
                // 与 NInfer 官方启动机制 100% 一致，避免中间缓存同步脱节
                command.arg("--device-profile-path").arg(official_device_profile);
            } else if let Ok(app_dir) = app.path().app_data_dir() {
                use std::hash::{Hash, Hasher};
                let mut hasher = std::collections::hash_map::DefaultHasher::new();
                chosen_path.to_lowercase().hash(&mut hasher);
                let hash_hex = format!("{:016x}", hasher.finish());
                let profiles_dir = app_dir.join("device_profiles");
                let _ = std::fs::create_dir_all(&profiles_dir);
                let isolated_path = profiles_dir.join(format!("profile_{}.json", hash_hex));
                sync_official_device_profile_routes(&chosen_path, &isolated_path, target_schema);
                command.arg("--device-profile-path").arg(isolated_path);
            }
        }

        // 7.3 对话模板路径 (--chat-template FILE)
        if let Some(ref path) = profile.chat_template_path {
            let p = path.trim();
            if !p.is_empty() && !has_extra_arg("--chat-template") {
                command.arg("--chat-template").arg(p);
            }
        } else if !has_extra_arg("--chat-template") {
            if let Some(official_template) = find_official_chat_template(&chosen_path) {
                command.arg("--chat-template").arg(official_template);
            }
        }

        // 7.5 CUDA Graph 驱动状态预留显存（NInfer 官方模板 72 MiB；与 device-profile auto 配套）
        if let Some(allowance) = profile.cuda_graph_allowance_mib {
            if !has_extra_arg("--cuda-graph-allowance-mib") {
                command.arg("--cuda-graph-allowance-mib").arg(allowance.to_string());
            }
        }

        // 8. 显存策略
        // 注意：KVMem 引擎具有自身严格的显存分层与历史缓存接管（exclusive ownership of history caching），
        // 传递 --cuda-memory-policy 会破坏 KVMem 历史独占权并导致 ninfer-kvmem-server 启动报错拒绝服务。
        // 因此 --cuda-memory-policy 仅在标准 ninfer 引擎下生效。
        if engine_type == "ninfer" {
            if let Some(ref policy) = profile.cuda_memory_policy {
                if !policy.is_empty() && !has_extra_arg("--cuda-memory-policy") {
                    command.arg("--cuda-memory-policy").arg(policy);
                }
            }
        }

        // 9. 投机采样 (MTP / DFlash / DFlash2 / Draft)
        // KVMem 引擎默认开启投机采样，但后端算法与草稿宽度均可配置（--spec mtp|dflash|dflash2）。
        let mut need_spec = if engine_type == "ninfer_kvmem" {
            profile.spec_mtp.unwrap_or(true)
        } else {
            profile.spec_mtp.unwrap_or(profile.mtp)
        };

        if need_spec && !has_extra_arg("--spec") {
            let spec_mode = match profile.ninfer_spec_type.as_deref() {
                Some("dflash2") => "dflash2",
                Some("dflash") => "dflash",
                _ => "mtp",
            };
            // 若当前 .ninfer 文件未打包 mtp 组件，避免传递 --spec mtp 导致引擎启动直接报 missing component mtp 退出
            if spec_mode == "mtp" && crate::ninfer_has_component(&model_path, "mtp") == Some(false) {
                need_spec = false;
            } else {
                command.arg("--spec").arg(spec_mode);
                let default_tokens = if spec_mode == "dflash2" || spec_mode == "dflash" { 5 } else { 4 };
                let draft_tokens = profile.draft_tokens.unwrap_or_else(|| {
                    // spec_draft_n_max 是 llama.cpp 的草稿宽度，只在 MTP 下沿用兜底；DFlash 家族用自身默认
                    if spec_mode == "mtp" && profile.spec_draft_n_max > 0 { profile.spec_draft_n_max } else { default_tokens }
                }).clamp(1, 15);
                command.arg("--draft-tokens").arg(draft_tokens.to_string());

                let need_adaptive = profile.adaptive_mtp.unwrap_or(true);
                if need_adaptive && spec_mode == "mtp" && !has_extra_arg("--adaptive-mtp") {
                    command.arg("--adaptive-mtp");
                }

                // 0 表示关闭 ngram 复制草稿，必须原样传递；DFlash 不依赖 ngram 提速，默认关闭
                let default_ngram = if spec_mode == "mtp" { 31 } else { 0 };
                let mut ngram = profile.ngram_draft_tokens.unwrap_or(default_ngram);
                if ngram > 0 {
                    // DFlash 的复制轮在启动预热（CUDA Graph 捕获）时按 ngram 宽度建帧，
                    // 宽度小于草稿宽度会直接崩溃：neural proposal is outside its supported frame
                    if spec_mode != "mtp" {
                        ngram = ngram.max(draft_tokens);
                    }
                    if profile.parallel > 1 && ngram > 15 {
                        ngram = 15;
                    }
                }
                command.arg("--ngram-draft-tokens").arg(ngram.min(63).to_string());
                if !has_extra_arg("--ngram-min-match") {
                    command.arg("--ngram-min-match").arg("12");
                }
            }
        }
        if !need_spec && engine_type == "ninfer_kvmem" && !has_extra_arg("--spec") {
            // KVMem 检测到伴随权重或默认策略时会自动启用 MTP，显式 none 才能安全关闭投机采样并启动无 MTP 的模型
            command.arg("--spec").arg("none");
        }

        // 10. 深度思考
        let reasoning_mode = profile.reasoning.trim().to_lowercase();
        if reasoning_mode == "off" || reasoning_mode == "force-off" || reasoning_mode == "none" {
            if !has_extra_arg("--no-thinking") {
                command.arg("--no-thinking");
            }
        } else {
            if profile.preserve_thinking.unwrap_or(true) && !has_extra_arg("--preserve-thinking") {
                command.arg("--preserve-thinking");
            }
            let effort = profile.reasoning_effort.trim().to_lowercase();
            let valid_effort = match effort.as_str() {
                "xhigh" | "high" | "medium" | "low" | "minimal" | "none" => effort.as_str(),
                _ => "xhigh",
            };
            if !has_extra_arg("--default-reasoning-effort") {
                command.arg("--default-reasoning-effort").arg(valid_effort);
            }
        }

        // 11. 采样超参（温度 / Top-P / Min-P 来自预设；Top-K 与种子对齐 NInfer 官方模板）
        command
            .arg("--temperature").arg(profile.temperature.to_string())
            .arg("--top-p").arg(profile.top_p.to_string())
            .arg("--min-p").arg(profile.min_p.to_string());
        if let Some(topk) = profile.top_k {
            if topk > 0 && !has_extra_arg("--top-k") {
                command.arg("--top-k").arg(topk.to_string());
            }
        }
        if let Some(seed) = profile.seed {
            if seed >= 0 && !has_extra_arg("--seed") {
                command.arg("--seed").arg(seed.to_string());
            }
        }

        // 12. 引擎特有显存/KVMem 分层管理
        if engine_type == "ninfer_kvmem" {
            let budget = profile.kvmem_budget.unwrap_or(36864);
            let budget_aligned = (budget / 64) * 64;
            let gen_reserve = profile.kvmem_gen_reserve.unwrap_or(16384);
            let gen_reserve_aligned = (gen_reserve / 64) * 64;
            let host_mib = profile.kvmem_host_mib.unwrap_or(12288);
            let sessions = profile.kvmem_sessions.unwrap_or(1).clamp(1, 16);
            command
                .arg("--kvmem-budget").arg(budget_aligned.to_string())
                .arg("--kvmem-gen-reserve").arg(gen_reserve_aligned.to_string())
                .arg("--kvmem-host-mib").arg(host_mib.to_string())
                .arg("--kvmem-sessions").arg(sessions.to_string());

            // sink_tokens 与 recent_tokens 必须对齐 64，且 sink + recent <= budget
            let half_budget = (budget_aligned / 128) * 64;
            let default_keep = half_budget.min(5120).max(64);
            if !has_extra_arg("--kvmem-sink-tokens") {
                command.arg("--kvmem-sink-tokens").arg(default_keep.to_string());
            }
            if !has_extra_arg("--kvmem-recent-tokens") {
                command.arg("--kvmem-recent-tokens").arg(default_keep.to_string());
            }
        } else {
            let host_mib = profile.host_cache_mib.unwrap_or(6144);
            command.arg("--host-cache-mib").arg(host_mib.to_string());
            if let Some(cap) = profile.kv_capacity {
                if cap > 0 {
                    command.arg("--kv-capacity").arg(cap.to_string());
                }
            }
        }

        // 12.5 图片与视频 / 视觉多模态 (NInfer 原生视觉组件)
        let is_vision_cpu = profile.vision_cpu.unwrap_or(false)
            || profile.vision_residency.as_deref().map(|s| s.trim() == "cpu").unwrap_or(false)
            || has_extra_arg("--vision-cpu");

        let is_vision_enabled = profile.vision.unwrap_or(false)
            || is_vision_cpu
            || has_extra_arg("--vision");

        if is_vision_enabled && !has_extra_arg("--vision") {
            command.arg("--vision");
        }

        if is_vision_enabled {
            if is_vision_cpu {
                if !has_extra_arg("--vision-cpu") && !has_extra_arg("--vision-residency") {
                    command.arg("--vision-cpu");
                }
            } else if let Some(ref residency) = profile.vision_residency {
                let r = residency.trim();
                if !r.is_empty() && !has_extra_arg("--vision-residency") {
                    command.arg("--vision-residency").arg(r);
                }
            }

            if let Some(max_merged) = profile.vision_max_merged {
                if max_merged > 0 && !has_extra_arg("--vision-max-merged") {
                    command.arg("--vision-max-merged").arg(max_merged.to_string());
                }
            } else if is_vision_cpu && !has_extra_arg("--vision-max-merged") {
                command.arg("--vision-max-merged").arg("256");
            }

            if let Some(cache_mib) = profile.media_cache_mib {
                if !has_extra_arg("--media-cache-mib") {
                    command.arg("--media-cache-mib").arg(cache_mib.to_string());
                }
            }

            if let Some(live_mib) = profile.media_live_mib {
                if live_mib > 0 && !has_extra_arg("--media-live-mib") {
                    command.arg("--media-live-mib").arg(live_mib.to_string());
                }
            }

            if let Some(threads) = profile.media_preprocess_threads {
                if threads > 0 && !has_extra_arg("--media-preprocess-threads") {
                    command.arg("--media-preprocess-threads").arg(threads.to_string());
                }
            }
        }

        // 13. 用户自定义参数
        if !extra_tokens.is_empty() {
            command.args(&extra_tokens);
        }

        // 14. 结构化请求日志（--request-log-jsonl）：NInfer 官方监测平台同款数据源，
        // 全精度 timings / tokens / queue_wait 记录，与终端 stderr 文本日志相互独立。
        // 文件按引擎可执行路径哈希隔离，追加模式 + 64MiB 轮转（保留 4 份）。
        if !has_extra_arg("--request-log-jsonl") {
            if let Ok(app_dir) = app.path().app_data_dir() {
                use std::hash::{Hash, Hasher};
                let mut hasher = std::collections::hash_map::DefaultHasher::new();
                chosen_path.to_lowercase().hash(&mut hasher);
                let logs_dir = app_dir.join("engine_logs");
                if std::fs::create_dir_all(&logs_dir).is_ok() {
                    let log_path = logs_dir.join(format!("requests_{:016x}.jsonl", hasher.finish()));
                    command.arg("--request-log-jsonl").arg(&log_path);
                    if !has_extra_arg("--request-log-max-mib") {
                        command.arg("--request-log-max-mib").arg("64");
                    }
                    if !has_extra_arg("--request-log-keep") {
                        command.arg("--request-log-keep").arg("4");
                    }
                    // 追加模式：游标锚定到现有文件末尾，只增量读取本次引擎运行新写入的记录
                    let offset = std::fs::metadata(&log_path).map(|meta| meta.len()).unwrap_or(0);
                    ninfer_request_log_tail = Some(RequestLogTail { path: log_path, offset });
                }
            }
        }
    } else {
        // llama.cpp 分支参数拼接（100% 保持原有逻辑）
        command
            .arg("-m").arg(&model_path);
        if let Some(ple) = ple_path {
            if !has_extra_arg("--ple") && !has_extra_arg("--shard") {
                let exe_p = std::path::Path::new(&chosen_path);
                if !binary_supports_cli_flag(exe_p, exe_p.parent(), &[], "--ple") {
                    return Err(
                        "当前 llama.cpp 引擎版本暂不支持外置 PLE 参数（--ple）。请升级至最新 llama.cpp，或在「关联分卷」中改用「硬链接补全分卷」模式。"
                            .into(),
                    );
                }
                command.arg("--ple").arg(ple);
            }
        }
        // 对外 API 模型名（--alias）：重命名优先；用户 extra_args 显式传 -a/--alias 时不覆盖
        if !has_extra_arg("--alias") && !has_extra_arg("-a") {
            command.arg("--alias").arg(&model_display_name);
        }
        if let Some(mmproj) = mmproj_path {
            command.arg("--mmproj").arg(mmproj);
            if profile.no_mmproj_offload && !has_extra_arg("--no-mmproj-offload") {
                command.arg("--no-mmproj-offload");
            }
        }
        command
            .arg("--host").arg(&profile.host)
            .arg("--port").arg(profile.port.to_string())
            .arg("-ngl").arg(profile.gpu_layers.to_string())
            .arg("-c").arg(profile.context_size.to_string())
            .arg("-t").arg(profile.threads.to_string())
            .arg("-np").arg(profile.parallel.to_string())
            .arg("-b").arg(profile.batch_size.to_string())
            .arg("-ub").arg(profile.ubatch_size.to_string())
            .arg("--cache-type-k").arg(&profile.cache_type_k)
            .arg("--cache-type-v").arg(&profile.cache_type_v)
            .arg("--load-mode").arg(normalized_load_mode(&profile.load_mode))
            .arg("--temp").arg(profile.temperature.to_string())
            .arg("--top-p").arg(profile.top_p.to_string())
            .arg("--min-p").arg(profile.min_p.to_string());

        // top-k 的 0 表示关闭采样截断；种子 -1 交给引擎随机，避免无意义地写死
        if let Some(topk) = profile.top_k {
            if !has_extra_arg("--top-k") {
                command.arg("--top-k").arg(topk.to_string());
            }
        }
        if let Some(seed) = profile.seed {
            if seed >= 0 && !has_extra_arg("--seed") {
                command.arg("--seed").arg(seed.to_string());
            }
        }

        if let Some(ref key) = profile.api_key {
            let trimmed = key.trim();
            if !trimmed.is_empty() && !has_extra_arg("--api-key") {
                command.arg("--api-key").arg(trimmed);
            }
        }

        if !has_extra_arg("--reasoning") {
            match profile.reasoning.trim().to_lowercase().as_str() {
                "on" => {
                    command.arg("--reasoning").arg("on");
                }
                "auto" => {
                    command.arg("--reasoning").arg("auto");
                }
                "force-off" => {
                    command.arg("--reasoning").arg("off");
                }
                _ => {}
            }
        }

        let reasoning_mode = profile.reasoning.trim().to_lowercase();
        if reasoning_mode != "off" && reasoning_mode != "none" && reasoning_mode != "force-off" {
            let effort = profile.reasoning_effort.trim().to_lowercase();
            if !effort.is_empty() && effort != "auto" && effort != "none" && !has_extra_arg("--reasoning-effort") {
                command.arg("--reasoning-effort").arg(&profile.reasoning_effort);
            }
            if let Some(budget) = profile.reasoning_budget {
                if budget >= 0 && !has_extra_arg("--reasoning-budget") {
                    command.arg("--reasoning-budget").arg(budget.to_string());
                }
            }
        }
        // 新版默认 auto 已启用 FA，关闭时必须显式传 off 才真正生效
        if !has_extra_arg("--flash-attn") && !has_extra_arg("-fa") {
            command.arg("--flash-attn").arg(if profile.flash_attention { "on" } else { "off" });
        }
        if profile.ncmoe_layers > 0 {
            command.arg("-ncmoe").arg(profile.ncmoe_layers.to_string());
        }
        match resolved_spec_mode {
            "dflash" => {
                if let Some(draft) = mtp_draft_path {
                    if !has_extra_arg("-md") && !has_extra_arg("--model-draft") {
                        command.arg("-md").arg(draft);
                    }
                }
                if !has_extra_arg("--spec-type") {
                    command.arg("--spec-type").arg("draft-dflash");
                }
                if !has_extra_arg("--spec-draft-n-max") {
                    command.arg("--spec-draft-n-max").arg(profile.spec_draft_n_max.to_string());
                }
            }
            "draft" => {
                if let Some(draft) = mtp_draft_path {
                    if !has_extra_arg("-md") && !has_extra_arg("--model-draft") {
                        command.arg("-md").arg(draft);
                    }
                }
                // 新版 spec 类型默认为 none，只给 -md 不会启用草稿模型
                if !has_extra_arg("--spec-type") {
                    command.arg("--spec-type").arg("draft-simple");
                }
                if !has_extra_arg("--spec-draft-n-max") {
                    command.arg("--spec-draft-n-max").arg(profile.spec_draft_n_max.to_string());
                }
            }
            "mtp" => {
                if !has_extra_arg("--spec-type") {
                    command.arg("--spec-type").arg("draft-mtp");
                }
                if !has_extra_arg("--spec-draft-n-max") {
                    command.arg("--spec-draft-n-max").arg(profile.spec_draft_n_max.to_string());
                }
            }
            _ => {}
        }
        // 新版默认启用 jinja，关闭时必须显式传 --no-jinja 才真正生效
        if !has_extra_arg("--jinja") && !has_extra_arg("--no-jinja") {
            command.arg(if profile.jinja { "--jinja" } else { "--no-jinja" });
        }
        if !extra_tokens.is_empty() {
            command.args(&extra_tokens);
        }
    }
    Ok(ServerLaunchPlan {
        command,
        engine_type: engine_type.to_string(),
        engine_name: engine_display_name,
        engine_backend: engine_display_backend,
        model_id: model.id,
        model_name: model_display_name,
        profile_id: profile.id,
        profile_name: profile.name,
        port: profile.port,
        host: effective_host,
        api_key: effective_api_key,
        request_log: ninfer_request_log_tail,
    })
}

/// 解析 KVMem PolyStrata 的有效草稿步数：
/// - `dmtp`：1..7（默认 7）；
/// - `mtp` / `draft`：1..3（v0.20.poly2+ 默认 3，旧版默认 2）；
/// - `none`：0。
fn resolve_kvmem_poly_drafts(
    spec_mode: &str,
    draft_tokens: Option<u32>,
    spec_draft_n_max: u32,
    supports_dmtp: bool,
) -> u32 {
    match spec_mode {
        "dmtp" => draft_tokens
            .unwrap_or_else(|| if spec_draft_n_max > 0 { spec_draft_n_max } else { 7 })
            .clamp(1, 7),
        "mtp" | "draft" => draft_tokens
            .unwrap_or_else(|| {
                if spec_draft_n_max > 0 {
                    spec_draft_n_max
                } else if supports_dmtp {
                    3
                } else {
                    2
                }
            })
            .clamp(1, 3),
        _ => 0,
    }
}

/// 解析 Windows CUDA 弹性显存借用预留策略：v0.20.poly2+ 使用官方自适应 `auto`，旧版回退 `128`。
fn resolve_kvmem_poly_elastic_headroom(supports_dmtp: bool) -> &'static str {
    if supports_dmtp { "auto" } else { "128" }
}

#[cfg(test)]
mod tests {
    use super::{
        basalt_supports_config_key, build_polystrata_vision_config, collect_polystrata_lib_dirs,
        find_polystrata_dmtp_dir, resolve_basalt_kv_type, resolve_basalt_vision,
        resolve_basalt_vision_for_model, resolve_kvmem_poly_drafts,
        resolve_kvmem_poly_elastic_headroom, resolve_polystrata_draft_vocab_file,
    };
    use std::fs;

    #[test]
    fn basalt_vision_gpu_resident_option_removed() {
        // GPU 常驻视觉选项已下线，旧配置里的 gpu / resident / 数字编号统一回退 dynamic
        assert_eq!(resolve_basalt_vision(Some("gpu")), "dynamic");
        assert_eq!(resolve_basalt_vision(Some("resident")), "dynamic");
        assert_eq!(resolve_basalt_vision(Some("0")), "dynamic");
        assert_eq!(resolve_basalt_vision(Some("2")), "dynamic");
        assert_eq!(resolve_basalt_vision(Some("dynamic")), "dynamic");
        assert_eq!(resolve_basalt_vision(Some("off")), "off");
        assert_eq!(resolve_basalt_vision(Some("cpu")), "cpu");
        assert_eq!(resolve_basalt_vision(None), "dynamic");
        assert_eq!(resolve_basalt_vision(Some("invalid")), "dynamic");
    }

    #[test]
    fn basalt_muse_kv_and_vision_adapt_to_engine_rules() {
        // Muse 官方仅接受 fp16/fp8/int8/nvfp4；旧预设的 q4_0/k8v4/k8v5 自动归一，未知值回退 int8
        assert_eq!(resolve_basalt_kv_type(Some("int8"), "Muse Glimmer", "Muse-Glimmer-1.5-30B.basalt"), "int8");
        assert_eq!(resolve_basalt_kv_type(Some("fp8"), "Muse Glimmer", ""), "fp8");
        assert_eq!(resolve_basalt_kv_type(Some("q4_0"), "Muse Glimmer", ""), "nvfp4");
        assert_eq!(resolve_basalt_kv_type(Some("k8v4"), "Muse Glimmer", ""), "int8");
        assert_eq!(resolve_basalt_kv_type(Some("k8v5"), "Muse Glimmer", ""), "int8");
        assert_eq!(resolve_basalt_kv_type(Some("weird"), "Muse Glimmer", ""), "int8");
        // Muse 引擎内编码视觉只支持 dynamic / off，gpu / cpu / 数值统一收敛为 dynamic
        assert_eq!(resolve_basalt_vision_for_model(Some("gpu"), "Muse Glimmer", ""), "dynamic");
        assert_eq!(resolve_basalt_vision_for_model(Some("cpu"), "Muse Glimmer", ""), "dynamic");
        assert_eq!(resolve_basalt_vision_for_model(Some("0"), "Muse Glimmer", ""), "dynamic");
        assert_eq!(resolve_basalt_vision_for_model(Some("off"), "Muse Glimmer", ""), "off");
        assert_eq!(resolve_basalt_vision_for_model(Some("dynamic"), "Muse Glimmer", ""), "dynamic");
        // 其它模型同样不再支持 GPU 编号，保留 dynamic / off / cpu
        assert_eq!(resolve_basalt_vision_for_model(Some("gpu"), "Qwen4Exp", ""), "dynamic");
        assert_eq!(resolve_basalt_vision_for_model(Some("cpu"), "Qwen4Exp", ""), "cpu");
        assert_eq!(resolve_basalt_vision_for_model(Some("off"), "Qwen4Exp", ""), "off");
    }

    #[test]
    fn kvmem_poly2_draft_bounds_and_elastic_headroom() {
        assert_eq!(resolve_kvmem_poly_drafts("dmtp", None, 0, true), 7);
        assert_eq!(resolve_kvmem_poly_drafts("dmtp", Some(5), 0, true), 5);
        assert_eq!(resolve_kvmem_poly_drafts("dmtp", Some(12), 0, true), 7);
        assert_eq!(resolve_kvmem_poly_drafts("mtp", None, 0, true), 3);
        assert_eq!(resolve_kvmem_poly_drafts("mtp", None, 0, false), 2);
        assert_eq!(resolve_kvmem_poly_drafts("mtp", Some(7), 0, true), 3);
        assert_eq!(resolve_kvmem_poly_drafts("draft", Some(2), 0, true), 2);
        assert_eq!(resolve_kvmem_poly_drafts("none", Some(7), 0, true), 0);

        assert_eq!(resolve_kvmem_poly_elastic_headroom(true), "auto");
        assert_eq!(resolve_kvmem_poly_elastic_headroom(false), "128");
    }

    #[test]
    fn polystrata_lib_dirs_prefers_build_json_cuda_dirs_and_dedups() {
        let base = std::env::temp_dir().join(format!(
            "cookllm_poly_lib_dirs_test_{}_{}",
            std::process::id(),
            crate::now_ms()
        ));
        let _ = fs::remove_dir_all(&base);

        let terminal_dir = base.join("terminal");
        let worker_dir = terminal_dir.join("engine-poly");
        let local_cuda_bin = base.join("cuda134").join("bin");
        let local_cuda_x64 = local_cuda_bin.join("x64");
        let venv_cuda = if cfg!(windows) {
            terminal_dir
                .join(".venv")
                .join("Lib")
                .join("site-packages")
                .join("nvidia")
                .join("cu13")
                .join("bin")
                .join("x86_64")
        } else {
            terminal_dir.join(".venv").join("lib").join("cu13").join("bin").join("x86_64")
        };
        let rel_rocm = worker_dir.join("rocm").join("bin");

        fs::create_dir_all(&local_cuda_x64).unwrap();
        fs::create_dir_all(&venv_cuda).unwrap();
        fs::create_dir_all(&rel_rocm).unwrap();

        let build_json = serde_json::json!({
            "source": "local",
            "lib_dirs": ["rocm/bin", "../outside-should-be-ignored"],
            "cuda_dirs": [
                local_cuda_bin.to_string_lossy().to_string(),
                local_cuda_x64.to_string_lossy().to_string(),
                venv_cuda.to_string_lossy().to_string(),
                base.join("missing_dir").to_string_lossy().to_string()
            ]
        });
        fs::write(worker_dir.join("BUILD.json"), serde_json::to_string_pretty(&build_json).unwrap()).unwrap();

        let dirs = collect_polystrata_lib_dirs(&terminal_dir, &worker_dir);
        assert_eq!(
            dirs,
            vec![
                rel_rocm.to_string_lossy().to_string(),
                local_cuda_bin.to_string_lossy().to_string(),
                local_cuda_x64.to_string_lossy().to_string(),
                venv_cuda.to_string_lossy().to_string(),
            ]
        );

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn polystrata_lib_dirs_falls_back_to_venv_for_release_build() {
        let base = std::env::temp_dir().join(format!(
            "cookllm_poly_lib_dirs_rel_{}_{}",
            std::process::id(),
            crate::now_ms()
        ));
        let _ = fs::remove_dir_all(&base);

        let terminal_dir = base.join("terminal");
        let worker_dir = terminal_dir.join("engine-poly");
        let venv_cuda = if cfg!(windows) {
            terminal_dir
                .join(".venv")
                .join("Lib")
                .join("site-packages")
                .join("nvidia")
                .join("cu13")
                .join("bin")
                .join("x86_64")
        } else {
            terminal_dir.join(".venv").join("lib").join("cu13").join("bin").join("x86_64")
        };

        fs::create_dir_all(&worker_dir).unwrap();
        fs::create_dir_all(&venv_cuda).unwrap();
        fs::write(
            worker_dir.join("BUILD.json"),
            r#"{"source":"release","version":"0.1.66","cuda":"13.0"}"#,
        )
        .unwrap();

        let dirs = collect_polystrata_lib_dirs(&terminal_dir, &worker_dir);
        assert_eq!(dirs, vec![venv_cuda.to_string_lossy().to_string()]);

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn polystrata_draft_vocab_preset_and_custom_resolution() {
        let base = std::env::temp_dir().join(format!(
            "cookllm_poly_vocab_{}_{}",
            std::process::id(),
            crate::now_ms()
        ));
        let _ = fs::remove_dir_all(&base);
        let data_dir = base.join("data");
        fs::create_dir_all(&data_dir).unwrap();
        let cjk_file = data_dir.join("draft_vocab.bin");
        let custom_file = base.join("custom.bin");
        fs::write(&cjk_file, b"\x01\x00\x00\x00").unwrap();
        fs::write(&custom_file, b"\x02\x00\x00\x00").unwrap();

        assert_eq!(resolve_polystrata_draft_vocab_file(&base, None).unwrap(), None);
        assert_eq!(resolve_polystrata_draft_vocab_file(&base, Some("auto")).unwrap(), None);
        assert_eq!(
            resolve_polystrata_draft_vocab_file(&base, Some("cjk")).unwrap(),
            Some(cjk_file.to_string_lossy().to_string())
        );
        // 未附带对应语种文件时优雅返回 None，不阻断启动
        assert_eq!(resolve_polystrata_draft_vocab_file(&base, Some("fr")).unwrap(), None);
        // 自定义存在文件返回原路径，缺失时返回明确错误
        assert_eq!(
            resolve_polystrata_draft_vocab_file(&base, Some(&custom_file.to_string_lossy())).unwrap(),
            Some(custom_file.to_string_lossy().to_string())
        );
        assert!(resolve_polystrata_draft_vocab_file(&base, Some(&base.join("missing.bin").to_string_lossy())).is_err());

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn polystrata_dmtp_auto_discovery_finds_sibling_dir() {
        let base = std::env::temp_dir().join(format!(
            "cookllm_poly_dmtp_{}_{}",
            std::process::id(),
            crate::now_ms()
        ));
        let _ = fs::remove_dir_all(&base);
        let model_dir = base.join("models").join("qwen4");
        let dmtp_dir = model_dir.join("Qwen4-35B-A3B-DMTP");
        let term_dir = base.join("terminal");
        fs::create_dir_all(&dmtp_dir).unwrap();
        fs::create_dir_all(&term_dir).unwrap();
        let model_file = model_dir.join("qwen4.gguf");
        fs::write(&model_file, b"GGUF").unwrap();
        fs::write(dmtp_dir.join("config.json"), b"{}").unwrap();
        fs::write(dmtp_dir.join("model.safetensors"), b"sf").unwrap();

        let found = find_polystrata_dmtp_dir(&model_file.to_string_lossy(), &term_dir);
        assert_eq!(found, Some(dmtp_dir.to_string_lossy().to_string()));

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn polystrata_elastic_vision_config_modes() {
        // 1. CUDA + 新版 server.py + overlay（或默认 None）-> elastic=true + vram_elastic=true + elastic_idle_s
        let (vis, vram_elastic) = build_polystrata_vision_config(
            "strata-vision.exe",
            "mmproj.gguf",
            "model.gguf",
            Some("overlay"),
            false,
            None,
            Some(1024),
            Some(180),
            false,
            true,
            1,
        );
        assert_eq!(vis["gpu"], serde_json::json!(true));
        assert_eq!(vis["elastic"], serde_json::json!(true));
        assert_eq!(vis["elastic_idle_s"], serde_json::json!(180));
        assert_eq!(vis["max_tokens"], serde_json::json!(1024));
        assert!(vram_elastic);

        // 2. 显式选择常驻显存 -> elastic=false 防止被新版 server.py 默认弹性覆盖
        let (vis_res, vram_res) = build_polystrata_vision_config(
            "strata-vision.exe",
            "mmproj.gguf",
            "model.gguf",
            Some("resident"),
            false,
            None,
            None,
            Some(180),
            false,
            true,
            1,
        );
        assert_eq!(vis_res["gpu"], serde_json::json!(true));
        assert_eq!(vis_res["elastic"], serde_json::json!(false));
        assert!(vis_res.get("elastic_idle_s").is_none());
        assert!(!vram_res);

        // 3. CPU 模式 -> gpu=false，无 elastic 键
        let (vis_cpu, vram_cpu) = build_polystrata_vision_config(
            "strata-vision.exe",
            "mmproj.gguf",
            "model.gguf",
            Some("cpu"),
            true,
            Some(true),
            None,
            None,
            false,
            true,
            1,
        );
        assert_eq!(vis_cpu["gpu"], serde_json::json!(false));
        assert!(vis_cpu.get("elastic").is_none());
        assert!(!vram_cpu);

        // 4. 旧版 server.py 不支持弹性 -> 不写入 elastic / vram_elastic
        let (vis_old, vram_old) = build_polystrata_vision_config(
            "strata-vision.exe",
            "mmproj.gguf",
            "model.gguf",
            Some("overlay"),
            false,
            None,
            None,
            Some(120),
            false,
            false,
            1,
        );
        assert_eq!(vis_old["gpu"], serde_json::json!(true));
        assert!(vis_old.get("elastic").is_none());
        assert!(!vram_old);
    }

    #[test]
    fn basalt_v080_kv_q4_mapping_and_flags_toml_detection() {
        // Qwen4 / Flash-Next 的 q4_0 自动映射为 nvfp4；其他模型与非 q4_0 保持原值
        assert_eq!(
            resolve_basalt_kv_type(Some("q4_0"), "Qwen4Exp", "D:/models/Qwen4-35B-A3B.basalt"),
            "nvfp4"
        );
        assert_eq!(
            resolve_basalt_kv_type(Some("Q4_0"), "qwen35moe", "D:/models/Qwen3.8-Flash-Next.basalt"),
            "nvfp4"
        );
        assert_eq!(
            resolve_basalt_kv_type(Some("q4_0"), "Gemma4", "D:/models/Gemma4-27B.basalt"),
            "q4_0"
        );
        assert_eq!(
            resolve_basalt_kv_type(Some("int8"), "Qwen4Exp", "D:/models/Qwen4-35B-A3B.basalt"),
            "int8"
        );
        assert_eq!(resolve_basalt_kv_type(None, "Qwen4Exp", ""), "int8");

        // v0.8.0 data/flags.toml 检测
        let base = std::env::temp_dir().join(format!(
            "cookllm_basalt_flags_{}_{}",
            std::process::id(),
            crate::now_ms()
        ));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(base.join("data")).unwrap();
        fs::create_dir_all(base.join("serve")).unwrap();
        fs::write(base.join("serve").join("config.py"), b"SERVER_FLAGS = flag_table.load()['server']\n").unwrap();
        fs::write(
            base.join("data").join("flags.toml"),
            b"[server.media-cache]\nscope = 'entry'\n[server.thinking-max-codeblocks]\nscope = 'entry'\n",
        )
        .unwrap();

        assert!(basalt_supports_config_key(&base, "media-cache"));
        assert!(basalt_supports_config_key(&base, "thinking-max-codeblocks"));
        assert!(!basalt_supports_config_key(&base, "nonexistent-key"));

        let _ = fs::remove_dir_all(&base);
    }
}
