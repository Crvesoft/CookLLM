use serde::{Deserialize, Serialize};
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
    sync::atomic::AtomicBool,
};

use tauri::{AppHandle, Manager};
use tauri_plugin_dialog::DialogExt;

use crate::app_update::{
    emit_download_progress, fetch_github_release_with_fallback, stream_download_with_fallback_ex,
    CancelFlag, CancelGuard,
};
use crate::config::{read_config, AppConfig};
use crate::engines::{
    build_cuda13_path_env, extract_zip_archive, find_basalt_python, find_basalt_root,
    find_polystrata_terminal_dir, is_polystrata_hip_dir,
};
use crate::now_ms;
use crate::process::ProcessState;
use crate::system::{build_net_client, get_gpu_info_sync, get_installed_cuda_version};

const BASALT_REPO: &str = "jesdga95/basalt";
const POLYSTRATA_REPO: &str = "simplexai-labs/PolyStrata";
const COOKLLM_RELEASE_META: &str = ".cookllm_release.json";

/// 官方引擎（Basalt / PolyStrata）更新链路的独立取消标志。
static OFFICIAL_ENGINE_UPDATE_CANCEL: AtomicBool = AtomicBool::new(false);

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct LocalReleaseMeta {
    engine_type: String,
    tag: String,
    #[serde(default)]
    src_hash: String,
    #[serde(default)]
    backend: String,
    #[serde(default)]
    hip_family: String,
    #[serde(default)]
    updated_at: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct OfficialEngineAsset {
    pub(crate) file_name: String,
    pub(crate) url: String,
    pub(crate) size: u64,
    pub(crate) backend: String,
    pub(crate) hip_family: String,
    pub(crate) src_hash: String,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct OfficialEngineRelease {
    pub(crate) engine_type: String,
    pub(crate) repo: String,
    pub(crate) tag: String,
    pub(crate) release_url: String,
    pub(crate) local_version: Option<String>,
    pub(crate) local_src_hash: Option<String>,
    pub(crate) local_release_tag: Option<String>,
    pub(crate) match_backend: String,
    pub(crate) match_hip_family: String,
    pub(crate) match_asset: Option<OfficialEngineAsset>,
    pub(crate) assets: Vec<OfficialEngineAsset>,
    pub(crate) hip_families: Vec<String>,
    pub(crate) up_to_date: bool,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct EngineEnvStatus {
    pub(crate) engine_type: String,
    pub(crate) root_dir: String,
    pub(crate) exe_path: Option<String>,
    pub(crate) exe_exists: bool,
    pub(crate) venv_ready: bool,
    pub(crate) venv_python: Option<String>,
    pub(crate) python_found: bool,
    pub(crate) python_cmd: Option<String>,
    pub(crate) python_version: Option<String>,
    pub(crate) cuda_ready: bool,
    pub(crate) cuda_source: Option<String>,
    pub(crate) has_start_here_bat: bool,
    pub(crate) has_update_bat: bool,
    pub(crate) is_git_repo: bool,
    pub(crate) requirements_path: Option<String>,
    pub(crate) ascii_path_ok: bool,
    pub(crate) issues: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct OfficialEngineInstallResult {
    pub(crate) engine_type: String,
    pub(crate) root_dir: String,
    pub(crate) exe_path: String,
    pub(crate) version: String,
    pub(crate) backend: String,
    pub(crate) cuda_version: Option<String>,
    pub(crate) hip_family: Option<String>,
    pub(crate) tag: String,
    pub(crate) needs_env_init: bool,
    pub(crate) env_reason: Option<String>,
    pub(crate) env_status: EngineEnvStatus,
}

fn parse_semver_tuple(raw: &str) -> Option<Vec<u64>> {
    let trimmed = raw.trim().trim_start_matches(['v', 'V']);
    let core = trimmed
        .split(|c: char| !c.is_ascii_digit() && c != '.')
        .next()
        .unwrap_or("");
    if core.is_empty() {
        return None;
    }
    let parts: Vec<u64> = core
        .split('.')
        .filter(|s| !s.is_empty())
        .map(|s| s.parse::<u64>().ok())
        .collect::<Option<Vec<_>>>()?;
    if parts.is_empty() {
        None
    } else {
        Some(parts)
    }
}

/// 语义化版本号比对：当 local >= remote 时返回 true（防止本地更新版本误报降级）。
pub(crate) fn is_semver_up_to_date(local: &str, remote: &str) -> bool {
    let (Some(l), Some(r)) = (parse_semver_tuple(local), parse_semver_tuple(remote)) else {
        return local.trim().eq_ignore_ascii_case(remote.trim());
    };
    let len = l.len().max(r.len());
    for i in 0..len {
        let lv = l.get(i).copied().unwrap_or(0);
        let rv = r.get(i).copied().unwrap_or(0);
        if lv != rv {
            return lv > rv;
        }
    }
    true
}

/// 从 Basalt GitHub Release 中解析 Windows x64 官方压缩包资产。
pub(crate) fn parse_basalt_win_assets(release: &serde_json::Value) -> Vec<OfficialEngineAsset> {
    let Some(items) = release.get("assets").and_then(|v| v.as_array()) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for item in items {
        let Some(name) = item.get("name").and_then(|v| v.as_str()) else {
            continue;
        };
        let Some(url) = item.get("browser_download_url").and_then(|v| v.as_str()) else {
            continue;
        };
        let lower = name.to_ascii_lowercase();
        if !lower.ends_with(".zip")
            || !lower.starts_with("basalt-")
            || !lower.contains("windows")
            || lower.contains("arm64")
            || lower.contains("aarch64")
        {
            continue;
        }
        if !lower.contains("x64") && !lower.contains("amd64") {
            continue;
        }
        let size = item.get("size").and_then(|v| v.as_u64()).unwrap_or(0);
        out.push(OfficialEngineAsset {
            file_name: name.to_string(),
            url: url.to_string(),
            size,
            backend: "cuda".into(),
            hip_family: String::new(),
            src_hash: String::new(),
        });
    }
    out
}

/// 从 PolyStrata GitHub Release 中解析 Windows x64（CUDA / AMD HIP 分家族）预编译引擎资产。
pub(crate) fn parse_polystrata_win_assets(release: &serde_json::Value) -> Vec<OfficialEngineAsset> {
    let Some(items) = release.get("assets").and_then(|v| v.as_array()) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for item in items {
        let Some(name) = item.get("name").and_then(|v| v.as_str()) else {
            continue;
        };
        let Some(url) = item.get("browser_download_url").and_then(|v| v.as_str()) else {
            continue;
        };
        let lower = name.to_ascii_lowercase();
        if !lower.ends_with(".zip") || !lower.starts_with("strata-poly-windows-x64-") {
            continue;
        }
        let size = item.get("size").and_then(|v| v.as_u64()).unwrap_or(0);
        let stem = lower
            .strip_prefix("strata-poly-windows-x64-")
            .and_then(|s| s.strip_suffix(".zip"))
            .unwrap_or("");
        if let Some(hip_rest) = stem.strip_prefix("hip-") {
            let mut parts = hip_rest.splitn(2, '-');
            let family = parts.next().unwrap_or("").trim().to_string();
            let hash = parts.next().unwrap_or("").trim().to_string();
            if family.is_empty() {
                continue;
            }
            out.push(OfficialEngineAsset {
                file_name: name.to_string(),
                url: url.to_string(),
                size,
                backend: "hip".into(),
                hip_family: family,
                src_hash: hash,
            });
        } else {
            out.push(OfficialEngineAsset {
                file_name: name.to_string(),
                url: url.to_string(),
                size,
                backend: "cuda".into(),
                hip_family: String::new(),
                src_hash: stem.trim().to_string(),
            });
        }
    }
    out
}

/// 将 AMD gfx 架构名列表映射至 PolyStrata 官方 HIP 预编译包家族。
pub(crate) fn infer_hip_family_from_archs(archs: &[String]) -> Option<String> {
    for raw in archs {
        let a = raw.trim().to_ascii_lowercase();
        if a.starts_with("gfx120") {
            return Some("rdna4".into());
        }
        if matches!(a.as_str(), "gfx1100" | "gfx1101" | "gfx1102") {
            return Some("rdna3".into());
        }
        if matches!(a.as_str(), "gfx1103" | "gfx1150" | "gfx1151" | "gfx1152") {
            return Some("igpu".into());
        }
        if a.starts_with("gfx103") {
            return Some("rdna2".into());
        }
        if a.starts_with("gfx101") {
            return Some("rdna1".into());
        }
    }
    None
}

fn read_release_meta(dir: &Path) -> Option<LocalReleaseMeta> {
    let text = fs::read_to_string(dir.join(COOKLLM_RELEASE_META)).ok()?;
    serde_json::from_str(&text).ok()
}

fn write_release_meta(dir: &Path, meta: &LocalReleaseMeta) {
    if let Ok(json) = serde_json::to_string_pretty(meta) {
        let _ = fs::write(dir.join(COOKLLM_RELEASE_META), json);
    }
}

fn resolve_basalt_root_from_any(path: &Path) -> Option<PathBuf> {
    if path.is_file() {
        return find_basalt_root(path).or_else(|| {
            let parent = path.parent()?;
            if parent.file_name().and_then(|n| n.to_str()).map(|s| s.eq_ignore_ascii_case("bin")).unwrap_or(false) {
                parent.parent().map(Path::to_path_buf)
            } else {
                Some(parent.to_path_buf())
            }
        });
    }
    if path.join("serve").join("server.py").is_file() || path.join("bin").join("basalt.exe").is_file() {
        return Some(path.to_path_buf());
    }
    if let Some(parent) = path.parent() {
        if parent.join("serve").join("server.py").is_file() {
            return Some(parent.to_path_buf());
        }
    }
    if path.exists() {
        Some(path.to_path_buf())
    } else {
        None
    }
}

/// 根据任意 PolyStrata 路径（exe / engine-poly / terminal / 根目录）解析 (项目根目录, terminal 目录)。
fn resolve_polystrata_dirs(path: &Path) -> Option<(PathBuf, PathBuf)> {
    if path.is_file() {
        if let Some(term) = find_polystrata_terminal_dir(path) {
            let root = if term
                .file_name()
                .and_then(|n| n.to_str())
                .map(|s| s.eq_ignore_ascii_case("terminal"))
                .unwrap_or(false)
            {
                term.parent().unwrap_or(&term).to_path_buf()
            } else {
                term.clone()
            };
            return Some((root, term));
        }
    }
    // 直接传入根目录或 terminal 目录
    if path.join("terminal").join("serve").join("server.py").is_file()
        || path.join("START-HERE.bat").is_file()
    {
        return Some((path.to_path_buf(), path.join("terminal")));
    }
    if path.join("serve").join("server.py").is_file() {
        let root = if path
            .file_name()
            .and_then(|n| n.to_str())
            .map(|s| s.eq_ignore_ascii_case("terminal"))
            .unwrap_or(false)
        {
            path.parent().unwrap_or(path).to_path_buf()
        } else {
            path.to_path_buf()
        };
        return Some((root, path.to_path_buf()));
    }
    // 兜底向上查找
    let mut cur = Some(path);
    for _ in 0..4 {
        let d = cur?;
        if d.join("terminal").join("serve").join("server.py").is_file() || d.join("START-HERE.bat").is_file() {
            return Some((d.to_path_buf(), d.join("terminal")));
        }
        if d.join("serve").join("server.py").is_file() {
            let root = if d
                .file_name()
                .and_then(|n| n.to_str())
                .map(|s| s.eq_ignore_ascii_case("terminal"))
                .unwrap_or(false)
            {
                d.parent().unwrap_or(d).to_path_buf()
            } else {
                d.to_path_buf()
            };
            return Some((root, d.to_path_buf()));
        }
        cur = d.parent();
    }
    None
}

fn probe_basalt_version(exe: &Path, config: &AppConfig) -> Option<String> {
    if !exe.is_file() {
        return None;
    }
    let mut cmd = Command::new(exe);
    cmd.arg("--version");
    if let Some(cuda_path_env) = build_cuda13_path_env(config) {
        cmd.env("PATH", cuda_path_env);
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x08000000);
    }
    let out = cmd.output().ok()?;
    let text = format!(
        "{} {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    text.split_whitespace()
        .find(|w| w.starts_with('v') && w.chars().nth(1).map(|c| c.is_ascii_digit()).unwrap_or(false))
        .map(|tok| tok.trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '.' && c != '-').to_string())
}

#[derive(Debug, Default)]
struct PolyBuildJsonInfo {
    version: Option<String>,
    src: Option<String>,
    backend: Option<String>,
    cuda: Option<String>,
    hip_family: Option<String>,
}

fn read_polystrata_build_json(engine_poly_dir: &Path) -> PolyBuildJsonInfo {
    let mut info = PolyBuildJsonInfo::default();
    let path = engine_poly_dir.join("BUILD.json");
    let Ok(text) = fs::read_to_string(&path) else {
        return info;
    };
    let Ok(val) = serde_json::from_str::<serde_json::Value>(&text) else {
        return info;
    };
    if let Some(v) = val.get("version").and_then(|v| v.as_str()).map(str::trim).filter(|s| !s.is_empty()) {
        info.version = Some(format!("v{}", v.trim_start_matches('v')));
    }
    if let Some(s) = val.get("src").and_then(|v| v.as_str()).map(str::trim).filter(|s| !s.is_empty()) {
        info.src = Some(s.to_string());
    }
    if let Some(b) = val.get("backend").and_then(|v| v.as_str()).map(str::trim).filter(|s| !s.is_empty()) {
        info.backend = Some(b.to_ascii_lowercase());
    }
    if let Some(c) = val.get("cuda").and_then(|v| v.as_str()).map(str::trim).filter(|s| !s.is_empty()) {
        info.cuda = Some(c.to_string());
    }
    if let Some(archs) = val.get("archs").and_then(|v| v.as_array()) {
        let list: Vec<String> = archs
            .iter()
            .filter_map(|x| x.as_str().map(str::to_string))
            .collect();
        info.hip_family = infer_hip_family_from_archs(&list);
    }
    info
}

fn detect_system_python(min_minor: u32) -> (bool, Option<String>, Option<String>) {
    let mut candidates: Vec<(String, Vec<String>)> = vec![
        ("py -3.12".into(), vec!["py".into(), "-3.12".into()]),
        ("py -3.13".into(), vec!["py".into(), "-3.13".into()]),
        ("py -3".into(), vec!["py".into(), "-3".into()]),
        ("python".into(), vec!["python".into()]),
    ];
    #[cfg(windows)]
    if let Ok(local_app) = std::env::var("LOCALAPPDATA") {
        for v in ["312", "313", "311", "310"] {
            let p = PathBuf::from(&local_app)
                .join("Programs")
                .join("Python")
                .join(format!("Python{}", v))
                .join("python.exe");
            if p.is_file() {
                let s = p.to_string_lossy().to_string();
                candidates.push((s.clone(), vec![s]));
            }
        }
    }

    for (label, argv) in candidates {
        let mut cmd = Command::new(&argv[0]);
        for arg in &argv[1..] {
            cmd.arg(arg);
        }
        cmd.args([
            "-c",
            "import sys; print(f'{sys.version_info[0]}.{sys.version_info[1]}.{sys.version_info[2]}|{sys.maxsize > 2**32}')",
        ]);
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x08000000);
        }
        let Ok(out) = cmd.output() else {
            continue;
        };
        if !out.status.success() {
            continue;
        }
        let stdout = String::from_utf8_lossy(&out.stdout).trim().to_string();
        let mut parts = stdout.split('|');
        let ver_str = parts.next().unwrap_or("");
        let is_64 = parts.next().unwrap_or("") == "True";
        if !is_64 {
            continue;
        }
        let nums: Vec<u32> = ver_str.split('.').filter_map(|s| s.parse().ok()).collect();
        if nums.len() >= 2 && (nums[0] > 3 || (nums[0] == 3 && nums[1] >= min_minor)) {
            return (true, Some(label), Some(ver_str.to_string()));
        }
    }
    (false, None, None)
}

fn find_polystrata_venv_python(terminal_dir: &Path) -> Option<PathBuf> {
    #[cfg(windows)]
    let candidates = [
        terminal_dir.join("python").join("python.exe"),
        terminal_dir.join(".venv").join("Scripts").join("python.exe"),
        terminal_dir.join("venv").join("Scripts").join("python.exe"),
    ];
    #[cfg(not(windows))]
    let candidates = [
        terminal_dir.join("python").join("bin").join("python3"),
        terminal_dir.join(".venv").join("bin").join("python3"),
        terminal_dir.join(".venv").join("bin").join("python"),
    ];
    candidates.into_iter().find(|p| p.is_file())
}

fn detect_cuda13_availability(exe_dir: Option<&Path>, terminal_dir: Option<&Path>, config: &AppConfig) -> (bool, Option<String>) {
    if let Some(dir) = exe_dir {
        if dir.join("cublas64_13.dll").is_file() {
            return (true, Some(dir.to_string_lossy().to_string()));
        }
    }
    if let Some(term) = terminal_dir {
        let cu13 = term
            .join(".venv")
            .join("Lib")
            .join("site-packages")
            .join("nvidia")
            .join("cu13")
            .join("bin")
            .join("x86_64");
        if cu13.join("cublas64_13.dll").is_file() {
            return (true, Some(cu13.to_string_lossy().to_string()));
        }
        let cublas = term
            .join(".venv")
            .join("Lib")
            .join("site-packages")
            .join("nvidia")
            .join("cublas")
            .join("bin");
        if cublas.join("cublas64_13.dll").is_file() {
            return (true, Some(cublas.to_string_lossy().to_string()));
        }
    }
    for eng in &config.engines {
        if let Some(parent) = Path::new(&eng.path).parent() {
            if parent.join("cublas64_13.dll").is_file() {
                return (true, Some(format!("自动复用（{}）", eng.name)));
            }
            let rt = parent.join("runtime").join("cuda");
            if rt.join("cublas64_13.dll").is_file() {
                return (true, Some(format!("自动复用（{}）", eng.name)));
            }
        }
    }
    if let Ok(cuda_path) = std::env::var("CUDA_PATH") {
        for sub in ["bin\\x64", "bin"] {
            let cand = PathBuf::from(&cuda_path).join(sub);
            if cand.join("cublas64_13.dll").is_file() {
                return (true, Some(cand.to_string_lossy().to_string()));
            }
        }
    }
    (false, None)
}

fn inspect_engine_env_impl(app: &AppHandle, engine_type: &str, path_str: &str) -> Result<EngineEnvStatus, String> {
    let config = read_config(app)?;
    let input = PathBuf::from(path_str.trim());
    let mut issues: Vec<String> = Vec::new();

    match engine_type {
        "basalt" => {
            let root = resolve_basalt_root_from_any(&input).unwrap_or_else(|| input.clone());
            let exe = if input.is_file() {
                input.clone()
            } else {
                root.join("bin").join("basalt.exe")
            };
            let exe_exists = exe.is_file();
            if !exe_exists {
                issues.push("未找到 bin/basalt.exe".into());
            }
            let venv_py = find_basalt_python(&root);
            let venv_ready = venv_py.is_some();
            if !venv_ready {
                issues.push("缺少 Python 虚拟环境（.venv）".into());
            }
            let (python_found, python_cmd, python_version) = detect_system_python(12);
            if !venv_ready && !python_found {
                issues.push("未检测到本机 Python 3.12+（需先安装 Python 3.12）".into());
            }
            let (cuda_ready, cuda_source) = detect_cuda13_availability(exe.parent(), None, &config);
            let dep_manifest = [root.join("pyproject.toml"), root.join("uv.lock")]
                .into_iter()
                .find(|p| p.is_file());
            Ok(EngineEnvStatus {
                engine_type: "basalt".into(),
                root_dir: root.to_string_lossy().to_string(),
                exe_path: Some(exe.to_string_lossy().to_string()),
                exe_exists,
                venv_ready,
                venv_python: venv_py.map(|p| p.to_string_lossy().to_string()),
                python_found,
                python_cmd,
                python_version,
                cuda_ready,
                cuda_source,
                has_start_here_bat: false,
                has_update_bat: false,
                is_git_repo: root.join(".git").exists(),
                requirements_path: dep_manifest.map(|p| p.to_string_lossy().to_string()),
                ascii_path_ok: true,
                issues,
            })
        }
        "polystrata" => {
            let (root, terminal) = resolve_polystrata_dirs(&input)
                .unwrap_or_else(|| (input.clone(), input.join("terminal")));
            let exe = if input.is_file() {
                input.clone()
            } else {
                terminal.join("engine-poly").join("strata-poly.exe")
            };
            let exe_exists = exe.is_file();
            if !exe_exists {
                issues.push("未找到 terminal/engine-poly/strata-poly.exe".into());
            }
            let venv_py = find_polystrata_venv_python(&terminal);
            let venv_ready = venv_py.is_some();
            if !venv_ready {
                issues.push("缺少 Python 虚拟环境（terminal/.venv）".into());
            }
            let (python_found, python_cmd, python_version) = detect_system_python(10);
            let is_hip = exe.parent().map(is_polystrata_hip_dir).unwrap_or(false);
            let (cuda_ready, cuda_source) = if is_hip {
                (true, Some("AMD HIP / ROCm".into()))
            } else {
                detect_cuda13_availability(exe.parent(), Some(&terminal), &config)
            };
            let root_str = root.to_string_lossy().to_string();
            let ascii_path_ok = root_str.is_ascii();
            if !ascii_path_ok {
                issues.push("安装目录包含非英文字符，PolyStrata 要求纯英文路径".into());
            }
            let req_path = terminal.join("requirements.txt");
            Ok(EngineEnvStatus {
                engine_type: "polystrata".into(),
                root_dir: root_str,
                exe_path: Some(exe.to_string_lossy().to_string()),
                exe_exists,
                venv_ready,
                venv_python: venv_py.map(|p| p.to_string_lossy().to_string()),
                python_found,
                python_cmd,
                python_version,
                cuda_ready,
                cuda_source,
                has_start_here_bat: root.join("START-HERE.bat").is_file(),
                has_update_bat: root.join("UPDATE.bat").is_file(),
                is_git_repo: root.join(".git").exists(),
                requirements_path: req_path.is_file().then(|| req_path.to_string_lossy().to_string()),
                ascii_path_ok,
                issues,
            })
        }
        other => Err(format!("不支持环境检测的引擎类型：{}", other)),
    }
}

fn check_official_engine_update_impl(
    app: &AppHandle,
    engine_type: String,
    target_path: Option<String>,
    backend: Option<String>,
    hip_family: Option<String>,
) -> Result<OfficialEngineRelease, String> {
    let config = read_config(app)?;
    let network = config.network.clone().unwrap_or_default();
    let client = build_net_client(&network)?;

    match engine_type.as_str() {
        "basalt" => {
            let api_url = format!("https://api.github.com/repos/{}/releases/latest", BASALT_REPO);
            let release = fetch_github_release_with_fallback(&client, &api_url)?;
            let tag = release
                .get("tag_name")
                .and_then(|v| v.as_str())
                .unwrap_or_default()
                .trim()
                .to_string();
            if tag.is_empty() {
                return Err("未获取到 Basalt 远程版本号".into());
            }
            let release_url = release
                .get("html_url")
                .and_then(|v| v.as_str())
                .unwrap_or("https://github.com/jesdga95/basalt/releases")
                .to_string();
            let assets = parse_basalt_win_assets(&release);
            let match_asset = assets.first().cloned();

            let mut local_version: Option<String> = None;
            let mut local_release_tag: Option<String> = None;
            if let Some(path_str) = target_path.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                let p = PathBuf::from(path_str);
                let exe = if p.is_file() { p.clone() } else { p.join("bin").join("basalt.exe") };
                local_version = probe_basalt_version(&exe, &config);
                if let Some(root) = resolve_basalt_root_from_any(&p) {
                    if let Some(meta) = read_release_meta(&root) {
                        local_release_tag = Some(meta.tag);
                    }
                }
            }
            let up_to_date = local_version
                .as_deref()
                .map(|lv| is_semver_up_to_date(lv, &tag))
                .or_else(|| local_release_tag.as_deref().map(|lt| is_semver_up_to_date(lt, &tag)))
                .unwrap_or(false);

            Ok(OfficialEngineRelease {
                engine_type: "basalt".into(),
                repo: BASALT_REPO.into(),
                tag,
                release_url,
                local_version,
                local_src_hash: None,
                local_release_tag,
                match_backend: "cuda".into(),
                match_hip_family: String::new(),
                match_asset,
                assets,
                hip_families: Vec::new(),
                up_to_date,
            })
        }
        "polystrata" => {
            let api_url = format!("https://api.github.com/repos/{}/releases/latest", POLYSTRATA_REPO);
            let release = fetch_github_release_with_fallback(&client, &api_url)?;
            let tag = release
                .get("tag_name")
                .and_then(|v| v.as_str())
                .unwrap_or_default()
                .trim()
                .to_string();
            if tag.is_empty() {
                return Err("未获取到 PolyStrata 远程版本号".into());
            }
            let release_url = release
                .get("html_url")
                .and_then(|v| v.as_str())
                .unwrap_or("https://github.com/simplexai-labs/PolyStrata/releases")
                .to_string();
            let assets = parse_polystrata_win_assets(&release);
            let mut hip_families: Vec<String> = assets
                .iter()
                .filter(|a| a.backend == "hip" && !a.hip_family.is_empty())
                .map(|a| a.hip_family.clone())
                .collect();
            hip_families.sort();
            hip_families.dedup();
            // 按新旧架构常见顺序排列：rdna4 -> rdna3 -> rdna2 -> rdna1 -> igpu
            let order = ["rdna4", "rdna3", "rdna2", "rdna1", "igpu"];
            hip_families.sort_by_key(|f| order.iter().position(|o| o == f).unwrap_or(99));

            let mut local_version: Option<String> = None;
            let mut local_src_hash: Option<String> = None;
            let mut local_release_tag: Option<String> = None;
            let mut local_backend: Option<String> = None;
            let mut local_hip_family: Option<String> = None;
            let mut exe_exists = false;

            if let Some(path_str) = target_path.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                let p = PathBuf::from(path_str);
                if let Some((root, term)) = resolve_polystrata_dirs(&p) {
                    let eng_dir = if p.is_file() {
                        p.parent().unwrap_or(&term).to_path_buf()
                    } else {
                        term.join("engine-poly")
                    };
                    exe_exists = eng_dir.join("strata-poly.exe").is_file();
                    let build = read_polystrata_build_json(&eng_dir);
                    local_version = build.version;
                    local_src_hash = build.src;
                    local_backend = build.backend.or_else(|| {
                        if is_polystrata_hip_dir(&eng_dir) {
                            Some("hip".into())
                        } else if exe_exists {
                            Some("cuda".into())
                        } else {
                            None
                        }
                    });
                    local_hip_family = build.hip_family;

                    if let Some(meta) = read_release_meta(&eng_dir).or_else(|| read_release_meta(&root)) {
                        local_release_tag = Some(meta.tag);
                        if local_hip_family.is_none() && !meta.hip_family.is_empty() {
                            local_hip_family = Some(meta.hip_family);
                        }
                    }
                }
            }

            let want_backend = backend
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(|s| s.to_ascii_lowercase())
                .or_else(|| local_backend.clone())
                .unwrap_or_else(|| {
                    let gpu = get_gpu_info_sync();
                    if gpu.vendor.eq_ignore_ascii_case("amd") {
                        "hip".into()
                    } else {
                        "cuda".into()
                    }
                });
            let want_hip_family = if want_backend == "hip" {
                hip_family
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(|s| s.to_ascii_lowercase())
                    .or_else(|| local_hip_family.clone())
                    .or_else(|| hip_families.first().cloned())
                    .unwrap_or_else(|| "rdna3".into())
            } else {
                String::new()
            };

            let match_asset = if want_backend == "hip" {
                assets
                    .iter()
                    .find(|a| a.backend == "hip" && a.hip_family == want_hip_family)
                    .or_else(|| assets.iter().find(|a| a.backend == "hip"))
                    .cloned()
            } else {
                assets.iter().find(|a| a.backend == "cuda").cloned()
            };

            let same_backend = local_backend.as_deref().map(|b| b == want_backend).unwrap_or(false);
            let same_hip = want_backend != "hip"
                || local_hip_family.as_deref().map(|f| f == want_hip_family).unwrap_or(true);
            let hash_matches = match (local_src_hash.as_deref(), match_asset.as_ref().map(|a| a.src_hash.as_str())) {
                (Some(l), Some(r)) if !l.is_empty() && !r.is_empty() => l.eq_ignore_ascii_case(r),
                _ => false,
            };
            let tag_matches = local_release_tag
                .as_deref()
                .map(|t| t.eq_ignore_ascii_case(&tag))
                .unwrap_or(false);
            let up_to_date = exe_exists && same_backend && same_hip && (hash_matches || tag_matches);
            // 统一展示版本号口径：已记录 Release Tag 或哈希与当前 Release 完全一致时，展示对应 Release Tag（如 v0.2.20-poly.13），
            // 避免把内部 CMake 构建号（如 v0.1.66）直接和远端 Release Tag 并排展示造成混淆。
            let display_local_version = if up_to_date {
                Some(tag.clone())
            } else {
                local_release_tag.clone().or(local_version)
            };

            Ok(OfficialEngineRelease {
                engine_type: "polystrata".into(),
                repo: POLYSTRATA_REPO.into(),
                tag,
                release_url,
                local_version: display_local_version,
                local_src_hash,
                local_release_tag,
                match_backend: want_backend,
                match_hip_family: want_hip_family,
                match_asset,
                assets,
                hip_families,
                up_to_date,
            })
        }
        other => Err(format!("不支持官方检查更新的引擎类型：{}", other)),
    }
}

fn ensure_no_running_server(app: &AppHandle) -> Result<(), String> {
    let state = app.state::<ProcessState>();
    let mut guard = state.0.lock().map_err(|_| "进程状态锁已损坏".to_string())?;
    if let Some(managed) = guard.as_mut() {
        let still_running = managed.child.try_wait().map(|w| w.is_none()).unwrap_or(true);
        if still_running {
            return Err("当前有推理服务正在运行，请先在顶部停止服务后再安装或更新引擎".into());
        }
    }
    Ok(())
}

/// 递归复制目录内容到目标目录（覆盖同名文件，保留目标目录中未在源目录出现的文件）。
fn copy_dir_merge(src: &Path, dst: &Path) -> Result<(), String> {
    fs::create_dir_all(dst).map_err(|e| format!("创建目录失败（{}）：{}", dst.display(), e))?;
    for entry in fs::read_dir(src).map_err(|e| format!("读取目录失败（{}）：{}", src.display(), e))? {
        let entry = entry.map_err(|e| e.to_string())?;
        let s = entry.path();
        let d = dst.join(entry.file_name());
        if s.is_dir() {
            copy_dir_merge(&s, &d)?;
        } else if s.is_file() {
            fs::copy(&s, &d).map_err(|e| format!("写入文件失败（{}）：{}", d.display(), e))?;
        }
    }
    Ok(())
}

/// 完整替换子目录：删除旧目录再复制新目录，避免已删除的上游文件残留。
fn replace_dir_clean(src: &Path, dst: &Path) -> Result<(), String> {
    if dst.exists() {
        fs::remove_dir_all(dst).map_err(|e| format!("清理旧目录失败（{}）：{}", dst.display(), e))?;
    }
    copy_dir_merge(src, dst)
}

/// 定位解压目录中的唯一顶层目录（GitHub release/archive zip 通常包裹一层顶层文件夹）。
fn unwrap_single_root(extract_dir: &Path) -> PathBuf {
    let entries: Vec<PathBuf> = fs::read_dir(extract_dir)
        .ok()
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .collect();
    if entries.len() == 1 && entries[0].is_dir() {
        entries[0].clone()
    } else {
        extract_dir.to_path_buf()
    }
}

/// 读取 Basalt v0.8.0+ 依赖清单快照（uv.lock / pyproject.toml），用于判定原地更新后是否需要同步 .venv。
fn read_basalt_dep_snapshot(root: &Path) -> (Option<Vec<u8>>, Option<Vec<u8>>) {
    (
        fs::read(root.join("uv.lock")).ok(),
        fs::read(root.join("pyproject.toml")).ok(),
    )
}

/// 安全覆盖 Basalt 目录：保留 .venv/、basalt_config*.json 及 bin/ 中用户放置的 CUDA/FFmpeg DLL。
pub(crate) fn overlay_basalt_release(src_root: &Path, target_root: &Path) -> Result<bool, String> {
    fs::create_dir_all(target_root)
        .map_err(|e| format!("创建 Basalt 安装目录失败：{}", e))?;
    let old_deps = read_basalt_dep_snapshot(target_root);

    for entry in fs::read_dir(src_root).map_err(|e| format!("读取解压目录失败：{}", e))? {
        let entry = entry.map_err(|e| e.to_string())?;
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        let lower = name_str.to_ascii_lowercase();
        let src_path = entry.path();
        let dst_path = target_root.join(&name);

        // 绝不触碰虚拟环境、git 仓库、用户配置文件
        if matches!(lower.as_str(), ".venv" | "venv" | ".git")
            || (lower.starts_with("basalt_config") && lower.ends_with(".json"))
        {
            continue;
        }
        if src_path.is_dir() {
            if lower == "bin" {
                // bin/ 采用合入覆盖：保留用户放进 bin/ 的 CUDA 13 / FFmpeg DLL
                copy_dir_merge(&src_path, &dst_path)?;
            } else {
                // serve/ tools/ data/ docs/ 整目录同步
                replace_dir_clean(&src_path, &dst_path)?;
            }
        } else if src_path.is_file() {
            fs::copy(&src_path, &dst_path)
                .map_err(|e| format!("复制文件失败（{}）：{}", dst_path.display(), e))?;
        }
    }

    let new_deps = read_basalt_dep_snapshot(target_root);
    Ok(old_deps != new_deps)
}

/// 安全同步 PolyStrata 仓库脚本文件（仅在首次安装或非 Git 目录下执行），保留 .venv、engine-poly、模型与用户配置。
fn overlay_polystrata_source(src_root: &Path, target_root: &Path) -> Result<bool, String> {
    fs::create_dir_all(target_root)
        .map_err(|e| format!("创建 PolyStrata 目录失败：{}", e))?;
    let old_req = fs::read(target_root.join("terminal").join("requirements.txt")).ok();

    for entry in fs::read_dir(src_root).map_err(|e| format!("读取源码解压目录失败：{}", e))? {
        let entry = entry.map_err(|e| e.to_string())?;
        let name = entry.file_name();
        let lower = name.to_string_lossy().to_ascii_lowercase();
        let src_path = entry.path();
        let dst_path = target_root.join(&name);

        if matches!(lower.as_str(), ".git" | ".venv" | "venv" | "models" | "packs" | "mtp") {
            continue;
        }
        if lower == "terminal" && src_path.is_dir() {
            fs::create_dir_all(&dst_path).map_err(|e| e.to_string())?;
            for t_entry in fs::read_dir(&src_path).map_err(|e| e.to_string())? {
                let t_entry = t_entry.map_err(|e| e.to_string())?;
                let t_name = t_entry.file_name();
                let t_lower = t_name.to_string_lossy().to_ascii_lowercase();
                let t_src = t_entry.path();
                let t_dst = dst_path.join(&t_name);
                // 保留运行环境、预编译引擎、用户模型与配置
                if matches!(
                    t_lower.as_str(),
                    ".venv" | "venv" | "python" | "engine-poly" | "engine" | "engine-cuda12" | "engine-feed"
                        | "models" | "packs" | "mtp" | ".strata-mcp" | ".rocm-win"
                ) {
                    continue;
                }
                if t_lower.starts_with("strata-") && (t_lower.ends_with(".json") || t_lower.ends_with(".log")) {
                    continue;
                }
                if t_lower.starts_with("run-") && t_lower.ends_with(".bat") {
                    continue;
                }
                if t_src.is_dir() {
                    replace_dir_clean(&t_src, &t_dst)?;
                } else if t_src.is_file() {
                    fs::copy(&t_src, &t_dst)
                        .map_err(|e| format!("更新 PolyStrata 文件失败（{}）：{}", t_dst.display(), e))?;
                }
            }
        } else if src_path.is_dir() {
            // 仅同步核心目录，跳过 tests/paper/media 等无关大目录以节省磁盘与时间
            if matches!(lower.as_str(), "docs" | "tools" | "engine") {
                replace_dir_clean(&src_path, &dst_path)?;
            }
        } else if src_path.is_file() {
            fs::copy(&src_path, &dst_path)
                .map_err(|e| format!("复制文件失败（{}）：{}", dst_path.display(), e))?;
        }
    }

    let new_req = fs::read(target_root.join("terminal").join("requirements.txt")).ok();
    Ok(old_req != new_req)
}

/// 覆盖安装 PolyStrata 预编译引擎到 terminal/engine-poly。
fn overlay_polystrata_engine(src_dir: &Path, engine_poly_dir: &Path, target_backend: &str) -> Result<(), String> {
    fs::create_dir_all(engine_poly_dir)
        .map_err(|e| format!("创建 engine-poly 目录失败：{}", e))?;
    // 从 HIP 切换回 CUDA 时清理旧的 rocm/ 目录，避免误识别为 HIP
    if target_backend == "cuda" {
        let old_rocm = engine_poly_dir.join("rocm");
        if old_rocm.is_dir() {
            let _ = fs::remove_dir_all(&old_rocm);
        }
        if let Ok(entries) = fs::read_dir(engine_poly_dir) {
            for entry in entries.flatten() {
                let name = entry.file_name().to_string_lossy().to_ascii_lowercase();
                if name.starts_with("amdhip64") && name.ends_with(".dll") {
                    let _ = fs::remove_file(entry.path());
                }
            }
        }
    }

    for entry in fs::read_dir(src_dir).map_err(|e| format!("读取引擎解压目录失败：{}", e))? {
        let entry = entry.map_err(|e| e.to_string())?;
        let s = entry.path();
        let d = engine_poly_dir.join(entry.file_name());
        if s.is_dir() {
            replace_dir_clean(&s, &d)?;
        } else if s.is_file() {
            fs::copy(&s, &d).map_err(|e| format!("替换引擎文件失败（{}）：{}", d.display(), e))?;
        }
    }
    Ok(())
}

fn install_or_update_official_engine_impl(
    app: AppHandle,
    engine_type: String,
    target_dir: Option<String>,
    existing_exe_path: Option<String>,
    backend: Option<String>,
    hip_family: Option<String>,
) -> Result<OfficialEngineInstallResult, String> {
    let cancel = CancelFlag(&OFFICIAL_ENGINE_UPDATE_CANCEL);
    let _guard = CancelGuard(cancel);

    ensure_no_running_server(&app)?;

    let config = read_config(&app)?;
    let network = config.network.clone().unwrap_or_default();
    let client = build_net_client(&network)?;

    match engine_type.as_str() {
        "basalt" => {
            let root = if let Some(exe) = existing_exe_path.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                resolve_basalt_root_from_any(Path::new(exe))
                    .ok_or_else(|| format!("无法解析 Basalt 根目录：{}", exe))?
            } else if let Some(dir) = target_dir.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                PathBuf::from(dir)
            } else {
                app.path()
                    .app_data_dir()
                    .map_err(|e| e.to_string())?
                    .join("engines")
                    .join("basalt")
            };

            let release = check_official_engine_update_impl(
                &app,
                "basalt".into(),
                existing_exe_path.clone(),
                Some("cuda".into()),
                None,
            )?;
            let asset = release
                .match_asset
                .ok_or_else(|| "Basalt 最新 Release 中未找到 Windows x64 构建包".to_string())?;

            let parent = root.parent().unwrap_or(&root);
            let temp_root = parent.join(format!(".basalt_update_{}", now_ms()));
            fs::create_dir_all(&temp_root).map_err(|e| format!("创建临时目录失败：{}", e))?;
            let zip_path = temp_root.join(&asset.file_name);
            let extract_dir = temp_root.join("extract");
            fs::create_dir_all(&extract_dir).map_err(|e| e.to_string())?;

            let result = (|| -> Result<OfficialEngineInstallResult, String> {
                let basalt_label = format!(
                    "正在下载 {}（共 {:.1} MB）",
                    asset.file_name,
                    (asset.size as f64) / (1024.0 * 1024.0)
                );
                stream_download_with_fallback_ex(
                    cancel,
                    &client,
                    &asset.url,
                    &zip_path,
                    &app,
                    (asset.size > 0).then_some(asset.size),
                    Some(&basalt_label),
                )?;
                extract_zip_archive(cancel, &zip_path, &extract_dir, &app)?;

                let unwrapped = unwrap_single_root(&extract_dir);
                if !unwrapped.join("bin").join("basalt.exe").is_file() {
                    return Err("解压包中未找到 bin/basalt.exe，已中止更新".into());
                }

                emit_download_progress(&app, "install", 40, 0, 0, 0, "正在覆盖更新 Basalt（保留 .venv 与配置）");
                let req_changed = overlay_basalt_release(&unwrapped, &root)?;
                write_release_meta(
                    &root,
                    &LocalReleaseMeta {
                        engine_type: "basalt".into(),
                        tag: release.tag.clone(),
                        src_hash: String::new(),
                        backend: "cuda".into(),
                        hip_family: String::new(),
                        updated_at: now_ms(),
                    },
                );

                let exe_path = root.join("bin").join("basalt.exe");
                let detected_ver = probe_basalt_version(&exe_path, &config).unwrap_or_else(|| release.tag.clone());
                let cuda_ver = get_installed_cuda_version(exe_path.parent().unwrap_or(&root))
                    .or_else(|| Some("13".into()));
                let env_status = inspect_engine_env_impl(&app, "basalt", &exe_path.to_string_lossy())?;
                let (needs_env_init, env_reason) = if !env_status.venv_ready {
                    (true, Some("missing_venv".into()))
                } else if req_changed {
                    (true, Some("requirements_changed".into()))
                } else {
                    (false, None)
                };

                emit_download_progress(&app, "done", 100, 0, 0, 0, "Basalt 更新完成");
                Ok(OfficialEngineInstallResult {
                    engine_type: "basalt".into(),
                    root_dir: root.to_string_lossy().to_string(),
                    exe_path: exe_path.to_string_lossy().to_string(),
                    version: detected_ver,
                    backend: "cuda".into(),
                    cuda_version: cuda_ver,
                    hip_family: None,
                    tag: release.tag,
                    needs_env_init,
                    env_reason,
                    env_status,
                })
            })();

            let _ = fs::remove_dir_all(&temp_root);
            result
        }
        "polystrata" => {
            let (root, terminal) = if let Some(exe) = existing_exe_path.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                resolve_polystrata_dirs(Path::new(exe))
                    .ok_or_else(|| format!("无法解析 PolyStrata 目录：{}", exe))?
            } else if let Some(dir) = target_dir.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                let r = PathBuf::from(dir);
                (r.clone(), r.join("terminal"))
            } else {
                let r = app
                    .path()
                    .app_data_dir()
                    .map_err(|e| e.to_string())?
                    .join("engines")
                    .join("polystrata");
                (r.clone(), r.join("terminal"))
            };

            let root_str = root.to_string_lossy().to_string();
            if !root_str.is_ascii() {
                return Err(format!(
                    "PolyStrata 要求安装目录为纯英文路径（不能包含中文或非 ASCII 字符），请重新选择目录：{}",
                    root_str
                ));
            }

            let release = check_official_engine_update_impl(
                &app,
                "polystrata".into(),
                existing_exe_path.clone(),
                backend.clone(),
                hip_family.clone(),
            )?;
            let asset = release.match_asset.ok_or_else(|| {
                format!(
                    "PolyStrata 最新 Release（{}）中未找到匹配 {} 的 Windows 预编译包",
                    release.tag, release.match_backend
                )
            })?;

            let is_git_repo = root.join(".git").exists();
            let has_terminal_server = terminal.join("serve").join("server.py").is_file();
            let need_source_sync = !has_terminal_server || !is_git_repo;

            let parent = root.parent().unwrap_or(&root);
            let temp_root = parent.join(format!(".polystrata_update_{}", now_ms()));
            fs::create_dir_all(&temp_root).map_err(|e| format!("创建临时目录失败：{}", e))?;

            let result = (|| -> Result<OfficialEngineInstallResult, String> {
                let mut req_changed = false;

                // 1) 首次安装或非 Git 目录：同步与该 Release Tag 完全对应的仓库源码（含 START-HERE.bat / terminal/）
                if need_source_sync {
                    let src_url = format!(
                        "https://github.com/{}/archive/refs/tags/{}.zip",
                        POLYSTRATA_REPO, release.tag
                    );
                    let src_zip = temp_root.join(format!("polystrata-src-{}.zip", release.tag));
                    let src_extract = temp_root.join("src_extract");
                    fs::create_dir_all(&src_extract).map_err(|e| e.to_string())?;

                    let src_label = if asset.size > 0 {
                        format!(
                            "步骤 1/2 · 下载 {} 运行框架源码（无总大小，完成后下载 {:.1} MB 预编译引擎）",
                            release.tag,
                            (asset.size as f64) / (1024.0 * 1024.0)
                        )
                    } else {
                        format!("步骤 1/2 · 下载 {} 运行框架源码（GitHub 流式压缩，无总大小）", release.tag)
                    };
                    stream_download_with_fallback_ex(
                        cancel,
                        &client,
                        &src_url,
                        &src_zip,
                        &app,
                        None,
                        Some(&src_label),
                    )?;
                    extract_zip_archive(cancel, &src_zip, &src_extract, &app)?;
                    let unwrapped_src = unwrap_single_root(&src_extract);
                    emit_download_progress(&app, "install", 30, 0, 0, 0, "步骤 1/2 · 正在部署 PolyStrata 运行框架");
                    req_changed = overlay_polystrata_source(&unwrapped_src, &root)?;
                }

                // 2) 下载并解压对应 GPU 预编译引擎到 terminal/engine-poly/
                let eng_zip = temp_root.join(&asset.file_name);
                let eng_extract = temp_root.join("eng_extract");
                fs::create_dir_all(&eng_extract).map_err(|e| e.to_string())?;

                let eng_prefix = if need_source_sync { "步骤 2/2 · " } else { "" };
                let eng_label = if asset.size > 0 {
                    format!(
                        "{}下载预编译引擎 {}（共 {:.1} MB）",
                        eng_prefix,
                        asset.file_name,
                        (asset.size as f64) / (1024.0 * 1024.0)
                    )
                } else {
                    format!("{}下载预编译引擎 {}", eng_prefix, asset.file_name)
                };
                stream_download_with_fallback_ex(
                    cancel,
                    &client,
                    &asset.url,
                    &eng_zip,
                    &app,
                    (asset.size > 0).then_some(asset.size),
                    Some(&eng_label),
                )?;
                extract_zip_archive(cancel, &eng_zip, &eng_extract, &app)?;

                let unwrapped_eng = unwrap_single_root(&eng_extract);
                if !unwrapped_eng.join("strata-poly.exe").is_file() {
                    return Err("预编译引擎包中未找到 strata-poly.exe，已中止更新".into());
                }

                emit_download_progress(&app, "install", 75, 0, 0, 0, "正在替换 terminal/engine-poly 预编译引擎");
                let engine_poly_dir = terminal.join("engine-poly");
                overlay_polystrata_engine(&unwrapped_eng, &engine_poly_dir, &release.match_backend)?;

                let meta = LocalReleaseMeta {
                    engine_type: "polystrata".into(),
                    tag: release.tag.clone(),
                    src_hash: asset.src_hash.clone(),
                    backend: release.match_backend.clone(),
                    hip_family: release.match_hip_family.clone(),
                    updated_at: now_ms(),
                };
                write_release_meta(&root, &meta);
                write_release_meta(&engine_poly_dir, &meta);

                let exe_path = engine_poly_dir.join("strata-poly.exe");
                let build = read_polystrata_build_json(&engine_poly_dir);
                // 优先返回官方 Release Tag（如 v0.2.20-poly.13），确保本地版本与官方最新版本口径统一
                let version = if !release.tag.trim().is_empty() {
                    release.tag.clone()
                } else {
                    build.version.unwrap_or_else(|| "PolyStrata".into())
                };
                let cuda_ver = if release.match_backend == "cuda" {
                    build.cuda.or_else(|| Some("13".into()))
                } else {
                    None
                };

                let env_status = inspect_engine_env_impl(&app, "polystrata", &exe_path.to_string_lossy())?;
                let (needs_env_init, env_reason) = if !env_status.venv_ready {
                    (true, Some("missing_venv".into()))
                } else if req_changed {
                    (true, Some("requirements_changed".into()))
                } else if is_git_repo {
                    // Git 仓库已更新引擎二进制，提示可按需运行 UPDATE.bat 同步脚本（不强制阻塞）
                    (false, None)
                } else {
                    (false, None)
                };

                emit_download_progress(&app, "done", 100, 0, 0, 0, "PolyStrata 更新完成");
                Ok(OfficialEngineInstallResult {
                    engine_type: "polystrata".into(),
                    root_dir: root_str,
                    exe_path: exe_path.to_string_lossy().to_string(),
                    version,
                    backend: release.match_backend,
                    cuda_version: cuda_ver,
                    hip_family: if release.match_hip_family.is_empty() {
                        None
                    } else {
                        Some(release.match_hip_family)
                    },
                    tag: release.tag,
                    needs_env_init,
                    env_reason,
                    env_status,
                })
            })();

            let _ = fs::remove_dir_all(&temp_root);
            result
        }
        other => Err(format!("不支持官方安装或更新的引擎类型：{}", other)),
    }
}

/// 构造代理环境变量语句（继承 CookLLM 的手动代理设置，避免终端内 pip / START-HERE 断网）。
fn build_proxy_cmd_lines(config: &AppConfig) -> String {
    let Some(net) = config.network.as_ref() else {
        return String::new();
    };
    if net.proxy_mode == "manual" {
        let url = net.proxy_url.trim();
        if !url.is_empty() {
            let safe = url.replace('"', "").replace('&', "").replace('|', "").replace('>', "").replace('<', "");
            return format!(
                "set \"HTTP_PROXY={0}\"\r\nset \"HTTPS_PROXY={0}\"\r\nset \"http_proxy={0}\"\r\nset \"https_proxy={0}\"\r\n",
                safe
            );
        }
    }
    String::new()
}

/// 在可见 Windows 终端窗口中启动官方初始化或更新脚本（不阻塞 CookLLM 主界面）。
fn launch_engine_env_init_impl(
    app: &AppHandle,
    engine_type: &str,
    root_dir: &str,
    mode: &str,
) -> Result<(), String> {
    #[cfg(not(windows))]
    {
        let _ = (app, engine_type, root_dir, mode);
        return Err("终端初始化脚本目前仅支持 Windows 平台".into());
    }

    #[cfg(windows)]
    {
        let root = PathBuf::from(root_dir.trim());
        if !root.is_dir() {
            return Err(format!("目录不存在：{}", root.display()));
        }
        let config = read_config(app)?;
        let proxy_lines = build_proxy_cmd_lines(&config);
        let root_escaped = root.to_string_lossy().replace('%', "%%");

        let (title, body) = match (engine_type, mode) {
            ("basalt", "basalt_venv") => (
                "CookLLM - Basalt Environment Setup",
                format!(
                    "cd /d \"{root}\"\r\n\
echo ============================================================\r\n\
echo   CookLLM - Basalt Official Python Environment Init\r\n\
echo   Directory: {root}\r\n\
echo ============================================================\r\n\
echo.\r\n\
where uv >nul 2>nul\r\n\
if not errorlevel 1 (\r\n\
  echo [uv] Syncing .venv via official command: uv sync --locked --inexact\r\n\
  uv sync --locked --inexact\r\n\
  if not errorlevel 1 (\r\n\
    echo.\r\n\
    echo [OK] Basalt Python environment is ready! You can return to CookLLM and click Re-check.\r\n\
    pause\r\n\
    exit /b 0\r\n\
  )\r\n\
  echo [WARN] uv sync failed, falling back to Python 3.12+ venv + pip...\r\n\
)\r\n\
set \"PY_CMD=\"\r\n\
py -3.12 -c \"import sys; sys.exit(0 if sys.version_info >= (3, 12) and sys.maxsize > 2**32 else 1)\" >nul 2>nul && set \"PY_CMD=py -3.12\"\r\n\
if not defined PY_CMD (py -3 -c \"import sys; sys.exit(0 if sys.version_info >= (3, 12) and sys.maxsize > 2**32 else 1)\" >nul 2>nul && set \"PY_CMD=py -3\")\r\n\
if not defined PY_CMD (python -c \"import sys; sys.exit(0 if sys.version_info >= (3, 12) and sys.maxsize > 2**32 else 1)\" >nul 2>nul && set \"PY_CMD=python\")\r\n\
if not defined PY_CMD (if exist \"%LOCALAPPDATA%\\Programs\\Python\\Python312\\python.exe\" set \"PY_CMD=\\\"%LOCALAPPDATA%\\Programs\\Python\\Python312\\python.exe\\\"\")\r\n\
if not defined PY_CMD (if exist \"%LOCALAPPDATA%\\Programs\\Python\\Python313\\python.exe\" set \"PY_CMD=\\\"%LOCALAPPDATA%\\Programs\\Python\\Python313\\python.exe\\\"\")\r\n\
if not defined PY_CMD (\r\n\
  echo [ERROR] Python 3.12+ ^(64-bit^) not found.\r\n\
  echo Trying winget install Python.Python.3.12 ...\r\n\
  where winget >nul 2>nul && winget install -e --id Python.Python.3.12 --scope user --source winget --accept-package-agreements --accept-source-agreements\r\n\
  py -3.12 -c \"import sys; sys.exit(0)\" >nul 2>nul && set \"PY_CMD=py -3.12\"\r\n\
  if not defined PY_CMD (if exist \"%LOCALAPPDATA%\\Programs\\Python\\Python312\\python.exe\" set \"PY_CMD=\\\"%LOCALAPPDATA%\\Programs\\Python\\Python312\\python.exe\\\"\")\r\n\
)\r\n\
if not defined PY_CMD (\r\n\
  echo [FAILED] Please install uv ^(https://docs.astral.sh/uv/^) or 64-bit Python 3.12+ and re-run.\r\n\
  pause\r\n\
  exit /b 1\r\n\
)\r\n\
if not exist \".venv\\Scripts\\python.exe\" (\r\n\
  echo [1/2] Creating virtual environment: %PY_CMD% -m venv .venv\r\n\
  %PY_CMD% -m venv .venv\r\n\
  if errorlevel 1 (\r\n\
    echo [FAILED] Failed to create .venv\r\n\
    pause\r\n\
    exit /b 1\r\n\
  )\r\n\
) else (\r\n\
  echo [1/2] Found existing .venv, skipping creation.\r\n\
)\r\n\
echo [2/2] Installing dependencies from pyproject.toml...\r\n\
\".venv\\Scripts\\python.exe\" -c \"import tomllib, subprocess, sys; deps = tomllib.load(open('pyproject.toml', 'rb'))['project']['dependencies']; subprocess.check_call([sys.executable, '-m', 'pip', 'install', *deps])\"\r\n\
if errorlevel 1 (\r\n\
  echo.\r\n\
  echo [FAILED] Dependency install failed. Please check network/proxy and retry.\r\n\
  pause\r\n\
  exit /b 1\r\n\
)\r\n\
echo.\r\n\
echo [OK] Basalt Python environment is ready! You can return to CookLLM and click Re-check.\r\n\
pause\r\n",
                    root = root_escaped
                ),
            ),
            ("polystrata", "polystrata_start_here") => {
                if !root.join("START-HERE.bat").is_file() {
                    return Err("未在该目录中找到 START-HERE.bat".into());
                }
                (
                    "CookLLM - PolyStrata START-HERE.bat",
                    format!(
                        "cd /d \"{root}\"\r\ncall \"START-HERE.bat\"\r\necho.\r\necho Done. You can return to CookLLM and click Re-check.\r\npause\r\n",
                        root = root_escaped
                    ),
                )
            }
            ("polystrata", "polystrata_update_bat") => {
                if !root.join("UPDATE.bat").is_file() {
                    return Err("未在该目录中找到 UPDATE.bat".into());
                }
                (
                    "CookLLM - PolyStrata UPDATE.bat",
                    format!(
                        "cd /d \"{root}\"\r\ncall \"UPDATE.bat\"\r\necho.\r\necho Done. You can return to CookLLM and click Re-check.\r\npause\r\n",
                        root = root_escaped
                    ),
                )
            }
            ("polystrata", "polystrata_venv_only") => {
                let term_dir = if root.join("terminal").is_dir() {
                    root.join("terminal")
                } else {
                    root.clone()
                };
                let term_escaped = term_dir.to_string_lossy().replace('%', "%%");
                let is_hip = is_polystrata_hip_dir(&term_dir.join("engine-poly"));
                let cuda_step = if is_hip {
                    "echo [3/3] AMD HIP build detected, skipping NVIDIA CUDA pip wheels.\r\n".to_string()
                } else {
                    "echo [3/3] Installing CUDA 13 runtime wheels (nvidia-cublas / nvidia-cuda-runtime)...\r\n\".venv\\Scripts\\python.exe\" -m pip install nvidia-cublas==13.0.2.14 nvidia-cuda-runtime==13.0.96\r\n".to_string()
                };
                (
                    "CookLLM - PolyStrata Environment Init",
                    format!(
                        "cd /d \"{term}\"\r\n\
echo ============================================================\r\n\
echo   CookLLM - PolyStrata Python Environment Init ^(No Model Download^)\r\n\
echo   Directory: {term}\r\n\
echo ============================================================\r\n\
echo.\r\n\
set \"PY_CMD=\"\r\n\
py -3.12 -c \"import sys; sys.exit(0 if sys.version_info >= (3, 10) and sys.maxsize > 2**32 else 1)\" >nul 2>nul && set \"PY_CMD=py -3.12\"\r\n\
if not defined PY_CMD (py -3 -c \"import sys; sys.exit(0 if sys.version_info >= (3, 10) and sys.maxsize > 2**32 else 1)\" >nul 2>nul && set \"PY_CMD=py -3\")\r\n\
if not defined PY_CMD (python -c \"import sys; sys.exit(0 if sys.version_info >= (3, 10) and sys.maxsize > 2**32 else 1)\" >nul 2>nul && set \"PY_CMD=python\")\r\n\
if not defined PY_CMD (if exist \"%LOCALAPPDATA%\\Programs\\Python\\Python312\\python.exe\" set \"PY_CMD=\\\"%LOCALAPPDATA%\\Programs\\Python\\Python312\\python.exe\\\"\")\r\n\
if not defined PY_CMD (\r\n\
  echo Python 3.10+ not found. Installing Python 3.12 for current user...\r\n\
  where winget >nul 2>nul && winget install -e --id Python.Python.3.12 --scope user --silent --source winget --accept-package-agreements --accept-source-agreements --disable-interactivity\r\n\
  py -3.12 -c \"import sys; sys.exit(0)\" >nul 2>nul && set \"PY_CMD=py -3.12\"\r\n\
  if not defined PY_CMD (if exist \"%LOCALAPPDATA%\\Programs\\Python\\Python312\\python.exe\" set \"PY_CMD=\\\"%LOCALAPPDATA%\\Programs\\Python\\Python312\\python.exe\\\"\")\r\n\
)\r\n\
if not defined PY_CMD (\r\n\
  echo [FAILED] Python 3.12 could not be installed automatically. Please run START-HERE.bat or install Python 3.12 manually.\r\n\
  pause\r\n\
  exit /b 1\r\n\
)\r\n\
if not exist \".venv\\Scripts\\python.exe\" (\r\n\
  echo [1/3] Creating virtual environment: %PY_CMD% -m venv .venv\r\n\
  %PY_CMD% -m venv .venv\r\n\
  if errorlevel 1 (\r\n\
    echo [FAILED] Failed to create terminal\\.venv\r\n\
    pause\r\n\
    exit /b 1\r\n\
  )\r\n\
) else (\r\n\
  echo [1/3] Found existing terminal\\.venv, skipping creation.\r\n\
)\r\n\
echo [2/3] Installing dependencies: .venv\\Scripts\\pip install -r requirements.txt\r\n\
\".venv\\Scripts\\python.exe\" -m pip install -r requirements.txt\r\n\
if errorlevel 1 (\r\n\
  echo [FAILED] pip install -r requirements.txt failed.\r\n\
  pause\r\n\
  exit /b 1\r\n\
)\r\n\
{cuda_step}\
echo.\r\n\
echo [OK] PolyStrata environment is ready! You can return to CookLLM and click Re-check.\r\n\
pause\r\n",
                        term = term_escaped,
                        cuda_step = cuda_step
                    ),
                )
            }
            _ => return Err(format!("不支持的初始化模式：{}/{}", engine_type, mode)),
        };

        let script_path = std::env::temp_dir().join(format!("cookllm_env_init_{}_{}.cmd", engine_type, now_ms()));
        let content = format!(
            "@echo off\r\nsetlocal\r\nchcp 65001 >nul\r\nset \"PYTHONUTF8=1\"\r\ntitle {title}\r\n{proxy}{body}",
            title = title,
            proxy = proxy_lines,
            body = body
        );
        fs::write(&script_path, content).map_err(|e| format!("生成初始化脚本失败：{}", e))?;

        use std::os::windows::process::CommandExt;
        const CREATE_NEW_CONSOLE: u32 = 0x00000010;
        Command::new("cmd.exe")
            .args(["/C", &script_path.to_string_lossy()])
            .creation_flags(CREATE_NEW_CONSOLE)
            .spawn()
            .map_err(|e| format!("启动终端窗口失败：{}", e))?;
        Ok(())
    }
}

/* ==================== Tauri Commands ==================== */

#[tauri::command]
pub(crate) async fn check_official_engine_update(
    app: AppHandle,
    engine_type: String,
    target_path: Option<String>,
    backend: Option<String>,
    hip_family: Option<String>,
) -> Result<OfficialEngineRelease, String> {
    tauri::async_runtime::spawn_blocking(move || {
        check_official_engine_update_impl(&app, engine_type, target_path, backend, hip_family)
    })
    .await
    .map_err(|e| format!("检查引擎更新中断：{}", e))?
}

#[tauri::command]
pub(crate) async fn install_or_update_official_engine(
    app: AppHandle,
    engine_type: String,
    target_dir: Option<String>,
    existing_exe_path: Option<String>,
    backend: Option<String>,
    hip_family: Option<String>,
) -> Result<OfficialEngineInstallResult, String> {
    tauri::async_runtime::spawn_blocking(move || {
        install_or_update_official_engine_impl(
            app,
            engine_type,
            target_dir,
            existing_exe_path,
            backend,
            hip_family,
        )
    })
    .await
    .map_err(|e| format!("安装或更新引擎中断：{}", e))?
}

#[tauri::command]
pub(crate) fn cancel_official_engine_update() -> Result<(), String> {
    CancelFlag(&OFFICIAL_ENGINE_UPDATE_CANCEL).cancel();
    Ok(())
}

#[tauri::command]
pub(crate) async fn inspect_engine_env(
    app: AppHandle,
    engine_type: String,
    path: String,
) -> Result<EngineEnvStatus, String> {
    tauri::async_runtime::spawn_blocking(move || inspect_engine_env_impl(&app, &engine_type, &path))
        .await
        .map_err(|e| format!("检测引擎环境中断：{}", e))?
}

#[tauri::command]
pub(crate) async fn launch_engine_env_init(
    app: AppHandle,
    engine_type: String,
    root_dir: String,
    mode: String,
) -> Result<(), String> {
    tauri::async_runtime::spawn_blocking(move || {
        launch_engine_env_init_impl(&app, &engine_type, &root_dir, &mode)
    })
    .await
    .map_err(|e| format!("启动环境初始化中断：{}", e))?
}

/// 异步弹出目录选择器，用于官方首次安装时选择目标目录（自动拼接默认子目录，如 Basalt / PolyStrata）。
#[tauri::command]
pub(crate) async fn pick_official_engine_install_dir(
    app: AppHandle,
    engine_type: String,
) -> Result<String, String> {
    let title = match engine_type.as_str() {
        "llamacpp" => "选择 llama.cpp 安装目录（将在所选目录中部署）",
        "basalt" => "选择 Basalt 安装目录（将在所选目录中部署）",
        "polystrata" => "选择 PolyStrata 安装目录（必须为纯英文路径）",
        _ => "选择引擎安装目录",
    };
    let picked = tauri::async_runtime::spawn_blocking(move || {
        app.dialog().file().set_title(title).blocking_pick_folder()
    })
    .await
    .map_err(|e| format!("打开目录选择框失败：{}", e))?;

    let Some(folder) = picked else {
        return Ok(String::new());
    };
    let path = folder.into_path().map_err(|e| e.to_string())?;
    let path_str = path.to_string_lossy().to_string();
    if engine_type == "polystrata" && !path_str.is_ascii() {
        return Err(format!(
            "PolyStrata 要求纯英文安装路径（不能包含中文或非 ASCII 字符），请重新选择目录：{}",
            path_str
        ));
    }
    Ok(path_str)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn semver_up_to_date_handles_dev_suffixes() {
        assert!(is_semver_up_to_date("v0.7.3", "v0.7.3"));
        assert!(is_semver_up_to_date("v0.7.3-9-g4d9388d", "v0.7.3"));
        assert!(is_semver_up_to_date("v0.7.4", "v0.7.3"));
        assert!(!is_semver_up_to_date("v0.7.2", "v0.7.3"));
        assert!(!is_semver_up_to_date("v0.6.9", "v0.7.0"));
    }

    #[test]
    fn parses_basalt_windows_x64_only() {
        let rel = serde_json::json!({
            "assets": [
                { "name": "basalt-v0.7.3-windows-x64.zip", "browser_download_url": "https://example/win-x64.zip", "size": 100 },
                { "name": "basalt-v0.7.3-windows-arm64.zip", "browser_download_url": "https://example/win-arm64.zip", "size": 90 },
                { "name": "basalt-v0.7.3-linux-x64.tar.gz", "browser_download_url": "https://example/linux.tar.gz", "size": 80 }
            ]
        });
        let assets = parse_basalt_win_assets(&rel);
        assert_eq!(assets.len(), 1);
        assert_eq!(assets[0].file_name, "basalt-v0.7.3-windows-x64.zip");
        assert_eq!(assets[0].backend, "cuda");
    }

    #[test]
    fn parses_polystrata_cuda_and_hip_assets() {
        let rel = serde_json::json!({
            "assets": [
                { "name": "strata-poly-windows-x64-3a6089fcbb7c60ba.zip", "browser_download_url": "https://example/cuda.zip", "size": 115 },
                { "name": "strata-poly-windows-x64-hip-rdna4-71eddb27e6111acd.zip", "browser_download_url": "https://example/rdna4.zip", "size": 534 },
                { "name": "strata-poly-windows-x64-hip-igpu-71eddb27e6111acd.zip", "browser_download_url": "https://example/igpu.zip", "size": 155 },
                { "name": "strata-poly-linux-x64-cuda13-3a6089fcbb7c60ba.tar.gz", "browser_download_url": "https://example/linux.tar.gz", "size": 116 }
            ]
        });
        let assets = parse_polystrata_win_assets(&rel);
        assert_eq!(assets.len(), 3);
        let cuda = assets.iter().find(|a| a.backend == "cuda").unwrap();
        assert_eq!(cuda.src_hash, "3a6089fcbb7c60ba");
        let rdna4 = assets.iter().find(|a| a.hip_family == "rdna4").unwrap();
        assert_eq!(rdna4.backend, "hip");
        assert_eq!(rdna4.src_hash, "71eddb27e6111acd");
    }

    #[test]
    fn infers_hip_family_from_gfx_archs() {
        assert_eq!(infer_hip_family_from_archs(&["gfx1201".into()]), Some("rdna4".into()));
        assert_eq!(infer_hip_family_from_archs(&["gfx1100".into()]), Some("rdna3".into()));
        assert_eq!(infer_hip_family_from_archs(&["gfx1151".into()]), Some("igpu".into()));
        assert_eq!(infer_hip_family_from_archs(&["gfx1030".into()]), Some("rdna2".into()));
        assert_eq!(infer_hip_family_from_archs(&["gfx1010".into()]), Some("rdna1".into()));
    }

    #[test]
    fn basalt_overlay_preserves_venv_config_and_custom_dlls() {
        let tmp = std::env::temp_dir().join(format!("cookllm_basalt_overlay_test_{}", now_ms()));
        let src = tmp.join("src");
        let dst = tmp.join("dst");
        fs::create_dir_all(src.join("bin")).unwrap();
        fs::create_dir_all(src.join("serve")).unwrap();
        fs::write(src.join("bin").join("basalt.exe"), b"new_exe").unwrap();
        fs::write(src.join("serve").join("server.py"), b"new_server").unwrap();
        fs::write(src.join("pyproject.toml"), b"[project]\ndependencies = [\"numpy==2.5.3\"]\n").unwrap();
        fs::write(src.join("uv.lock"), b"version = 1\n# new\n").unwrap();

        fs::create_dir_all(dst.join("bin")).unwrap();
        fs::create_dir_all(dst.join(".venv").join("Scripts")).unwrap();
        fs::create_dir_all(dst.join("serve")).unwrap();
        fs::write(dst.join("bin").join("basalt.exe"), b"old_exe").unwrap();
        fs::write(dst.join("bin").join("cublas64_13.dll"), b"cuda_dll").unwrap();
        fs::write(dst.join(".venv").join("Scripts").join("python.exe"), b"py").unwrap();
        fs::write(dst.join("basalt_config.json"), b"{}").unwrap();
        fs::write(dst.join("serve").join("stale.py"), b"stale").unwrap();
        fs::write(dst.join("pyproject.toml"), b"[project]\ndependencies = [\"numpy==2.5.0\"]\n").unwrap();
        fs::write(dst.join("uv.lock"), b"version = 1\n# old\n").unwrap();

        let req_changed = overlay_basalt_release(&src, &dst).unwrap();
        assert!(req_changed);
        assert_eq!(fs::read(dst.join("bin").join("basalt.exe")).unwrap(), b"new_exe");
        assert_eq!(fs::read(dst.join("bin").join("cublas64_13.dll")).unwrap(), b"cuda_dll");
        assert!(dst.join(".venv").join("Scripts").join("python.exe").is_file());
        assert!(dst.join("basalt_config.json").is_file());
        assert!(!dst.join("serve").join("stale.py").exists());
        assert_eq!(fs::read(dst.join("serve").join("server.py")).unwrap(), b"new_server");

        let _ = fs::remove_dir_all(&tmp);
    }
}
