use serde::{Deserialize, Serialize};
use std::{
    fs,
    io::{BufRead, BufReader},
    path::Path,
    process::{Child, Command, Stdio},
    sync::Mutex,
};

use tauri::{AppHandle, Emitter, Manager, State};

use crate::config::{read_config, AppConfig};
use crate::server_args::{build_server_launch, RequestLogTail};
use crate::webui_proxy::WebuiProxy;
use crate::{
    get_tray_state, now_ms, set_tray_state, update_tray_status, TrayServerState,
    TRAY_PULSE_GENERATION,
};

#[derive(Debug, Clone, Default, Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct ServerStatus {
    pub(crate) running: bool,
    /// 引擎 HTTP 接口已确认可服务（由启动探测线程在首次就绪时置位）；`running` 仅表示进程存活。
    pub(crate) ready: bool,
    pub(crate) pid: Option<u32>,
    pub(crate) port: Option<u16>,
    pub(crate) model_id: Option<String>,
    model_name: Option<String>,
    pub(crate) profile_id: Option<String>,
    profile_name: Option<String>,
    started_at: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    engine_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    engine_backend: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    engine_type: Option<String>,
    /// 本机 WebUI 代理端口（API Key 补鉴权 / NInfer 运行时 WebUI 托管）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) webui_port: Option<u16>,
}

#[derive(Debug, Clone, Serialize)]
struct LogPayload {
    stream: String,
    line: String,
    timestamp: u64,
}

pub(crate) struct ManagedProcess {
    pub(crate) child: Child,
    /// Windows Job Object：自动覆盖整棵后代进程树（含跨跳板 / 重挂孤儿后代，如 python.exe -> basalt.exe / strata-poly.exe）
    #[cfg(windows)]
    job: Option<win_proc_tree::ProcessJob>,
    pub(crate) status: ServerStatus,
    /// NInfer --request-log-jsonl 增量 tail 读取游标（None = 未开启结构化请求日志）
    request_log: Option<RequestLogTail>,
    /// API Key 鉴权代理：随服务停止 / 异常退出自动释放
    #[allow(dead_code)] // 仅依赖 Drop 关闭代理，无需读取该字段
    webui_proxy: Option<WebuiProxy>,
    /// 运行时 WebUI 资源状态：保留 Arc 供「重新准备」按钮再次触发后台下载
    webui_ui: Option<std::sync::Arc<crate::webui_proxy::UiState>>,
}

/// 本进程托管的 llama-server；None 表示未运行。
#[derive(Default)]
pub(crate) struct ProcessState(pub(crate) Mutex<Option<ManagedProcess>>);

pub(crate) fn emit_log(app: &AppHandle, stream: &str, line: impl Into<String>) {
    let _ = app.emit("llama-log", LogPayload { stream: stream.into(), line: line.into(), timestamp: now_ms() });
}

/// 服务生命周期广播（事件名 server-lifecycle）：托盘或主界面任一侧发生
/// 启动（starting）/ 真正就绪（ready）/ 主动停止（stopped）/ 启动失败与意外退出（failed）时通知前端，
/// 使主界面与托盘操作严格同步：启动过渡动画、异常标记清除、主动停止绝不误判为「服务异常」。
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct ServerLifecyclePayload {
    phase: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    status: Option<ServerStatus>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
}

fn emit_server_lifecycle(app: &AppHandle, phase: &str, status: Option<ServerStatus>, error: Option<String>) {
    let _ = app.emit("server-lifecycle", ServerLifecyclePayload { phase: phase.to_string(), status, error });
}

/// 引擎就绪探测结果
#[derive(Debug, Clone, PartialEq, Eq)]
enum ProbeVerdict {
    Pending,
    Ready,
    Failed(String),
}

/// 引擎 HTTP 就绪探测（llama.cpp / NInfer / PolyStrata）：
/// llama.cpp 系服务在模型/CUDA graph 加载完成前对 /health 返回 503，只有真正可服务时才回 200。
/// 未实现 /health 的引擎（NInfer）回退到 OpenAI 兼容的 /v1/models。
/// 仅靠 TCP 可连接无法判断就绪（端口在权重加载前就已监听），必须走 HTTP 语义。
pub(crate) fn http_probe_ready(port: u16, api_key: Option<&str>) -> bool {
    use std::{
        io::{Read, Write},
        net::{SocketAddr, TcpStream},
        time::Duration,
    };

    let get_status = |path: &str| -> Option<u16> {
        let mut stream = TcpStream::connect_timeout(
            &SocketAddr::from(([127, 0, 0, 1], port)),
            Duration::from_millis(400),
        )
        .ok()?;
        stream.set_write_timeout(Some(Duration::from_millis(800))).ok()?;
        stream.set_read_timeout(Some(Duration::from_millis(800))).ok()?;
        let auth_header = api_key
            .map(str::trim)
            .filter(|k| !k.is_empty())
            .map(|k| format!("Authorization: Bearer {k}\r\n"))
            .unwrap_or_default();
        stream
            .write_all(
                format!(
                    "GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n{auth_header}Connection: close\r\n\r\n"
                )
                .as_bytes(),
            )
            .ok()?;
        // 读到首行行尾即可判定状态码，避免等待整个响应体
        let mut buf = Vec::with_capacity(128);
        let mut chunk = [0u8; 64];
        while buf.len() < 128 {
            let n = stream.read(&mut chunk).ok()?;
            if n == 0 {
                break;
            }
            buf.extend_from_slice(&chunk[..n]);
            if buf.windows(2).any(|w| w == b"\r\n") {
                break;
            }
        }
        std::str::from_utf8(&buf).ok()?.split_whitespace().nth(1)?.parse::<u16>().ok()
    };

    match get_status("/health") {
        Some(200) => true,
        // 404/405：引擎未实现 /health，改用模型列表接口判断是否已可对外服务
        Some(404) | Some(405) => get_status("/v1/models") == Some(200),
        _ => false,
    }
}

fn basalt_is_pending_status(s: &str) -> bool {
    let lower = s.trim().to_ascii_lowercase();
    matches!(
        lower.as_str(),
        "starting"
            | "loading"
            | "initializing"
            | "init"
            | "warming"
            | "warmup"
            | "checking"
            | "unloading"
            | "pending"
            | "switching"
            | "swapping"
            | "booting"
    ) || lower.contains("loading")
        || lower.starts_with("starting")
}

fn basalt_is_loaded_status(s: &str) -> bool {
    matches!(
        s.trim().to_ascii_lowercase().as_str(),
        "loaded" | "ready" | "ok" | "running" | "healthy" | "idle" | "active"
    )
}

fn basalt_is_failed_status(s: &str) -> bool {
    matches!(
        s.trim().to_ascii_lowercase().as_str(),
        "failed" | "error" | "crashed" | "exited" | "dead"
    )
}

fn basalt_extract_status_str(obj: &serde_json::Value) -> Option<&str> {
    for key in ["status", "state"] {
        if let Some(val) = obj.get(key) {
            if let Some(s) = val.as_str() {
                return Some(s);
            }
            if let Some(s) = val.get("value").and_then(|v| v.as_str()) {
                return Some(s);
            }
            if let Some(s) = val.get("state").and_then(|v| v.as_str()) {
                return Some(s);
            }
        }
    }
    None
}

fn basalt_has_active_load(obj: &serde_json::Value) -> bool {
    let Some(load) = obj.get("load").and_then(|v| v.as_object()) else {
        return false;
    };
    if load.get("active").and_then(|v| v.as_bool()) == Some(true)
        || load.get("loading").and_then(|v| v.as_bool()) == Some(true)
        || load.get("done").and_then(|v| v.as_bool()) == Some(false)
        || load.get("complete").and_then(|v| v.as_bool()) == Some(false)
    {
        return true;
    }
    if let Some(pct) = load.get("percent").or_else(|| load.get("pct")).and_then(|v| v.as_f64()) {
        if pct < 99.9 {
            return true;
        }
    }
    if let (Some(loaded), Some(total)) = (
        load.get("gib").or_else(|| load.get("loaded_bytes")).and_then(|v| v.as_f64()),
        load.get("total_gib").or_else(|| load.get("total_bytes")).and_then(|v| v.as_f64()),
    ) {
        if total > 0.0 && loaded + 1e-3 < total {
            return true;
        }
    }
    if let Some(stage) = load.get("stage").or_else(|| load.get("phase")).and_then(|v| v.as_str()) {
        if !stage.trim().is_empty() && !basalt_is_loaded_status(stage) && !stage.eq_ignore_ascii_case("done") && !stage.eq_ignore_ascii_case("complete") {
            return true;
        }
    }
    false
}

#[derive(Default)]
struct BasaltModelListCheck {
    total: usize,
    has_lifecycle_field: bool,
    has_pending: bool,
    has_loaded: bool,
    failed_count: usize,
    unloaded_count: usize,
    failed_reason: Option<String>,
}

fn inspect_basalt_models_value(val: &serde_json::Value) -> BasaltModelListCheck {
    let mut check = BasaltModelListCheck::default();
    let entries: Vec<&serde_json::Value> = if let Some(arr) = val.as_array() {
        arr.iter().collect()
    } else if let Some(map) = val.as_object() {
        map.values().collect()
    } else {
        return check;
    };

    for item in entries {
        if !item.is_object() {
            continue;
        }
        check.total += 1;
        if basalt_has_active_load(item)
            || item.get("loading").and_then(|v| v.as_bool()) == Some(true)
            || item.get("starting").and_then(|v| v.as_bool()) == Some(true)
        {
            check.has_lifecycle_field = true;
            check.has_pending = true;
            continue;
        }
        if let Some(loaded_flag) = item.get("loaded").and_then(|v| v.as_bool()) {
            check.has_lifecycle_field = true;
            if loaded_flag {
                check.has_loaded = true;
            } else {
                check.has_pending = true;
            }
        }
        if let Some(status_str) = basalt_extract_status_str(item) {
            check.has_lifecycle_field = true;
            if basalt_is_pending_status(status_str) {
                check.has_pending = true;
            } else if basalt_is_failed_status(status_str) {
                check.failed_count += 1;
                if check.failed_reason.is_none() {
                    check.failed_reason = item
                        .get("error")
                        .or_else(|| item.get("reason"))
                        .or_else(|| item.get("message"))
                        .and_then(|v| v.as_str())
                        .map(|s| s.trim().to_string())
                        .filter(|s| !s.is_empty());
                }
            } else if status_str.trim().eq_ignore_ascii_case("unloaded")
                || status_str.trim().eq_ignore_ascii_case("parked")
                || status_str.trim().eq_ignore_ascii_case("sleeping")
            {
                check.unloaded_count += 1;
            } else if basalt_is_loaded_status(status_str) {
                check.has_loaded = true;
            }
        }
    }
    check
}

fn inspect_basalt_container(body: &serde_json::Value) -> Option<ProbeVerdict> {
    if basalt_has_active_load(body)
        || body.get("loading").and_then(|v| v.as_bool()) == Some(true)
        || body.get("starting").and_then(|v| v.as_bool()) == Some(true)
        || body.get("ready").and_then(|v| v.as_bool()) == Some(false)
        || body.get("loaded").and_then(|v| v.as_bool()) == Some(false)
        || body.get("ok").and_then(|v| v.as_bool()) == Some(false)
    {
        return Some(ProbeVerdict::Pending);
    }
    if let Some(status_str) = basalt_extract_status_str(body) {
        if basalt_is_pending_status(status_str) {
            return Some(ProbeVerdict::Pending);
        }
        if basalt_is_failed_status(status_str) {
            let reason = body
                .get("error")
                .or_else(|| body.get("message"))
                .and_then(|v| v.as_str())
                .map(|s| format!("Basalt 模型加载失败：{s}"))
                .unwrap_or_else(|| "Basalt 模型加载失败，请查看日志".to_string());
            return Some(ProbeVerdict::Failed(reason));
        }
    }
    if body
        .get("vram")
        .and_then(|v| v.get("pending"))
        .and_then(|v| v.as_bool())
        == Some(true)
    {
        return Some(ProbeVerdict::Pending);
    }
    if let Some(engine) = body.get("engine").filter(|v| v.is_object()) {
        if let Some(verdict) = inspect_basalt_container(engine) {
            return Some(verdict);
        }
    }
    None
}

/// 综合评估 Basalt 四个本机状态端点（/health、/v1/status、/v1/models、/slots）。
/// Basalt 前端 `serve.server` 会先绑定端口并立即返回 HTTP 200，但此时 `basalt.exe` 仍在后台校验并加载权重；
/// 必须确认所有加载/启动状态均已结束且模型进入 `loaded`（而非仅看 HTTP 200），才判定为真正就绪。
fn evaluate_basalt_probe(
    health: Option<(u16, Option<&serde_json::Value>)>,
    v1_status: Option<(u16, Option<&serde_json::Value>)>,
    v1_models: Option<(u16, Option<&serde_json::Value>)>,
    slots: Option<(u16, Option<&serde_json::Value>)>,
) -> ProbeVerdict {
    if health.is_none() && v1_status.is_none() && v1_models.is_none() {
        return ProbeVerdict::Pending;
    }

    // 任一核心端点返回 503 表示引擎仍在加载/初始化中
    for resp in [&health, &v1_status, &v1_models, &slots] {
        if let Some((code, _)) = resp {
            if *code == 503 {
                return ProbeVerdict::Pending;
            }
        }
    }

    let mut saw_lifecycle_field = false;
    let mut saw_explicit_loaded = false;
    let mut saw_all_unloaded = false;

    if let Some((200, Some(body))) = health {
        if let Some(verdict) = inspect_basalt_container(body) {
            return verdict;
        }
        if let Some(models_val) = body.get("models") {
            let m = inspect_basalt_models_value(models_val);
            if m.has_pending {
                return ProbeVerdict::Pending;
            }
            if m.total > 0 && m.failed_count >= m.total {
                return ProbeVerdict::Failed(
                    m.failed_reason
                        .map(|r| format!("Basalt 模型加载失败：{r}"))
                        .unwrap_or_else(|| "Basalt 模型加载失败，请查看日志".to_string()),
                );
            }
            saw_lifecycle_field |= m.has_lifecycle_field;
            saw_explicit_loaded |= m.has_loaded;
            if m.total > 0 && m.unloaded_count == m.total {
                saw_all_unloaded = true;
            }
        }
    }

    if let Some((200, Some(body))) = v1_status {
        if let Some(verdict) = inspect_basalt_container(body) {
            return verdict;
        }
        if let Some(startup) = body.get("startup").and_then(|v| v.as_object()) {
            if let Some(st) = startup.get("state").or_else(|| startup.get("status")).and_then(|v| v.as_str()) {
                if basalt_is_pending_status(st) {
                    return ProbeVerdict::Pending;
                }
                if basalt_is_failed_status(st) {
                    return ProbeVerdict::Failed("Basalt 启动初始化失败，请查看日志".to_string());
                }
            }
            let total = startup.get("total").and_then(|v| v.as_u64()).unwrap_or(0);
            let checked = startup.get("checked").and_then(|v| v.as_u64()).unwrap_or(0);
            let failed = startup.get("failed").and_then(|v| v.as_u64()).unwrap_or(0);
            if total > 0 && checked < total {
                return ProbeVerdict::Pending;
            }
            if total > 0 && failed >= total {
                return ProbeVerdict::Failed("Basalt 模型启动检查失败，请查看日志".to_string());
            }
        }
        if let Some(models_val) = body.get("models") {
            let m = inspect_basalt_models_value(models_val);
            if m.has_pending {
                return ProbeVerdict::Pending;
            }
            if m.total > 0 && m.failed_count >= m.total {
                return ProbeVerdict::Failed(
                    m.failed_reason
                        .map(|r| format!("Basalt 模型加载失败：{r}"))
                        .unwrap_or_else(|| "Basalt 模型加载失败，请查看日志".to_string()),
                );
            }
            saw_lifecycle_field |= m.has_lifecycle_field;
            saw_explicit_loaded |= m.has_loaded;
            if m.total > 0 && m.unloaded_count == m.total {
                saw_all_unloaded = true;
            }
        }
    }

    if let Some((200, Some(body))) = v1_models {
        if let Some(data_val) = body.get("data") {
            if data_val.as_array().is_some_and(|arr| arr.is_empty()) {
                return ProbeVerdict::Pending;
            }
            let m = inspect_basalt_models_value(data_val);
            if m.has_pending {
                return ProbeVerdict::Pending;
            }
            if m.total > 0 && m.failed_count >= m.total {
                return ProbeVerdict::Failed(
                    m.failed_reason
                        .map(|r| format!("Basalt 模型加载失败：{r}"))
                        .unwrap_or_else(|| "Basalt 模型加载失败，请查看日志".to_string()),
                );
            }
            saw_lifecycle_field |= m.has_lifecycle_field;
            saw_explicit_loaded |= m.has_loaded;
            if m.total > 0 && m.unloaded_count == m.total {
                saw_all_unloaded = true;
            }
        }
    }

    if let Some((200, Some(body))) = slots {
        if body.is_object() {
            if let Some(verdict) = inspect_basalt_container(body) {
                return verdict;
            }
        }
    }

    if saw_explicit_loaded {
        return ProbeVerdict::Ready;
    }
    if saw_lifecycle_field || saw_all_unloaded {
        // 端点已暴露模型生命周期状态，但尚未看到任一模型进入 loaded（可能仍在 unloaded/过渡阶段）
        return ProbeVerdict::Pending;
    }

    // 兼容不含模型状态字段的旧版/自定义 Basalt：要求 /health 200 且无加载中标记，同时 /v1/models 可用
    let health_ok = matches!(health, Some((200, _)));
    let models_ok = matches!(v1_models, Some((200, _)));
    if health_ok && models_ok {
        ProbeVerdict::Ready
    } else {
        ProbeVerdict::Pending
    }
}

fn fetch_probe_json(port: u16, path: &str, api_key: Option<&str>) -> Option<(u16, Option<serde_json::Value>)> {
    let url = format!("http://127.0.0.1:{port}{path}");
    let mut req = crate::system::direct_client()
        .get(&url)
        .timeout(std::time::Duration::from_millis(800));
    if let Some(key) = api_key.map(str::trim).filter(|k| !k.is_empty()) {
        req = req.bearer_auth(key);
    }
    let resp = req.send().ok()?;
    let code = resp.status().as_u16();
    let json = resp.json::<serde_json::Value>().ok();
    Some((code, json))
}

fn probe_basalt_ready(port: u16, api_key: Option<&str>) -> ProbeVerdict {
    let health = fetch_probe_json(port, "/health", api_key);
    // 端口尚未监听时直接返回，避免无谓的多次连接超时叠加
    if health.is_none() {
        return ProbeVerdict::Pending;
    }
    let v1_status = fetch_probe_json(port, "/v1/status", api_key);
    let v1_models = fetch_probe_json(port, "/v1/models", api_key);
    let slots = fetch_probe_json(port, "/slots", api_key);
    evaluate_basalt_probe(
        health.as_ref().map(|(c, v)| (*c, v.as_ref())),
        v1_status.as_ref().map(|(c, v)| (*c, v.as_ref())),
        v1_models.as_ref().map(|(c, v)| (*c, v.as_ref())),
        slots.as_ref().map(|(c, v)| (*c, v.as_ref())),
    )
}

fn stream_reader<R: std::io::Read + Send + 'static>(app: AppHandle, stream: &'static str, reader: R) {
    std::thread::spawn(move || {
        for line in BufReader::with_capacity(65536, reader).lines().map_while(Result::ok) {
            emit_log(&app, stream, line);
        }
    });
}

#[cfg(windows)]
mod win_proc_tree {
    use std::collections::{HashMap, HashSet, VecDeque};
    use std::ffi::c_void;
    use windows_sys::Win32::Foundation::{CloseHandle, GetLastError, HANDLE, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::JobObjects::{
        AssignProcessToJobObject, JobObjectBasicProcessIdList as JOB_OBJ_BASIC_PID_LIST_CLASS,
        JobObjectExtendedLimitInformation, QueryInformationJobObject, SetInformationJobObject, TerminateJobObject,
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
    };
    use windows_sys::Win32::System::Threading::{OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION};

    const TH32CS_SNAPPROCESS: u32 = 0x0000_0002;
    const STILL_ACTIVE: u32 = 259;
    const ERROR_ACCESS_DENIED: u32 = 5;

    #[repr(C)]
    struct ProcessEntry32W {
        dw_size: u32,
        cnt_usage: u32,
        th32_process_id: u32,
        th32_default_heap_id: usize,
        th32_module_id: u32,
        cnt_threads: u32,
        th32_parent_process_id: u32,
        pc_pri_class_base: i32,
        dw_flags: u32,
        sz_exe_file: [u16; 260],
    }

    #[repr(C)]
    struct JobObjectBasicProcessIdList {
        number_of_assigned_processes: u32,
        number_of_process_ids_in_list: u32,
        process_id_list: [usize; 64],
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn CreateToolhelp32Snapshot(dw_flags: u32, th32_process_id: u32) -> HANDLE;
        fn Process32FirstW(h_snapshot: HANDLE, lppe: *mut ProcessEntry32W) -> i32;
        fn Process32NextW(h_snapshot: HANDLE, lppe: *mut ProcessEntry32W) -> i32;
        fn GetExitCodeProcess(h_process: HANDLE, lp_exit_code: *mut u32) -> i32;
        fn CreateJobObjectW(lp_job_attributes: *const c_void, lp_name: *const u16) -> HANDLE;
    }

    #[derive(Debug, Clone)]
    pub(super) struct ProcessEntry {
        pub(super) pid: u32,
        pub(super) ppid: u32,
        pub(super) name: String,
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub(super) enum ProcessLiveness {
        /// 进程存活运行中（GetExitCodeProcess == STILL_ACTIVE）
        Alive,
        /// 进程已终止 / 处于退出清理态 / PID 已注销
        Dead,
        /// 目标进程存在但权限不足（如管理员提权启动的进程），保守视为存活
        AccessDenied,
    }

    /// 绑定到托管子进程的匿名 Job Object（开启 JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE）：
    /// - 主动停止/切换时可通过 TerminateJobObject 原子终止整棵进程树（含跨跳板/重挂后代）；
    /// - 主进程被安装包强杀（NSIS/MSI 覆盖更新）、任务管理器结束任务或意外崩溃时，
    ///   Windows 内核在回收主进程句柄瞬间自动终止该 Job 内全部引擎进程，从内核层杜绝残留。
    pub(super) struct ProcessJob(HANDLE);

    // Windows 内核 HANDLE 属于进程全局句柄表，可安全跨线程传递并在 Drop 时关闭
    unsafe impl Send for ProcessJob {}

    impl ProcessJob {
        pub(super) fn create_and_assign(process_handle: *mut c_void) -> Option<Self> {
            unsafe {
                let job = CreateJobObjectW(std::ptr::null(), std::ptr::null());
                if job.is_null() || job == INVALID_HANDLE_VALUE {
                    return None;
                }
                // 启用 KILL_ON_JOB_CLOSE：无论主进程正常退出还是被安装程序强杀，最后一个 Job 句柄关闭即由内核连带清理全树
                let mut limit_info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
                limit_info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
                let _ = SetInformationJobObject(
                    job,
                    JobObjectExtendedLimitInformation,
                    (&limit_info as *const JOBOBJECT_EXTENDED_LIMIT_INFORMATION).cast::<c_void>(),
                    std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
                );
                if AssignProcessToJobObject(job, process_handle as HANDLE) == 0 {
                    CloseHandle(job);
                    return None;
                }
                Some(Self(job))
            }
        }

        pub(super) fn query_pids(&self) -> Vec<u32> {
            unsafe {
                let mut list: JobObjectBasicProcessIdList = std::mem::zeroed();
                let mut returned: u32 = 0;
                let ok = QueryInformationJobObject(
                    self.0,
                    JOB_OBJ_BASIC_PID_LIST_CLASS,
                    (&mut list as *mut JobObjectBasicProcessIdList).cast::<c_void>(),
                    std::mem::size_of::<JobObjectBasicProcessIdList>() as u32,
                    &mut returned,
                );
                if ok == 0 {
                    return Vec::new();
                }
                let count = (list.number_of_process_ids_in_list as usize).min(list.process_id_list.len());
                list.process_id_list[..count]
                    .iter()
                    .filter_map(|&pid| u32::try_from(pid).ok().filter(|&p| p != 0))
                    .collect()
            }
        }

        pub(super) fn terminate(&self) {
            unsafe {
                let _ = TerminateJobObject(self.0, 1);
            }
        }
    }

    impl Drop for ProcessJob {
        fn drop(&mut self) {
            unsafe {
                if !self.0.is_null() && self.0 != INVALID_HANDLE_VALUE {
                    let _ = CloseHandle(self.0);
                }
            }
        }
    }

    /// 单次 Toolhelp32 快照枚举当前进程表（纯 Win32 内存调用 < 1ms，避免拉起慢速外部 tasklist.exe）。
    pub(super) fn snapshot_processes() -> Vec<ProcessEntry> {
        let mut list = Vec::new();
        unsafe {
            let snap = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
            if snap.is_null() || snap == INVALID_HANDLE_VALUE {
                return list;
            }
            let mut entry: ProcessEntry32W = std::mem::zeroed();
            entry.dw_size = std::mem::size_of::<ProcessEntry32W>() as u32;
            if Process32FirstW(snap, &mut entry) != 0 {
                loop {
                    if entry.th32_process_id != 0 {
                        let name_len = entry
                            .sz_exe_file
                            .iter()
                            .position(|&c| c == 0)
                            .unwrap_or(entry.sz_exe_file.len());
                        let name = String::from_utf16_lossy(&entry.sz_exe_file[..name_len]);
                        list.push(ProcessEntry {
                            pid: entry.th32_process_id,
                            ppid: entry.th32_parent_process_id,
                            name,
                        });
                    }
                    if Process32NextW(snap, &mut entry) == 0 {
                        break;
                    }
                }
            }
            CloseHandle(snap);
        }
        list
    }

    pub(super) fn snapshot_pid_set() -> HashSet<u32> {
        snapshot_processes().into_iter().map(|p| p.pid).collect()
    }

    /// 基于已有快照展开指定根 PID 集合的整棵后代树（包含根本身）。
    pub(super) fn collect_tree_pids(procs: &[ProcessEntry], roots: &[u32]) -> HashSet<u32> {
        let mut children_by_parent: HashMap<u32, Vec<u32>> = HashMap::new();
        for p in procs {
            if p.pid != 0 && p.pid != p.ppid {
                children_by_parent.entry(p.ppid).or_default().push(p.pid);
            }
        }
        let mut seen = HashSet::new();
        let mut queue = VecDeque::new();
        for &root in roots {
            if root != 0 && seen.insert(root) {
                queue.push_back(root);
            }
        }
        while let Some(parent) = queue.pop_front() {
            if let Some(kids) = children_by_parent.get(&parent) {
                for &kid in kids {
                    if seen.insert(kid) {
                        queue.push_back(kid);
                    }
                }
            }
        }
        seen
    }

    /// 通过 Toolhelp32 快照枚举指定根进程的全部后代 PID（不含根本身）。
    pub(super) fn collect_descendant_pids(root_pid: u32) -> Vec<u32> {
        let procs = snapshot_processes();
        let mut tree = collect_tree_pids(&procs, &[root_pid]);
        tree.remove(&root_pid);
        tree.into_iter().collect()
    }

    /// 精确判断某 PID 的存活状态（区分存活、已退出/僵尸清理态、提权拒绝访问）。
    pub(super) fn check_process_liveness(pid: u32) -> ProcessLiveness {
        unsafe {
            let handle: HANDLE = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
            if handle.is_null() || handle == INVALID_HANDLE_VALUE {
                return if GetLastError() == ERROR_ACCESS_DENIED {
                    ProcessLiveness::AccessDenied
                } else {
                    ProcessLiveness::Dead
                };
            }
            let mut exit_code: u32 = 0;
            let ok = GetExitCodeProcess(handle, &mut exit_code);
            let _ = CloseHandle(handle as *mut c_void);
            if ok != 0 && exit_code == STILL_ACTIVE {
                ProcessLiveness::Alive
            } else {
                ProcessLiveness::Dead
            }
        }
    }
}

/// 强制终止托管子进程（llama-server / python + basalt.exe / strata-poly.exe），三处出口共用：退出时 / 停止服务 / 重启服务。
/// - Windows：通过 Job Object（原子终止整棵树，含重挂后代）+ `taskkill /T /F` 兜底，并轮询等待父进程退出、
///   全部后代退出且从系统进程表（Toolhelp32）彻底注销，确保重型引擎（如 basalt.exe）完成显存内核释放后再返回，
///   彻底避免直接切换模型时误报残留进程或双模型显存冲突。
/// - 非 Windows：Child::kill + try_wait。
pub(crate) fn kill_managed_child(managed: &mut ManagedProcess) {
    let root_pid = managed.child.id();
    #[cfg(windows)]
    let mut tracked_pids: Vec<u32> = {
        let mut set = std::collections::HashSet::new();
        for pid in win_proc_tree::collect_descendant_pids(root_pid) {
            if pid != root_pid {
                set.insert(pid);
            }
        }
        if let Some(ref job) = managed.job {
            for pid in job.query_pids() {
                if pid != root_pid {
                    set.insert(pid);
                }
            }
        }
        set.into_iter().collect()
    };

    #[cfg(windows)]
    {
        if let Some(ref job) = managed.job {
            job.terminate();
        } else {
            use std::os::windows::process::CommandExt;
            // CREATE_NO_WINDOW：避免拉起 taskkill 时闪出控制台窗口
            let _ = Command::new("taskkill")
                .args(["/PID", &root_pid.to_string(), "/T", "/F"])
                .creation_flags(0x08000000)
                .output();
        }
    }
    #[cfg(not(windows))]
    {
        let _ = managed.child.kill();
    }

    let deadline = now_ms() + 10_000;
    #[cfg(windows)]
    let mut fallback_killed = false;
    #[cfg(windows)]
    let fallback_at = now_ms() + 300;
    #[cfg(windows)]
    let mut all_dead_since: Option<u64> = None;

    let mut root_exited = false;
    loop {
        if !root_exited {
            match managed.child.try_wait() {
                Ok(Some(_)) | Err(_) => root_exited = true,
                Ok(None) => {}
            }
        }

        #[cfg(windows)]
        let descendants_cleared = {
            if let Some(ref job) = managed.job {
                for pid in job.query_pids() {
                    if pid != root_pid && !tracked_pids.contains(&pid) {
                        tracked_pids.push(pid);
                    }
                }
            }
            if !root_exited {
                for pid in win_proc_tree::collect_descendant_pids(root_pid) {
                    if pid != root_pid && !tracked_pids.contains(&pid) {
                        tracked_pids.push(pid);
                    }
                }
            }

            let alive: Vec<u32> = tracked_pids
                .iter()
                .copied()
                .filter(|&pid| win_proc_tree::check_process_liveness(pid) == win_proc_tree::ProcessLiveness::Alive)
                .collect();

            if !alive.is_empty() || (!root_exited && now_ms() >= fallback_at) {
                all_dead_since = None;
                // 若父进程已退出或超过 300ms 仍有后代/根进程存活，补发 Job 终止 + taskkill /T /F
                if !fallback_killed && (root_exited || now_ms() >= fallback_at) {
                    fallback_killed = true;
                    if let Some(ref job) = managed.job {
                        job.terminate();
                    }
                    use std::os::windows::process::CommandExt;
                    if !root_exited {
                        let _ = Command::new("taskkill")
                            .args(["/PID", &root_pid.to_string(), "/T", "/F"])
                            .creation_flags(0x08000000)
                            .output();
                    }
                    for pid in &alive {
                        let _ = Command::new("taskkill")
                            .args(["/PID", &pid.to_string(), "/T", "/F"])
                            .creation_flags(0x08000000)
                            .output();
                    }
                }
                false
            } else if tracked_pids.is_empty() {
                true
            } else {
                // 所有后代均已进入终止态（GetExitCodeProcess != STILL_ACTIVE），
                // 继续等待非根后代从 Toolhelp32 进程表彻底注销（重型 GPU 引擎释放显存内核清理窗口），
                // 避免紧接其后的模型启动撞上残留或显存未释放；最多额外等 4000ms 防止外部僵尸句柄无限阻塞。
                let snapshot_pids = win_proc_tree::snapshot_pid_set();
                let still_in_table = tracked_pids.iter().any(|pid| snapshot_pids.contains(pid));
                if !still_in_table {
                    true
                } else {
                    let now = now_ms();
                    let since = *all_dead_since.get_or_insert(now);
                    now.saturating_sub(since) >= 4000
                }
            }
        };
        #[cfg(not(windows))]
        let descendants_cleared = true;

        if (root_exited && descendants_cleared) || now_ms() >= deadline {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
}

#[cfg(windows)]
fn get_process_path(pid: u32) -> Option<String> {
    use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
    use windows_sys::Win32::System::Threading::{
        OpenProcess, QueryFullProcessImageNameW, PROCESS_NAME_WIN32, PROCESS_QUERY_LIMITED_INFORMATION,
    };
    unsafe {
        let handle: HANDLE = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
        if handle.is_null() || handle == -1isize as HANDLE {
            return None;
        }
        let mut buf = [0u16; 1024];
        let mut size = buf.len() as u32;
        let success = QueryFullProcessImageNameW(handle, PROCESS_NAME_WIN32, buf.as_mut_ptr(), &mut size);
        CloseHandle(handle);
        if success != 0 && size > 0 {
            String::from_utf16(&buf[..size as usize]).ok()
        } else {
            None
        }
    }
}

#[cfg(not(windows))]
fn get_process_path(pid: u32) -> Option<String> {
    #[cfg(target_os = "linux")]
    {
        if let Ok(dest) = fs::read_link(format!("/proc/{}/exe", pid)) {
            return Some(dest.to_string_lossy().to_string());
        }
    }
    None
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct OrphanProcessItem {
    pid: u32,
    name: String,
    path: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct OrphanServerInfo {
    has_orphan: bool,
    pids: Vec<u32>,
    processes: Vec<OrphanProcessItem>,
}

/// 收集配置中已登记的所有 server 可执行程序文件名（包括默认路径与多分支）
fn collect_configured_exe_names(config: Option<&AppConfig>) -> Vec<String> {
    let mut names = Vec::new();
    if let Some(cfg) = config {
        let trimmed = cfg.server_path.trim();
        if !trimmed.is_empty() {
            if let Some(n) = Path::new(trimmed).file_name().and_then(|n| n.to_str()) {
                names.push(n.to_string());
            }
        }
        for eng in &cfg.engines {
            let p = eng.path.trim();
            if !p.is_empty() {
                if let Some(n) = Path::new(p).file_name().and_then(|n| n.to_str()) {
                    let s = n.to_string();
                    if !names.contains(&s) {
                        names.push(s);
                    }
                }
            }
        }
    }
    names
}

/// 探测系统中未被 CookLLM 当前生命周期托管的 server 进程（包括 llama-server 与分支自定义名称，如 llama-kvmem-server.exe / basalt.exe）
fn find_orphan_servers(
    managed_pid: Option<u32>,
    #[cfg_attr(not(windows), allow(unused_variables))] managed_extra_pids: &[u32],
    custom_exe_names: &[String],
) -> Vec<OrphanProcessItem> {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;

        let mut items = Vec::new();
        let mut seen_pids = Vec::new();
        let mut has_running_python = false;

        // 单次 Toolhelp32 快照（< 1ms，零外部 tasklist.exe 进程开销）同时获取所有进程并排除整棵托管进程树
        let procs = win_proc_tree::snapshot_processes();
        let mut managed_roots: Vec<u32> = managed_extra_pids.to_vec();
        if let Some(mpid) = managed_pid {
            managed_roots.push(mpid);
        }
        let managed_tree = win_proc_tree::collect_tree_pids(&procs, &managed_roots);

        for proc in &procs {
            if managed_tree.contains(&proc.pid) {
                continue;
            }
            let name_lower = proc.name.to_lowercase();
            let is_python = name_lower == "python.exe" || name_lower == "python3.exe";
            if is_python
                && !has_running_python
                && win_proc_tree::check_process_liveness(proc.pid) != win_proc_tree::ProcessLiveness::Dead
            {
                has_running_python = true;
            }

            let is_match = name_lower == "llama-server.exe"
                || (name_lower.starts_with("llama") && name_lower.contains("server"))
                || custom_exe_names.iter().any(|c| c.eq_ignore_ascii_case(&proc.name));

            if is_match && !seen_pids.contains(&proc.pid) {
                // 过滤已终止 / 处于内核退出清理态的僵尸进程（如刚被终止释放显存中的 basalt.exe），避免误报
                let liveness = win_proc_tree::check_process_liveness(proc.pid);
                if liveness == win_proc_tree::ProcessLiveness::Dead {
                    continue;
                }
                let path = get_process_path(proc.pid);
                if liveness == win_proc_tree::ProcessLiveness::Alive
                    && path.is_none()
                    && win_proc_tree::check_process_liveness(proc.pid) == win_proc_tree::ProcessLiveness::Dead
                {
                    continue;
                }
                seen_pids.push(proc.pid);
                items.push(OrphanProcessItem {
                    pid: proc.pid,
                    name: proc.name.clone(),
                    path,
                });
            }
        }

        // 若配置中包含 PolyStrata 或 Basalt 且当前确实有非托管存活 python.exe 在运行，合并为单次 PowerShell 查询检测残留前端进程
        let has_polystrata = custom_exe_names.iter().any(|c| {
            let low = c.to_ascii_lowercase();
            low.contains("strata-poly") || low.contains("polystrata")
        });
        let has_basalt = custom_exe_names.iter().any(|c| {
            let low = c.to_ascii_lowercase();
            low == "basalt.exe" || low == "basalt"
        });
        if has_running_python && (has_polystrata || has_basalt) {
            let ps_script = "Get-CimInstance Win32_Process -Filter \"Name='python.exe' OR Name='python3.exe'\" | ForEach-Object { $c = $_.CommandLine; if ($c) { if ($c -match 'polystrata' -and $c -match 'server\\.py') { \"$($_.ProcessId)|$($_.ParentProcessId)|$($_.Name)|PolyStrata\" } elseif ($c -match 'basalt' -and $c -match 'serve') { \"$($_.ProcessId)|$($_.ParentProcessId)|$($_.Name)|Basalt\" } } }";
            if let Ok(output) = Command::new("powershell")
                .args(["-NoProfile", "-NonInteractive", "-Command", ps_script])
                .creation_flags(0x08000000)
                .output()
            {
                let text = String::from_utf8_lossy(&output.stdout);
                for line in text.lines() {
                    let parts: Vec<&str> = line.trim().split('|').collect();
                    if parts.len() >= 4 {
                        let tag = parts[3];
                        if (tag == "PolyStrata" && !has_polystrata) || (tag == "Basalt" && !has_basalt) {
                            continue;
                        }
                        if let (Ok(pid), Ok(ppid)) = (parts[0].parse::<u32>(), parts[1].parse::<u32>()) {
                            if managed_tree.contains(&pid) || managed_tree.contains(&ppid) {
                                continue;
                            }
                            if seen_pids.contains(&pid) {
                                continue;
                            }
                            let liveness = win_proc_tree::check_process_liveness(pid);
                            if liveness == win_proc_tree::ProcessLiveness::Dead {
                                continue;
                            }
                            let path = get_process_path(pid);
                            if liveness == win_proc_tree::ProcessLiveness::Alive
                                && path.is_none()
                                && win_proc_tree::check_process_liveness(pid) == win_proc_tree::ProcessLiveness::Dead
                            {
                                continue;
                            }
                            seen_pids.push(pid);
                            items.push(OrphanProcessItem {
                                pid,
                                name: format!("{} ({})", parts[2], tag),
                                path,
                            });
                        }
                    }
                }
            }
        }

        items
    }
    #[cfg(not(windows))]
    {
        let mut patterns = vec!["llama-server".to_string(), "llama.*server".to_string()];
        for custom in custom_exe_names {
            if !patterns.iter().any(|p| p == custom) {
                patterns.push(custom.to_string());
            }
        }

        let mut items = Vec::new();
        let mut seen_pids = Vec::new();

        for pattern in patterns {
            let output = Command::new("pgrep")
                .args(["-l", "-f", &pattern])
                .output();
            let Ok(output) = output else { continue; };
            let text = String::from_utf8_lossy(&output.stdout);
            for line in text.lines() {
                let parts: Vec<&str> = line.split_whitespace().collect();
                if !parts.is_empty() {
                    if let Ok(pid) = parts[0].parse::<u32>() {
                        if managed_pid != Some(pid) && !seen_pids.contains(&pid) {
                            seen_pids.push(pid);
                            let name = parts.get(1).unwrap_or(&"llama-server").to_string();
                            let path = get_process_path(pid);
                            items.push(OrphanProcessItem { pid, name, path });
                        }
                    }
                }
            }
        }
        items
    }
}

/// 检查是否存在后台残留的 server 进程（放到阻塞线程池，避免启动瞬间卡住 WebView2 UI 主线程）。
/// 探测前先等待正在进行的启停生命周期锁释放，避免刚点关闭服务立刻点启动时误扫到尚未退净的旧进程树。
#[tauri::command]
pub(crate) async fn check_orphan_server(app: AppHandle) -> Result<OrphanServerInfo, String> {
    tauri::async_runtime::spawn_blocking(move || {
        // 与 start/stop 共享生命周期锁（短暂等待后再释放），确保上一轮 kill_managed_child 已彻底回收整棵进程树
        drop(PROCESS_LIFECYCLE_LOCK.lock());

        let (managed_pid, managed_extra_pids) = {
            let state = app.state::<ProcessState>();
            let mut guard = state.0.lock().map_err(|_| "进程状态锁已损坏")?;
            if let Some(managed) = guard.as_mut() {
                match managed.child.try_wait() {
                    Ok(Some(_)) => {
                        *guard = None;
                        (None, Vec::new())
                    }
                    Ok(None) => {
                        #[cfg(windows)]
                        let extra = managed.job.as_ref().map(|j| j.query_pids()).unwrap_or_default();
                        #[cfg(not(windows))]
                        let extra = Vec::new();
                        (Some(managed.child.id()), extra)
                    }
                    Err(_) => (None, Vec::new()),
                }
            } else {
                (None, Vec::new())
            }
        };

        let config = read_config(&app).ok();
        let custom_exe_names = collect_configured_exe_names(config.as_ref());
        let processes = find_orphan_servers(managed_pid, &managed_extra_pids, &custom_exe_names);
        let pids = processes.iter().map(|p| p.pid).collect();
        Ok(OrphanServerInfo {
            has_orphan: !processes.is_empty(),
            pids,
            processes,
        })
    })
    .await
    .map_err(|_| "残留进程探测任务已中断".to_string())?
}

/// 终止指定的（或全部未托管的）后台残留 server 进程（放到阻塞线程池避免阻塞 UI）
#[tauri::command]
pub(crate) async fn kill_orphan_server(app: AppHandle, state: State<'_, ProcessState>, pids: Option<Vec<u32>>) -> Result<usize, String> {
    let (managed_pid, managed_extra_pids) = {
        let guard = state.0.lock().map_err(|_| "进程状态锁已损坏")?;
        if let Some(m) = guard.as_ref() {
            #[cfg(windows)]
            let extra = m.job.as_ref().map(|j| j.query_pids()).unwrap_or_default();
            #[cfg(not(windows))]
            let extra = Vec::new();
            (Some(m.child.id()), extra)
        } else {
            (None, Vec::new())
        }
    };

    tauri::async_runtime::spawn_blocking(move || {
        #[cfg(windows)]
        let managed_tree = {
            let procs = win_proc_tree::snapshot_processes();
            let mut roots = managed_extra_pids.clone();
            if let Some(mpid) = managed_pid {
                roots.push(mpid);
            }
            win_proc_tree::collect_tree_pids(&procs, &roots)
        };

        let target_pids: Vec<u32> = match pids {
            Some(list) if !list.is_empty() => list
                .into_iter()
                .filter(|&pid| {
                    #[cfg(windows)]
                    {
                        !managed_tree.contains(&pid)
                    }
                    #[cfg(not(windows))]
                    {
                        Some(pid) != managed_pid
                    }
                })
                .collect(),
            _ => {
                let config = read_config(&app).ok();
                let custom_exe_names = collect_configured_exe_names(config.as_ref());
                find_orphan_servers(managed_pid, &managed_extra_pids, &custom_exe_names)
                    .into_iter()
                    .map(|p| p.pid)
                    .collect()
            }
        };

        let count = target_pids.len();
        if count == 0 {
            return Ok(0);
        }

        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            let mut all_targets = target_pids.clone();
            for &pid in &target_pids {
                for desc in win_proc_tree::collect_descendant_pids(pid) {
                    if !all_targets.contains(&desc) {
                        all_targets.push(desc);
                    }
                }
            }
            for pid in &target_pids {
                let _ = Command::new("taskkill")
                    .args(["/PID", &pid.to_string(), "/T", "/F"])
                    .creation_flags(0x08000000)
                    .output();
            }
            let deadline = now_ms() + 6000;
            let mut all_dead_since: Option<u64> = None;
            while now_ms() < deadline {
                let any_alive = all_targets
                    .iter()
                    .any(|&pid| win_proc_tree::check_process_liveness(pid) == win_proc_tree::ProcessLiveness::Alive);
                if any_alive {
                    all_dead_since = None;
                } else {
                    let snapshot_pids = win_proc_tree::snapshot_pid_set();
                    if !all_targets.iter().any(|pid| snapshot_pids.contains(pid)) {
                        break;
                    }
                    let now = now_ms();
                    let since = *all_dead_since.get_or_insert(now);
                    if now.saturating_sub(since) >= 3000 {
                        break;
                    }
                }
                std::thread::sleep(std::time::Duration::from_millis(50));
            }
        }

        #[cfg(not(windows))]
        {
            for pid in &target_pids {
                let _ = Command::new("kill")
                    .args(["-9", &pid.to_string()])
                    .output();
            }
            std::thread::sleep(std::time::Duration::from_millis(300));
        }

        Ok(count)
    })
    .await
    .map_err(|_| "终止残留进程任务已中断".to_string())?
}

/// start/stop 专用串行化锁：kill 旧进程最长 5 秒的等待只占用这把锁，
/// 不再长时间持有 ProcessState 锁，避免重启/停止期间状态轮询全部卡住。
static PROCESS_LIFECYCLE_LOCK: Mutex<()> = Mutex::new(());

/// 手动停止冷却时长：期间热切换路由不会自动拉起引擎，避免客户端持续重试导致服务关不掉；
/// 到期后自动恢复，用户重新手动启动服务时也会立即解除。
pub(crate) const MANUAL_STOP_COOLDOWN_MS: u64 = 120_000;

/// 最近一次用户主动停止/取消启动服务的时间戳（Unix 毫秒，0 表示未置位或已解除）。
static MANUAL_STOP_AT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// 手动停止冷却期内的路由拒绝文案：既是内部错误标识，也是返回给客户端的提示。
pub(crate) const MANUAL_STOP_ERROR: &str = "服务已在 CookLLM 中手动停止，热切换路由已暂停自动启动（2 分钟后恢复），也可在 CookLLM 中手动启动服务";

/// 当前是否处于「手动停止」冷却期内。
pub(crate) fn manual_stop_active() -> bool {
    use std::sync::atomic::Ordering;
    let stopped_at = MANUAL_STOP_AT.load(Ordering::SeqCst);
    stopped_at != 0 && now_ms().saturating_sub(stopped_at) < MANUAL_STOP_COOLDOWN_MS
}

fn set_manual_stop(active: bool) {
    use std::sync::atomic::Ordering;
    MANUAL_STOP_AT.store(if active { now_ms() } else { 0 }, Ordering::SeqCst);
}

#[tauri::command]
pub(crate) async fn validate_model_ready(
    app: AppHandle,
    model_path: String,
    mmproj_path: Option<String>,
    draft_path: Option<String>,
    ple_path: Option<String>,
) -> Result<String, String> {
    let registry = app.try_state::<crate::downloads::DownloadRegistry>().map(|s| s.inner().clone());
    tauri::async_runtime::spawn_blocking(move || {
        crate::server_args::validate_launch_model_files(
            registry.as_ref(),
            &model_path,
            mmproj_path.as_deref(),
            draft_path.as_deref(),
            ple_path.as_deref(),
        )
    })
    .await
    .map_err(|error| format!("校验模型文件失败：{error}"))?
}

#[tauri::command]
pub(crate) async fn start_server(app: AppHandle, model_id: String, profile_id: String) -> Result<ServerStatus, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let state = app.state::<ProcessState>();
        start_server_internal(&app, &state, &model_id, &profile_id)
    })
    .await
    .map_err(|error| format!("启动服务任务已中断：{error}"))?
}

/// 用户手动启动（主界面 / 托盘 / 快捷键）：解除「手动停止」闸门后正常启动。
pub(crate) fn start_server_internal(app: &AppHandle, state: &ProcessState, model_id: &str, profile_id: &str) -> Result<ServerStatus, String> {
    set_manual_stop(false);
    start_server_impl(app, state, model_id, profile_id, true)
}

/// 热切换路由按请求自动启动：用户手动停止后的冷却期内拒绝拉起，避免把刚关掉的服务又带起来。
pub(crate) fn start_server_auto(app: &AppHandle, state: &ProcessState, model_id: &str, profile_id: &str) -> Result<ServerStatus, String> {
    start_server_impl(app, state, model_id, profile_id, false)
}

fn start_server_impl(app: &AppHandle, state: &ProcessState, model_id: &str, profile_id: &str, manual: bool) -> Result<ServerStatus, String> {
    match start_server_core(app, state, model_id, profile_id, manual) {
        Ok(status) => {
            // 广播 starting：无论从主界面还是托盘启动，前端都立即进入启动过渡动画并同步状态
            emit_server_lifecycle(app, "starting", Some(status.clone()), None);
            Ok(status)
        }
        Err(err) => {
            // 手动停止后路由被拒绝不是启动失败：不改写托盘状态、不向界面广播 failed
            if err == MANUAL_STOP_ERROR {
                return Err(err);
            }
            let model_name = read_config(app).ok().and_then(|c| {
                c.models.iter().find(|m| m.id == model_id).map(|m| {
                    m.display_name.as_deref().filter(|s| !s.trim().is_empty()).unwrap_or(&m.name).to_string()
                })
            }).unwrap_or_else(|| model_id.to_string());
            set_tray_state(TrayServerState::Failed {
                model_name,
                error: err.clone(),
            });
            update_tray_status(app, None);
            // 广播 failed：主界面立即结束过渡动画并标记服务异常（托盘启动失败同样可见）
            emit_server_lifecycle(app, "failed", None, Some(err.clone()));
            Err(err)
        }
    }
}

fn start_server_core(app: &AppHandle, state: &ProcessState, model_id: &str, profile_id: &str, manual: bool) -> Result<ServerStatus, String> {
    let plan = build_server_launch(app, model_id, profile_id)?;

    // 进程生命周期串行化：kill 旧进程的等待在专用锁内进行，ProcessState 锁只做短暂存取
    let lifecycle = PROCESS_LIFECYCLE_LOCK.lock().map_err(|_| "进程生命周期锁已损坏")?;
    // 进锁后再检查一次手动停止：避免「路由检查通过 → 用户点停止 → 路由随后拿到锁又拉起引擎」的竞态
    if !manual && manual_stop_active() {
        return Err(MANUAL_STOP_ERROR.to_string());
    }
    let previous = {
        let mut guard = state.0.lock().map_err(|_| "进程状态锁已损坏")?;
        let prev = guard.take();
        // 旧服务切换终止同样属于主动停止：在 take() 生效前广播 stopped，
        // 避免前端 2s 轮询在 kill 等待窗口内捕捉到 running=false 误判为「服务异常」
        if prev.is_some() {
            emit_server_lifecycle(app, "stopped", Some(ServerStatus::default()), None);
        }
        prev
    };
    if let Some(mut running) = previous {
        // 先递增代数，使旧服务的呼吸灯与端口探测线程立即失效退出，绝不误判旧进程终止为异常退出
        TRAY_PULSE_GENERATION.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        kill_managed_child(&mut running);
    }

    let mut command = plan.command;
    command.stdout(Stdio::piped()).stderr(Stdio::piped()).stdin(Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x08000000);
    }

    emit_log(&app, "system", format!("launch: {} · {} [engine: {}]", plan.model_name, plan.profile_name, plan.engine_name));
    let mut child = command.spawn().map_err(|error| format!("启动失败：{error}"))?;
    #[cfg(windows)]
    let job = {
        use std::os::windows::io::AsRawHandle;
        win_proc_tree::ProcessJob::create_and_assign(child.as_raw_handle())
    };
    let pid = child.id();
    if let Some(stdout) = child.stdout.take() {
        stream_reader(app.clone(), "stdout", stdout);
    }
    if let Some(stderr) = child.stderr.take() {
        stream_reader(app.clone(), "stderr", stderr);
    }
    // NInfer 与 PolyStrata 自身不内嵌 llama.cpp WebUI：回环代理托管运行时获取的官方 llama.cpp WebUI；
    // 启用 API Key 时同一代理顺带补鉴权头。下载/解压在后台线程完成，代理先展示等待页。
    let needs_hosted_webui = plan.engine_type == "ninfer"
        || plan.engine_type == "ninfer_kvmem"
        || plan.engine_type == "polystrata"
        || plan.engine_type == "polystrata_kvmem"
        || plan.engine_type == "basalt";
    let webui_ui = if needs_hosted_webui {
        let state = std::sync::Arc::new(crate::webui_proxy::UiState::new());
        crate::webui_assets::prepare_webui(app.clone(), state.clone());
        Some(state)
    } else {
        None
    };
    let webui_proxy = if needs_hosted_webui || plan.api_key.is_some() {
        WebuiProxy::start(&plan.host, plan.port, plan.api_key.clone(), webui_ui.clone())
    } else {
        None
    };
    if (needs_hosted_webui || plan.api_key.is_some()) && webui_proxy.is_none() {
        emit_log(app, "stderr", "本机 WebUI 代理启动失败；会话页不可用或需要手动输入密钥");
    }
    let webui_port = webui_proxy.as_ref().map(|proxy| proxy.port);
    let probe_engine_type = plan.engine_type.clone();
    let probe_api_key = plan.api_key.clone();
    let status = ServerStatus {
        running: true,
        ready: false,
        pid: Some(pid),
        port: Some(plan.port),
        model_id: Some(plan.model_id),
        model_name: Some(plan.model_name.clone()),
        profile_id: Some(plan.profile_id),
        profile_name: Some(plan.profile_name),
        started_at: Some(now_ms()),
        engine_name: Some(plan.engine_name),
        engine_backend: plan.engine_backend,
        engine_type: Some(plan.engine_type),
        webui_port,
    };
    let port = plan.port;
    {
        let mut guard = state.0.lock().map_err(|_| "进程状态锁已损坏")?;
        *guard = Some(ManagedProcess {
            child,
            #[cfg(windows)]
            job,
            status: status.clone(),
            request_log: plan.request_log,
            webui_proxy,
            webui_ui,
        });
    }
    // 托盘状态切换放进生命周期锁内：避免与并发的手动停止交错（停止流程总是后置停止状态并清理子进程）
    set_tray_state(TrayServerState::Starting {
        model_name: plan.model_name.clone(),
        port,
    });
    update_tray_status(app, None);
    drop(lifecycle);

    // 路由自动启动期间用户点了停止：不再启动探测线程，刚拉起的子进程交由停止流程清理
    if !manual && manual_stop_active() {
        return Err(MANUAL_STOP_ERROR.to_string());
    }

    let app_probe = app.clone();
    let probe_model_name = plan.model_name.clone();
    let probe_port = port;
    let probe_pid = pid;
    let probe_gen = TRAY_PULSE_GENERATION.load(std::sync::atomic::Ordering::SeqCst);

    std::thread::spawn(move || {
        use std::time::{Duration, Instant};

        let start_time = Instant::now();
        // 大体量 .basalt 模型冷加载（40GB+ 权重分配与专家热身）耗时较长，放宽超时至 300s
        let timeout = if probe_engine_type == "basalt" {
            Duration::from_secs(300)
        } else {
            Duration::from_secs(120)
        };
        let mut consecutive_failed = 0u8;

        loop {
            // 若代数已变更或托盘状态不再是本轮匹配的 Starting（如用户已主动停止或切换模型），直接静默退出
            if TRAY_PULSE_GENERATION.load(std::sync::atomic::Ordering::SeqCst) != probe_gen {
                return;
            }
            match get_tray_state() {
                TrayServerState::Starting { ref model_name, port } if model_name == &probe_model_name && port == probe_port => {},
                _ => return,
            }

            let is_alive = {
                let state = app_probe.try_state::<ProcessState>();
                if let Some(state) = state {
                    let mut guard = state.0.lock().ok();
                    if let Some(guard) = guard.as_mut() {
                        if let Some(managed) = guard.as_mut() {
                            if managed.status.pid == Some(probe_pid) {
                                match managed.child.try_wait() {
                                    Ok(None) => true,
                                    _ => {
                                        **guard = None;
                                        false
                                    }
                                }
                            } else {
                                false
                            }
                        } else {
                            false
                        }
                    } else {
                        false
                    }
                } else {
                    false
                }
            };

            if !is_alive {
                if TRAY_PULSE_GENERATION.load(std::sync::atomic::Ordering::SeqCst) == probe_gen {
                    if let TrayServerState::Starting { ref model_name, port } = get_tray_state() {
                        if model_name == &probe_model_name && port == probe_port {
                            set_tray_state(TrayServerState::Failed {
                                model_name: probe_model_name,
                                error: "服务启动后意外退出，请查看日志".to_string(),
                            });
                            update_tray_status(&app_probe, None);
                            // 广播 failed：前端立即结束启动过渡动画并标记服务异常（无需等 2s 轮询）
                            emit_server_lifecycle(&app_probe, "failed", None, Some("服务启动后意外退出，请查看日志".to_string()));
                        }
                    }
                }
                return;
            }

            // 端口可连接 ≠ 已就绪：必须等 HTTP 接口真正可服务（模型权重 / CUDA graph 加载完成）
            let verdict = if probe_engine_type == "basalt" {
                probe_basalt_ready(probe_port, probe_api_key.as_deref())
            } else if http_probe_ready(probe_port, probe_api_key.as_deref()) {
                ProbeVerdict::Ready
            } else {
                ProbeVerdict::Pending
            };

            match verdict {
                ProbeVerdict::Ready => {
                    if TRAY_PULSE_GENERATION.load(std::sync::atomic::Ordering::SeqCst) == probe_gen {
                        if let TrayServerState::Starting { ref model_name, port } = get_tray_state() {
                            if model_name == &probe_model_name && port == probe_port {
                                // 先标记就绪再切托盘状态，保证动态换载路由看到 Running 时 ready 已写入
                                if let Some(state) = app_probe.try_state::<ProcessState>() {
                                    if let Ok(mut guard) = state.0.lock() {
                                        if let Some(managed) = guard.as_mut() {
                                            if managed.status.pid == Some(probe_pid) {
                                                managed.status.ready = true;
                                            }
                                        }
                                    }
                                }
                                set_tray_state(TrayServerState::Running {
                                    model_name: probe_model_name.clone(),
                                    port: probe_port,
                                });
                                update_tray_status(&app_probe, None);
                                emit_log(&app_probe, "system", format!("服务已就绪 (http://127.0.0.1:{})", probe_port));
                                // 广播 ready：主界面据此结束启动过渡动画，不依赖各引擎的启动日志文案
                                emit_server_lifecycle(&app_probe, "ready", None, None);
                            }
                        }
                    }
                    return;
                }
                ProbeVerdict::Failed(reason) => {
                    consecutive_failed = consecutive_failed.saturating_add(1);
                    if consecutive_failed >= 2 {
                        if TRAY_PULSE_GENERATION.load(std::sync::atomic::Ordering::SeqCst) == probe_gen {
                            if let TrayServerState::Starting { ref model_name, port } = get_tray_state() {
                                if model_name == &probe_model_name && port == probe_port {
                                    set_tray_state(TrayServerState::Failed {
                                        model_name: probe_model_name,
                                        error: reason.clone(),
                                    });
                                    update_tray_status(&app_probe, None);
                                    emit_log(&app_probe, "stderr", reason.clone());
                                    emit_server_lifecycle(&app_probe, "failed", None, Some(reason));
                                }
                            }
                        }
                        return;
                    }
                }
                ProbeVerdict::Pending => {
                    consecutive_failed = 0;
                }
            }

            if start_time.elapsed() > timeout {
                if TRAY_PULSE_GENERATION.load(std::sync::atomic::Ordering::SeqCst) == probe_gen {
                    if let TrayServerState::Starting { ref model_name, port } = get_tray_state() {
                        if model_name == &probe_model_name && port == probe_port {
                            let err = "服务启动超时 (接口未就绪)".to_string();
                            set_tray_state(TrayServerState::Failed {
                                model_name: probe_model_name,
                                error: err.clone(),
                            });
                            update_tray_status(&app_probe, None);
                            emit_server_lifecycle(&app_probe, "failed", None, Some(err));
                        }
                    }
                }
                return;
            }

            std::thread::sleep(Duration::from_millis(350));
        }
    });

    Ok(status)
}

#[tauri::command]
pub(crate) async fn stop_server(app: AppHandle) -> Result<ServerStatus, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let state = app.state::<ProcessState>();
        stop_server_internal(&app, &state)
    })
    .await
    .map_err(|error| format!("停止服务任务已中断：{error}"))?
}

pub(crate) fn stop_server_internal(app: &AppHandle, state: &ProcessState) -> Result<ServerStatus, String> {
    // 0. 先记录「用户手动停止」冷却：2 分钟内热切换路由不再自动拉起引擎，
    //    并唤醒所有排队/等待就绪的路由请求让它们立刻以 503 退出
    set_manual_stop(true);
    crate::api_router::notify_service_stopped();

    let lifecycle = PROCESS_LIFECYCLE_LOCK.lock().map_err(|_| "进程生命周期锁已损坏")?;

    // 1. 立即重置托盘状态为 Stopped 并递增代数，使正在运行的呼吸灯与端口探测线程瞬间失效退出，
    //    从时序上彻底杜绝将“主动停止”误判为“意外退出/启动失败”
    set_tray_state(TrayServerState::Stopped);
    TRAY_PULSE_GENERATION.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    update_tray_status(app, None);
    // 2. 广播 stopped（先于 take() 生效：保证事件先于任何轮询观察到 running=false），
    //    前端据此把本次退出标记为主动停止，绝不误判为「服务异常」
    emit_server_lifecycle(app, "stopped", Some(ServerStatus::default()), None);

    let managed = { state.0.lock().map_err(|_| "进程状态锁已损坏")?.take() };
    if let Some(mut managed) = managed {
        kill_managed_child(&mut managed);
        emit_log(app, "system", "llama-server 已停止");
    } else {
        emit_log(app, "system", "llama-server 未在运行");
    }
    drop(lifecycle);

    // 杀完子进程后再次确保托盘处于已停止状态
    set_tray_state(TrayServerState::Stopped);
    update_tray_status(app, None);
    Ok(ServerStatus::default())
}

/// 会话页「重新准备」：再次触发 WebUI 资源解析 / 下载。
/// 后台线程仍在运行时 `prepare_webui` 会直接返回，避免并发重复下载。
#[tauri::command]
pub(crate) fn retry_webui(app: AppHandle, state: State<ProcessState>) -> Result<(), String> {
    let ui = {
        let guard = state.0.lock().map_err(|_| "进程状态锁已损坏")?;
        guard.as_ref().and_then(|managed| managed.webui_ui.clone())
    };
    let Some(ui) = ui else {
        return Err("当前服务不需要准备会话界面".into());
    };
    crate::webui_assets::prepare_webui(app, ui);
    Ok(())
}

#[tauri::command]
pub(crate) fn get_server_status(state: State<ProcessState>) -> Result<ServerStatus, String> {
    let mut guard = state.0.lock().map_err(|_| "进程状态锁已损坏")?;
    if let Some(managed) = guard.as_mut() {
        match managed.child.try_wait() {
            Ok(Some(_)) => { *guard = None; Ok(ServerStatus::default()) }
            Ok(None) => Ok(managed.status.clone()),
            Err(error) => Err(error.to_string()),
        }
    } else {
        Ok(ServerStatus::default())
    }
}

/// 增量读取 NInfer --request-log-jsonl 新写入的记录（server_start / request_start / request_done）。
/// 前端 2s 轮询调用：只返回自上次调用以来追加的完整行；轮转（文件变小）时游标归零重读，
/// 由前端按 server_instance_id + request_id 去重合并。llama.cpp / 未开启日志时返回空数组。
#[tauri::command]
pub(crate) fn read_ninfer_request_log(state: State<ProcessState>) -> Result<Vec<serde_json::Value>, String> {
    let mut guard = state.0.lock().map_err(|_| "进程状态锁已损坏")?;
    let Some(tail) = guard.as_mut().and_then(|m| m.request_log.as_mut()) else {
        return Ok(Vec::new());
    };
    let size = match fs::metadata(&tail.path) {
        Ok(meta) => meta.len(),
        Err(_) => return Ok(Vec::new()),
    };
    if size < tail.offset {
        // 日志轮转：活动文件被截断重写，游标归零
        tail.offset = 0;
    }
    if size <= tail.offset {
        return Ok(Vec::new());
    }
    let want = ((size - tail.offset) as usize).min(4 * 1024 * 1024);
    let buf = {
        use std::io::{Read, Seek, SeekFrom};
        let mut file = fs::File::open(&tail.path).map_err(|error| error.to_string())?;
        file.seek(SeekFrom::Start(tail.offset)).map_err(|error| error.to_string())?;
        let mut buf = vec![0u8; want];
        file.read_exact(&mut buf).map_err(|error| error.to_string())?;
        buf
    };
    // 只消费到最后一个完整换行为止：半行残片留给下次调用拼接
    let consumed = match buf.iter().rposition(|&b| b == b'\n') {
        Some(pos) => tail.offset + (pos as u64) + 1,
        None => return Ok(Vec::new()),
    };
    let text = String::from_utf8_lossy(&buf[..(consumed - tail.offset) as usize]).to_string();
    tail.offset = consumed;
    let mut records = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if let Ok(value) = serde_json::from_str::<serde_json::Value>(line) {
            // 高频吞吐聚合记录（5s 周期）不透传：前端从 /stats 实时拿，避免噪声
            let event = value.get("event").and_then(|v| v.as_str()).unwrap_or("");
            if event == "throughput" {
                continue;
            }
            records.push(value);
        }
    }
    Ok(records)
}

/// 代理前端拉取当前托管引擎的本机监控端点（仅放行 /slots、/stats、/status、/metrics 白名单）。
/// 经 Rust 直连 127.0.0.1，彻底绕开 WebView2 跨源 CORS 限制（如 Basalt /slots 未返回 CORS 头）与系统代理干扰。
#[tauri::command]
pub(crate) async fn fetch_engine_metrics(
    state: State<'_, ProcessState>,
    endpoint: String,
) -> Result<Option<serde_json::Value>, String> {
    if !matches!(endpoint.as_str(), "/slots" | "/stats" | "/status" | "/metrics") {
        return Err("不支持的引擎监控端点".into());
    }
    let port = {
        let guard = state.0.lock().map_err(|_| "进程状态锁已损坏")?;
        guard
            .as_ref()
            .filter(|managed| managed.status.running)
            .and_then(|managed| managed.status.webui_port.or(managed.status.port))
    };
    let Some(port) = port else {
        return Ok(None);
    };
    let url = format!("http://127.0.0.1:{port}{endpoint}");
    tauri::async_runtime::spawn_blocking(move || {
        let response = crate::system::direct_client()
            .get(&url)
            .timeout(std::time::Duration::from_millis(1500))
            .send()
            .ok()?;
        if !response.status().is_success() {
            return None;
        }
        response.json::<serde_json::Value>().ok()
    })
    .await
    .map_err(|error| format!("引擎监控请求已中断：{error}"))
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;
    use std::os::windows::io::AsRawHandle;
    use std::os::windows::process::CommandExt;

    #[test]
    fn job_terminates_nested_tree_and_excludes_managed_descendants() {
        let child = Command::new("cmd")
            .args(["/C", "ping -n 30 127.0.0.1 >nul"])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .stdin(Stdio::null())
            .creation_flags(0x08000000)
            .spawn()
            .expect("spawn cmd -> ping");

        let root_pid = child.id();
        let job = win_proc_tree::ProcessJob::create_and_assign(child.as_raw_handle())
            .expect("assign process to job object");

        // 等待子进程 ping.exe 拉起并进入 Job
        let deadline = now_ms() + 5000;
        let mut child_ping_pid = None;
        while now_ms() < deadline {
            let pids = job.query_pids();
            if let Some(&pid) = pids.iter().find(|&&p| p != root_pid) {
                child_ping_pid = Some(pid);
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(40));
        }
        let ping_pid = child_ping_pid.expect("ping.exe descendant should appear in job");

        // 托管进程运行期间，其后代 ping.exe 不应被误判为残留孤儿
        let job_pids = job.query_pids();
        let orphans_while_managed = find_orphan_servers(
            Some(root_pid),
            &job_pids,
            &["PING.EXE".to_string()],
        );
        assert!(
            !orphans_while_managed.iter().any(|p| p.pid == ping_pid),
            "managed descendant pid {ping_pid} must not be reported as orphan"
        );

        let mut managed = ManagedProcess {
            child,
            job: Some(job),
            status: ServerStatus::default(),
            request_log: None,
            webui_proxy: None,
            webui_ui: None,
        };
        kill_managed_child(&mut managed);
        drop(managed);

        assert_eq!(
            win_proc_tree::check_process_liveness(root_pid),
            win_proc_tree::ProcessLiveness::Dead
        );
        assert_eq!(
            win_proc_tree::check_process_liveness(ping_pid),
            win_proc_tree::ProcessLiveness::Dead
        );
        assert!(
            !win_proc_tree::snapshot_pid_set().contains(&ping_pid),
            "descendant pid {ping_pid} should already be cleared from process table"
        );
    }

    #[test]
    fn orphan_detector_ignores_terminated_process_with_open_handle() {
        let mut child = Command::new("cmd")
            .args(["/C", "exit 0"])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .stdin(Stdio::null())
            .creation_flags(0x08000000)
            .spawn()
            .expect("spawn short cmd");

        let dead_pid = child.id();
        let _ = child.wait();
        // 故意保持 Child 句柄不释放（模拟内核尚未回收的僵尸 EPROCESS）
        assert_eq!(
            win_proc_tree::check_process_liveness(dead_pid),
            win_proc_tree::ProcessLiveness::Dead
        );
        let orphans = find_orphan_servers(None, &[], &["cmd.exe".to_string()]);
        assert!(
            !orphans.iter().any(|p| p.pid == dead_pid),
            "already-terminated pid {dead_pid} must not be reported as orphan"
        );
        drop(child);
    }

    #[test]
    fn job_kill_on_close_terminates_descendants_without_explicit_kill() {
        let mut child = Command::new("cmd")
            .args(["/C", "ping -n 30 127.0.0.1 >nul"])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .stdin(Stdio::null())
            .creation_flags(0x08000000)
            .spawn()
            .expect("spawn cmd -> ping");

        let root_pid = child.id();
        let job = win_proc_tree::ProcessJob::create_and_assign(child.as_raw_handle())
            .expect("assign process to kill-on-close job object");

        let deadline = now_ms() + 5000;
        let mut child_ping_pid = None;
        while now_ms() < deadline {
            if let Some(&pid) = job.query_pids().iter().find(|&&p| p != root_pid) {
                child_ping_pid = Some(pid);
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(40));
        }
        let ping_pid = child_ping_pid.expect("ping.exe descendant should appear in job");

        // 不调用 kill_managed_child / terminate，直接关闭 Job 句柄（模拟主进程被安装包强杀后内核自动关闭句柄）
        drop(job);

        let wait_deadline = now_ms() + 5000;
        while now_ms() < wait_deadline {
            let root_dead = win_proc_tree::check_process_liveness(root_pid) == win_proc_tree::ProcessLiveness::Dead;
            let ping_dead = win_proc_tree::check_process_liveness(ping_pid) == win_proc_tree::ProcessLiveness::Dead;
            if root_dead && ping_dead {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(40));
        }

        let _ = child.wait();
        assert_eq!(
            win_proc_tree::check_process_liveness(root_pid),
            win_proc_tree::ProcessLiveness::Dead,
            "root process should be terminated by kernel on job handle close"
        );
        assert_eq!(
            win_proc_tree::check_process_liveness(ping_pid),
            win_proc_tree::ProcessLiveness::Dead,
            "descendant process should be terminated by kernel on job handle close"
        );
    }
}

#[cfg(test)]
mod manual_stop_tests {
    use super::*;

    #[test]
    fn manual_stop_gate_blocks_auto_start_until_cleared() {
        use std::sync::atomic::Ordering;

        set_manual_stop(true);
        assert!(manual_stop_active());
        assert!(!MANUAL_STOP_ERROR.is_empty());

        // 冷却期未到：仍阻止路由自动拉起
        MANUAL_STOP_AT.store(now_ms().saturating_sub(MANUAL_STOP_COOLDOWN_MS - 1_000), Ordering::SeqCst);
        assert!(manual_stop_active());

        // 冷却期已到：自动恢复
        MANUAL_STOP_AT.store(now_ms().saturating_sub(MANUAL_STOP_COOLDOWN_MS + 1), Ordering::SeqCst);
        assert!(!manual_stop_active());

        // 手动启动立即解除
        set_manual_stop(true);
        assert!(manual_stop_active());
        set_manual_stop(false);
        assert!(!manual_stop_active());
    }
}

#[cfg(test)]
mod basalt_probe_tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn basalt_probe_stays_pending_while_model_starting_or_loading() {
        let health_loading = json!({ "status": "loading", "load": { "percent": 15.4, "gib": 6.6 } });
        let status_starting = json!({
            "startup": { "state": "starting", "total": 1, "checked": 0, "failed": 0 },
            "models": [{ "id": "Qwen4", "status": "starting" }]
        });
        let models_starting = json!({ "data": [{ "id": "Qwen4", "status": "starting" }] });
        assert_eq!(
            evaluate_basalt_probe(
                Some((200, Some(&health_loading))),
                Some((200, Some(&status_starting))),
                Some((200, Some(&models_starting))),
                Some((503, None)),
            ),
            ProbeVerdict::Pending
        );

        // 即使 /health 已返回 200 ok，只要 /v1/status 或 /v1/models 仍显示 loading，就必须继续等待
        let health_ok = json!({ "status": "ok" });
        let status_loading = json!({
            "startup": { "state": "ready", "total": 1, "checked": 1, "failed": 0 },
            "models": [{ "id": "Qwen4", "status": "loading" }]
        });
        let models_loading = json!({ "data": [{ "id": "Qwen4", "status": "loading" }] });
        assert_eq!(
            evaluate_basalt_probe(
                Some((200, Some(&health_ok))),
                Some((200, Some(&status_loading))),
                Some((200, Some(&models_loading))),
                Some((200, Some(&json!([])))),
            ),
            ProbeVerdict::Pending
        );

        // /health 含活跃 load.percent < 100 时也必须等待
        let health_progress = json!({ "status": "ok", "load": { "percent": 62.0, "gib": 26.7 } });
        assert_eq!(
            evaluate_basalt_probe(
                Some((200, Some(&health_progress))),
                Some((200, Some(&json!({ "models": [{ "id": "Qwen4", "status": "loaded" }] })))),
                Some((200, Some(&json!({ "data": [{ "id": "Qwen4", "status": "loaded" }] })))),
                Some((200, Some(&json!([])))),
            ),
            ProbeVerdict::Pending
        );

        // 模型处于 unloaded 尚未加载完成时继续等待
        let models_unloaded = json!({ "data": [{ "id": "Qwen4", "status": "unloaded" }] });
        assert_eq!(
            evaluate_basalt_probe(
                Some((200, Some(&health_ok))),
                None,
                Some((200, Some(&models_unloaded))),
                Some((200, Some(&json!([])))),
            ),
            ProbeVerdict::Pending
        );
    }

    #[test]
    fn basalt_probe_ready_only_when_model_loaded_and_no_active_load() {
        let health_ok = json!({ "status": "ok", "load": null });
        let status_ready = json!({
            "startup": { "state": "ready", "total": 1, "checked": 1, "failed": 0 },
            "models": [{ "id": "Qwen4", "status": "loaded" }]
        });
        let models_loaded = json!({ "data": [{ "id": "Qwen4", "status": "loaded" }] });
        assert_eq!(
            evaluate_basalt_probe(
                Some((200, Some(&health_ok))),
                Some((200, Some(&status_ready))),
                Some((200, Some(&models_loaded))),
                Some((200, Some(&json!([])))),
            ),
            ProbeVerdict::Ready
        );

        // 兼容不含模型 status 字段的旧版/精简响应
        let models_plain = json!({ "data": [{ "id": "Qwen4", "object": "model" }] });
        assert_eq!(
            evaluate_basalt_probe(
                Some((200, Some(&health_ok))),
                Some((404, None)),
                Some((200, Some(&models_plain))),
                Some((200, Some(&json!([])))),
            ),
            ProbeVerdict::Ready
        );
    }

    #[test]
    fn basalt_probe_reports_failed_when_startup_check_fails() {
        let health_ok = json!({ "status": "ok" });
        let status_failed = json!({
            "startup": { "state": "ready", "total": 1, "checked": 1, "failed": 1 },
            "models": [{ "id": "Qwen4", "status": "failed", "error": "insufficient VRAM" }]
        });
        assert!(matches!(
            evaluate_basalt_probe(
                Some((200, Some(&health_ok))),
                Some((200, Some(&status_failed))),
                None,
                None,
            ),
            ProbeVerdict::Failed(_)
        ));
    }
}


