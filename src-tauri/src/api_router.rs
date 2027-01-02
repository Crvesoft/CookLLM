//! 动态换载（Dynamic Load）常驻路由。
//!
//! 在独立端口提供 OpenAI 兼容入口：解析请求体中的 `model` 字段，映射到已配置的
//! `(modelId, profileId)`，必要时复用 `process::start_server_auto` 关闭旧引擎进程树
//! 并按目标预设启动新引擎（可跨引擎），等待引擎就绪后转发请求，响应（含 SSE）按字节透传。
//! 用户在主界面手动停止服务后，路由只返回 503 拒绝，不再自动拉起引擎。
//!
//! 仅依赖标准库 + serde_json；不改动任何预设端口与启动参数。

use std::collections::HashSet;
use std::io::{self, Read, Write};
use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread;
use std::time::{Duration, Instant};

use serde::Serialize;
use tauri::{AppHandle, Manager};

use crate::config::{read_config, AppConfig};
use crate::process::{self, ProcessState, ServerStatus};
use crate::server_args::resolve_api_key;
use crate::webui_proxy::connect_host;

const MAX_HEAD_BYTES: usize = 64 * 1024;
const MAX_BODY_BYTES: usize = 64 * 1024 * 1024;
const IO_POLL: Duration = Duration::from_millis(500);
const DEFAULT_ROUTER_PORT: u16 = 9930;

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct DynamicLoadStatus {
    enabled: bool,
    port: u16,
    host: String,
    running: bool,
}

#[derive(Default)]
pub(crate) struct RouterState(pub(crate) Mutex<Option<DynamicLoadRouter>>);

pub(crate) struct DynamicLoadRouter {
    shutdown: Arc<AtomicBool>,
    handle: Option<thread::JoinHandle<()>>,
}

/// 切换前等待在途请求自然结束的上限；超时则返回错误，不强行杀掉正在生成/流式返回的引擎。
const DRAIN_TIMEOUT: Duration = Duration::from_secs(30);

/// 动态换载并发协调状态：
/// - `switching`：同一时刻只允许一路请求执行「切换 + 等待就绪」，其余请求排队等待；
/// - `active`：已绑定到当前运行中引擎、正在转发（含 SSE 流式返回）的请求数；
///   切换不同目标前必须等在途请求归零，避免后到请求把正在处理的引擎杀掉。
#[derive(Default)]
struct SwitchState {
    switching: bool,
    loading_alias: Option<String>,
    active: usize,
}

static SWITCH_STATE: Mutex<SwitchState> = Mutex::new(SwitchState {
    switching: false,
    loading_alias: None,
    active: 0,
});
static SWITCH_COND: Condvar = Condvar::new();

fn switch_state() -> MutexGuard<'static, SwitchState> {
    SWITCH_STATE
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// 在途请求凭据：转发（含流式响应）结束后 Drop，归还 `active` 计数并唤醒等待中的切换请求。
struct ActiveRequest;

impl Drop for ActiveRequest {
    fn drop(&mut self) {
        let mut state = switch_state();
        state.active = state.active.saturating_sub(1);
        if state.active == 0 {
            SWITCH_COND.notify_all();
        }
    }
}

impl Drop for DynamicLoadRouter {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::SeqCst);
        // 等待监听线程退出并释放旧端口，避免紧接着用相同端口重建路由时绑定失败（Windows 下无 SO_REUSEADDR）
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

#[tauri::command]
pub(crate) fn get_dynamic_load_status(app: AppHandle) -> Result<DynamicLoadStatus, String> {
    let config = read_config(&app)?;
    let running = app
        .state::<RouterState>()
        .0
        .lock()
        .map(|guard| guard.is_some())
        .unwrap_or(false);
    Ok(DynamicLoadStatus {
        enabled: config.dynamic_load_enabled,
        port: config.dynamic_load_port,
        host: config.dynamic_load_host.clone(),
        running,
    })
}

/// 轻量文件日志：写入 app_data_dir/dynamic_load.log，便于排查启动与切换问题。
fn trace_router(app: &AppHandle, message: impl AsRef<str>) {
    let Ok(dir) = app.path().app_data_dir() else { return };
    let _ = std::fs::create_dir_all(&dir);
    let path = dir.join("dynamic_load.log");
    if std::fs::metadata(&path)
        .map(|meta| meta.len() > 1024 * 1024)
        .unwrap_or(false)
    {
        let _ = std::fs::rename(&path, dir.join("dynamic_load.log.old"));
    }
    if let Ok(mut file) = std::fs::OpenOptions::new().create(true).append(true).open(&path) {
        let _ = writeln!(file, "[{}] {}", crate::now_ms(), message.as_ref());
    }
}

/// 按当前配置同步常驻路由：关闭旧监听并按新开关/端口/地址重建。
/// 端口被占用或与预设端口冲突时记录错误并停止路由，不影响配置保存本身。
pub(crate) fn sync_router(app: &AppHandle) {
    let config = match read_config(app) {
        Ok(config) => config,
        Err(error) => {
            trace_router(app, format!("sync: read_config failed: {error}"));
            process::emit_log(app, "stderr", format!("热切换路由：读取配置失败：{error}"));
            return;
        }
    };
    let port = config.dynamic_load_port;
    let host = config.dynamic_load_host.clone();
    trace_router(
        app,
        format!(
            "sync: enabled={} host={} port={}",
            config.dynamic_load_enabled, host, port
        ),
    );

    let state = app.state::<RouterState>();
    let Ok(mut guard) = state.0.lock() else {
        trace_router(app, "sync: RouterState mutex poisoned");
        return;
    };
    // take + Drop 关闭上一轮监听线程
    drop(guard.take());

    if !config.dynamic_load_enabled {
        trace_router(app, "sync: disabled, skip");
        return;
    }
    if let Err(error) = validate_router_config(&config) {
        trace_router(app, format!("sync: validate failed: {error}"));
        process::emit_log(app, "stderr", format!("热切换路由未启动：{error}"));
        return;
    }
    let bind_addr = match (host.as_str(), port).to_socket_addrs() {
        Ok(mut addrs) => match addrs.next() {
            Some(addr) => addr,
            None => {
                trace_router(app, "sync: bind address invalid (no address)");
                process::emit_log(app, "stderr", "热切换路由未启动：监听地址无效");
                return;
            }
        },
        Err(error) => {
            trace_router(app, format!("sync: bind address invalid: {error}"));
            process::emit_log(app, "stderr", format!("热切换路由未启动：监听地址无效：{error}"));
            return;
        }
    };
    // 旧进程刚退出时端口可能短暂未释放（Windows 上常见），重试几次再判定失败
    let mut bind_attempt = 0u8;
    let listener = loop {
        match TcpListener::bind(bind_addr) {
            Ok(listener) => break listener,
            Err(error) if bind_attempt < 5 => {
                bind_attempt += 1;
                trace_router(app, format!("sync: bind {bind_addr} attempt {bind_attempt} failed: {error}"));
                thread::sleep(Duration::from_millis(300));
            }
            Err(error) => {
                trace_router(app, format!("sync: bind {bind_addr} failed: {error}"));
                process::emit_log(
                    app,
                    "stderr",
                    format!("热切换路由未启动：端口 {port} 绑定失败（{error}），请修改热切换路由端口或检查端口占用"),
                );
                return;
            }
        }
    };
    if let Err(error) = listener.set_nonblocking(true) {
        trace_router(app, format!("sync: set_nonblocking failed: {error}"));
        process::emit_log(app, "stderr", format!("热切换路由未启动：设置非阻塞监听失败：{error}"));
        return;
    }
    let shutdown = Arc::new(AtomicBool::new(false));
    let flag = Arc::clone(&shutdown);
    let app_handle = app.clone();
    let handle = match thread::Builder::new()
        .name("cookllm-dynamic-load".into())
        .spawn(move || accept_loop(listener, app_handle, flag))
    {
        Ok(handle) => handle,
        Err(error) => {
            trace_router(app, format!("sync: spawn accept thread failed: {error}"));
            process::emit_log(app, "stderr", format!("热切换路由未启动：监听线程创建失败：{error}"));
            return;
        }
    };
    *guard = Some(DynamicLoadRouter { shutdown, handle: Some(handle) });
    trace_router(app, format!("sync: router listening on {bind_addr}"));
    process::emit_log(app, "system", format!("热切换路由已就绪：http://{host}:{port}/v1"));
}

fn validate_router_config(config: &AppConfig) -> Result<(), String> {
    let port = config.dynamic_load_port;
    if port == 0 {
        return Err("路由端口必须在 1~65535 之间".into());
    }
    let mut reserved: HashSet<u16> = HashSet::new();
    for model in &config.models {
        for profile in &model.profiles {
            reserved.insert(profile.port);
            if let Some(next) = profile.port.checked_add(1) {
                reserved.insert(next);
            }
        }
    }
    for profile in &config.profiles {
        reserved.insert(profile.port);
        if let Some(next) = profile.port.checked_add(1) {
            reserved.insert(next);
        }
    }
    if reserved.contains(&port) {
        return Err(format!(
            "路由端口 {port} 与预设端口或内置 WebUI 代理端口冲突，请改用其它独立端口（默认 {DEFAULT_ROUTER_PORT}）"
        ));
    }
    Ok(())
}

fn accept_loop(listener: TcpListener, app: AppHandle, shutdown: Arc<AtomicBool>) {
    while !shutdown.load(Ordering::SeqCst) {
        match listener.accept() {
            Ok((client, _)) => {
                let app_handle = app.clone();
                let flag = Arc::clone(&shutdown);
                let _ = thread::Builder::new()
                    .name("cookllm-dl-conn".into())
                    .spawn(move || {
                        if flag.load(Ordering::SeqCst) {
                            return;
                        }
                        let _ = client.set_nodelay(true);
                        let _ = client.set_read_timeout(Some(IO_POLL));
                        handle_client(client, &app_handle, &flag);
                    });
            }
            Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                thread::sleep(Duration::from_millis(50))
            }
            Err(_) => thread::sleep(Duration::from_millis(100)),
        }
    }
}

#[derive(Debug, Clone)]
struct Route {
    model_id: String,
    profile_id: String,
    alias: String,
    /// 是否在 `/v1/models` 中对外列出；`别名#预设ID` 仅作兼容解析，不暴露给模型列表。
    listed: bool,
    /// 是否为「别名@预设名」变体；设置中关闭「列表含预设」时不再对外列出。
    preset_variant: bool,
    /// 该路由指向的预设是否就是所属模型的默认预设（用于 404 提示去重）。
    default_preset: bool,
    host: String,
    engine_api_key: Option<String>,
    engine_type: String,
}

/// 构建 model → (模型, 预设) 映射：默认别名指向默认预设，另支持 `别名@预设名` 精确指定；
/// `别名#预设ID` 仅用于兼容旧客户端解析，不会出现在 `/v1/models` 列表中。
fn build_routes(config: &AppConfig) -> Vec<Route> {
    let mut routes = Vec::new();
    let mut seen = HashSet::new();
    for model in &config.models {
        let alias = model
            .display_name
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(model.name.as_str())
            .to_string();
        if alias.is_empty() {
            continue;
        }
        let primary = model
            .default_profile_id
            .as_deref()
            .and_then(|id| model.profiles.iter().find(|p| p.id == id))
            .or_else(|| model.profiles.first())
            .or_else(|| config.profiles.first());
        let primary_id = primary.map(|profile| profile.id.clone());
        if let Some(profile) = primary {
            let key = alias.to_ascii_lowercase();
            if seen.insert(key) {
                routes.push(Route {
                    model_id: model.id.clone(),
                    profile_id: profile.id.clone(),
                    alias: alias.clone(),
                    listed: true,
                    preset_variant: false,
                    default_preset: true,
                    host: profile.host.clone(),
                    engine_api_key: resolve_api_key(&profile.extra_args, profile.api_key.as_deref()),
                    engine_type: engine_type_for_profile(config, profile),
                });
            }
        }
        for profile in &model.profiles {
            let is_default_preset = primary_id.as_deref() == Some(profile.id.as_str());
            let by_name = format!("{}@{}", alias, profile.name);
            let by_id = format!("{}#{}", alias, profile.id);
            for (name, listed, preset_variant) in [(by_name, true, true), (by_id, false, false)] {
                let lower = name.to_ascii_lowercase();
                if seen.insert(lower) {
                    routes.push(Route {
                        model_id: model.id.clone(),
                        profile_id: profile.id.clone(),
                        alias: name,
                        listed,
                        preset_variant,
                        default_preset: is_default_preset,
                        host: profile.host.clone(),
                        engine_api_key: resolve_api_key(&profile.extra_args, profile.api_key.as_deref()),
                        engine_type: engine_type_for_profile(config, profile),
                    });
                }
            }
        }
    }
    routes
}

/// `/v1/models` 是否列出：关闭「列表含预设」时仅保留默认别名。
fn listed_in_models(route: &Route, with_presets: bool) -> bool {
    route.listed && (with_presets || !route.preset_variant)
}

/// 404 提示里的可用模型示例：与 `/v1/models` 保持一致，
/// 并跳过与默认别名重复的「别名@默认预设名」条目（手动填写仍可命中）。
fn listed_in_hint(route: &Route, with_presets: bool) -> bool {
    listed_in_models(route, with_presets) && !(route.preset_variant && route.default_preset)
}

fn engine_type_for_profile(config: &AppConfig, profile: &crate::config::Profile) -> String {
    let path = profile
        .engine_id
        .as_deref()
        .and_then(|id| config.engines.iter().find(|e| e.id == id))
        .map(|e| e.path.as_str())
        .unwrap_or(config.server_path.as_str());
    let lower = path.to_ascii_lowercase();
    if lower.contains("basalt") {
        "basalt".into()
    } else if lower.contains("polystrata") || lower.contains("strata-poly") {
        "polystrata".into()
    } else if lower.contains("ninfer") {
        "ninfer".into()
    } else {
        String::new()
    }
}

fn find_route<'a>(routes: &'a [Route], requested: &str) -> Option<&'a Route> {
    let needle = requested.trim();
    if let Some(exact) = routes.iter().find(|route| route.alias.eq_ignore_ascii_case(needle)) {
        return Some(exact);
    }
    // 部分客户端会把思考强度等参数拼在模型名后（如 "Qwen4 35B A3B NVFP4 Xhigh"）：
    // 精确匹配失败时退化为最长别名前缀匹配，后缀必须以空格分隔，避免误命中 @预设 / #ID 变体。
    routes
        .iter()
        .filter(|route| {
            needle.len() > route.alias.len()
                && needle.as_bytes()[route.alias.len()] == b' '
                && needle[..route.alias.len()].eq_ignore_ascii_case(route.alias.as_str())
        })
        .max_by_key(|route| route.alias.len())
}

struct Target {
    host: String,
    port: u16,
    api_key: Option<String>,
}

fn current_status(state: &ProcessState) -> Option<ServerStatus> {
    let mut guard = state.0.lock().ok()?;
    let managed = guard.as_mut()?;
    match managed.child.try_wait() {
        Ok(Some(_)) => {
            *guard = None;
            None
        }
        Ok(None) => Some(managed.status.clone()),
        Err(_) => None,
    }
}

enum EnsureError {
    /// 目标正在加载（等待就绪模式或返回 503 模式），客户端可稍后重试
    Loading(String),
    /// 已加载的模型仍有在途请求，暂时不切换，客户端可稍后重试
    Busy(String),
    /// 用户已在主界面手动停止服务：路由不得再自动拉起引擎，等待用户手动重新启动
    Stopped,
    Failed(String),
}

/// 用户手动停止服务时由 `process::stop_server_internal` 调用：唤醒所有排队/等待中的切换请求立即检查闸门退出。
pub(crate) fn notify_service_stopped() {
    SWITCH_COND.notify_all();
}

/// 当前进程状态是否对应该路由（只看模型/预设，不看是否就绪）。
fn matching_status(state: &ProcessState, route: &Route) -> Option<ServerStatus> {
    let status = current_status(state)?;
    if !status.running {
        return None;
    }
    if status.model_id.as_deref() != Some(route.model_id.as_str())
        || status.profile_id.as_deref() != Some(route.profile_id.as_str())
    {
        return None;
    }
    Some(status)
}

fn target_for(route: &Route, status: &ServerStatus) -> Option<Target> {
    Some(Target {
        host: connect_host(&route.host).to_string(),
        port: status.port?,
        api_key: route.engine_api_key.clone(),
    })
}

/// 已加载且已就绪的目标才走快路径；端口已监听但权重未加载完时不能直接转发。
fn ready_target(state: &ProcessState, route: &Route) -> Option<Target> {
    let status = matching_status(state, route)?;
    if !status.ready {
        return None;
    }
    target_for(route, &status)
}

fn switch_timeout(route: &Route) -> Duration {
    if route.engine_type == "basalt" {
        Duration::from_secs(300)
    } else {
        Duration::from_secs(120)
    }
}

fn wait_until_ready(
    app: &AppHandle,
    state: &ProcessState,
    route: &Route,
    target: Target,
    timeout: Duration,
    pid: Option<u32>,
) -> Result<Target, EnsureError> {
    let started = Instant::now();
    loop {
        // 用户手动停止服务后立即放弃等待，不再把刚关掉的引擎重新带起来
        if process::manual_stop_active() {
            return Err(EnsureError::Stopped);
        }
        match current_status(state) {
            Some(current)
                if current.running
                    && pid.map_or(true, |expected| current.pid == Some(expected))
                    && current.model_id.as_deref() == Some(route.model_id.as_str())
                    && current.profile_id.as_deref() == Some(route.profile_id.as_str()) =>
            {
                if current.ready {
                    return Ok(target);
                }
            }
            _ => {
                return Err(EnsureError::Failed(format!(
                    "模型「{}」进程意外退出，请检查日志",
                    route.alias
                )))
            }
        }
        // 启动探测线程明确失败（引擎报错/启动超时）时快速返回，不等满整个超时
        if let crate::TrayServerState::Failed { error, .. } = crate::get_tray_state() {
            trace_router(app, format!("ensure: probe failed for {}: {error}", route.alias));
            return Err(EnsureError::Failed(format!(
                "模型「{}」启动失败：{error}",
                route.alias
            )));
        }
        if started.elapsed() >= timeout {
            return Err(EnsureError::Failed(format!(
                "模型「{}」加载超时（{} 秒），请检查日志",
                route.alias,
                timeout.as_secs()
            )));
        }
        thread::sleep(Duration::from_millis(300));
    }
}

enum SwitchOutcome {
    /// 已切换并确认就绪
    Ready(Target),
    /// 「返回 503」模式下仅发起加载，不等待就绪
    Loading,
}

fn finish_ready(app: &AppHandle, ready: Result<Target, EnsureError>) -> Result<SwitchOutcome, EnsureError> {
    match &ready {
        Ok(target) => trace_router(app, format!("ensure: ready on port {}", target.port)),
        Err(EnsureError::Failed(message)) => trace_router(app, format!("ensure: failed: {message}")),
        Err(EnsureError::Busy(message)) => trace_router(app, format!("ensure: busy: {message}")),
        Err(EnsureError::Loading(alias)) => trace_router(app, format!("ensure: loading {alias}")),
        Err(EnsureError::Stopped) => trace_router(app, "ensure: aborted, service manually stopped"),
    }
    ready.map(SwitchOutcome::Ready)
}

/// 等待所有在途请求转发结束；返回 false 表示超时。
fn wait_for_drain(timeout: Duration) -> bool {
    let started = Instant::now();
    loop {
        let guard = switch_state();
        if guard.active == 0 {
            return true;
        }
        if started.elapsed() >= timeout {
            return false;
        }
        let remaining = timeout.saturating_sub(started.elapsed());
        let _ = SWITCH_COND
            .wait_timeout(guard, remaining.min(Duration::from_millis(200)))
            .unwrap_or_else(|poisoned| poisoned.into_inner());
    }
}

/// 执行一次切换（调用方已持有切换权并置 `switching = true`）：
/// 先等在途请求自然结束，再按需启动/等待目标引擎就绪，避免在途生成被中途杀掉。
fn perform_switch(
    app: &AppHandle,
    state: &ProcessState,
    route: &Route,
    timeout: Duration,
    reject_immediately: bool,
) -> Result<SwitchOutcome, EnsureError> {
    if process::manual_stop_active() {
        return Err(EnsureError::Stopped);
    }
    // 1. 等在途请求归零；超时返回明确错误而不是强行杀引擎
    if !wait_for_drain(DRAIN_TIMEOUT) {
        if process::manual_stop_active() {
            return Err(EnsureError::Stopped);
        }
        return Err(EnsureError::Busy(format!(
            "当前有请求正在使用已加载的模型，暂时无法切换到「{}」，请稍后重试",
            route.alias
        )));
    }
    // 等待排空期间用户可能已点击停止服务：此时绝不继续拉起新引擎
    if process::manual_stop_active() {
        return Err(EnsureError::Stopped);
    }

    // 2. 等待期间目标可能已由界面或上一路请求启动：就绪则复用，加载中则只等不重启
    if let Some(target) = ready_target(state, route) {
        return Ok(SwitchOutcome::Ready(target));
    }
    if let Some(status) = matching_status(state, route) {
        let target = target_for(route, &status)
            .ok_or_else(|| EnsureError::Failed("热切换路由：新引擎未返回监听端口".into()))?;
        if reject_immediately {
            return Ok(SwitchOutcome::Loading);
        }
        let ready = wait_until_ready(app, state, route, target, timeout, status.pid);
        return finish_ready(app, ready);
    }

    // 3. 真正切换：关闭旧引擎并按目标预设启动新引擎
    if let Some(previous) = current_status(state).filter(|status| status.running) {
        trace_router(
            app,
            format!(
                "ensure: switching from {:?}/{:?} to {} / {}",
                previous.model_id, previous.profile_id, route.model_id, route.profile_id
            ),
        );
    }
    let status = process::start_server_auto(app, state, &route.model_id, &route.profile_id)
        .map_err(|error| {
            if error == process::MANUAL_STOP_ERROR || process::manual_stop_active() {
                EnsureError::Stopped
            } else {
                EnsureError::Failed(format!("启动模型「{}」失败：{error}", route.alias))
            }
        })?;
    let port = status
        .port
        .ok_or_else(|| EnsureError::Failed("热切换路由：新引擎未返回监听端口".into()))?;
    let target = Target {
        host: connect_host(&route.host).to_string(),
        port,
        api_key: route.engine_api_key.clone(),
    };
    trace_router(
        app,
        format!(
            "ensure: switched to {} / {} (pid {:?})",
            route.model_id, route.profile_id, status.pid
        ),
    );
    if reject_immediately {
        return Ok(SwitchOutcome::Loading);
    }
    let ready = wait_until_ready(app, state, route, target, timeout, status.pid);
    finish_ready(app, ready)
}

/// 为目标请求取得可用的引擎地址，并登记为在途请求（返回的 `ActiveRequest` 在转发结束后 Drop）。
/// 同目标已就绪时直接快速返回；需要切换时排队串行执行，避免并发请求互相杀引擎。
fn ensure_target(
    app: &AppHandle,
    config: &AppConfig,
    route: &Route,
) -> Result<(Target, ActiveRequest), EnsureError> {
    let state = app.state::<ProcessState>();
    let timeout = switch_timeout(route);
    let reject_immediately = config.dynamic_load_mode.eq_ignore_ascii_case("reject");
    let deadline = Instant::now() + timeout + DRAIN_TIMEOUT;

    // 判定与登记放在同一临界区，避免与正在进行的切换竞争
    {
        let mut guard = switch_state();
        loop {
            // 用户手动停止服务后，路由请求立即以 503 拒绝，不排队、不拉起引擎
            if process::manual_stop_active() {
                return Err(EnsureError::Stopped);
            }
            if !guard.switching {
                break;
            }
            // 「返回 503」模式下不排队：目标不是正在加载的那个时直接提示
            if reject_immediately && guard.loading_alias.as_deref() != Some(route.alias.as_str()) {
                let loading = guard
                    .loading_alias
                    .clone()
                    .unwrap_or_else(|| route.alias.clone());
                return Err(EnsureError::Loading(loading));
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err(EnsureError::Failed(format!(
                    "等待模型「{}」就绪超时，请检查日志",
                    route.alias
                )));
            }
            let (next, _) = SWITCH_COND
                .wait_timeout(guard, remaining.min(Duration::from_millis(500)))
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            guard = next;
        }

        // 快路径：目标已加载且已就绪，直接登记在途并转发
        if let Some(target) = ready_target(&state, route) {
            guard.active += 1;
            return Ok((target, ActiveRequest));
        }

        // 抢占切换权：其余请求随后排队等待本次切换结果
        guard.switching = true;
        guard.loading_alias = Some(route.alias.clone());
    }

    let result = perform_switch(app, &state, route, timeout, reject_immediately);

    // 释放切换权并唤醒等待中的请求；成功时就地登记本次请求的在途计数，
    // 防止刚就绪的引擎在转发前被下一位等待者切走。
    let mut guard = switch_state();
    guard.switching = false;
    guard.loading_alias = None;
    match result {
        Ok(SwitchOutcome::Ready(target)) => {
            guard.active += 1;
            SWITCH_COND.notify_all();
            Ok((target, ActiveRequest))
        }
        Ok(SwitchOutcome::Loading) => {
            SWITCH_COND.notify_all();
            Err(EnsureError::Loading(route.alias.clone()))
        }
        Err(error) => {
            SWITCH_COND.notify_all();
            Err(error)
        }
    }
}

fn handle_client(mut client: TcpStream, app: &AppHandle, shutdown: &AtomicBool) {
    let config = match read_config(app) {
        Ok(config) => config,
        Err(error) => {
            let _ = write_json(&mut client, 500, &error_response(&format!("读取配置失败：{error}"), "server_error"));
            return;
        }
    };
    let (head, leftover) = match read_head(&mut client, shutdown) {
        Ok(head) => head,
        Err(_) => return,
    };
    let (method, target) = request_line(&head);
    let headers = parse_headers(&head);
    let path = target.split(['?', '#']).next().unwrap_or("");
    // 探活端点不要求鉴权，方便客户端/运维工具检查路由是否在线
    if method.eq_ignore_ascii_case("GET") && (path == "/health" || path == "/v1/health") {
        let _ = write_json(&mut client, 200, &serde_json::json!({ "status": "ok", "service": "cookllm-dynamic-load" }));
        return;
    }
    let expected_key = config
        .dynamic_load_api_key
        .as_deref()
        .map(str::trim)
        .filter(|key| !key.is_empty());
    if let Some(expected) = expected_key {
        let authorized = header_value(&headers, "authorization")
            .and_then(|value| value.strip_prefix("Bearer "))
            .map(|token| token.trim() == expected)
            .unwrap_or(false)
            || header_value(&headers, "x-api-key")
                .map(|value| value.trim() == expected)
                .unwrap_or(false);
        if !authorized {
            let _ = write_json(
                &mut client,
                401,
                &error_response("热切换路由 API Key 无效或缺失", "authentication_error"),
            );
            return;
        }
    }

    if method.eq_ignore_ascii_case("GET") && path == "/v1/models" {
        let routes = build_routes(&config);
        let data: Vec<serde_json::Value> = routes
            .iter()
            .filter(|route| listed_in_models(route, config.dynamic_load_list_presets))
            .map(|route| {
                serde_json::json!({
                    "id": route.alias,
                    "object": "model",
                    "created": 0,
                    "owned_by": "cookllm"
                })
            })
            .collect();
        let body = serde_json::json!({ "object": "list", "data": data });
        let _ = write_json(&mut client, 200, &body);
        return;
    }

    if !path.starts_with("/v1/") {
        let _ = write_json(
            &mut client,
            404,
            &error_response("热切换路由仅提供 /v1 兼容接口", "not_found_error"),
        );
        return;
    }

    let was_chunked = header_value(&headers, "transfer-encoding")
        .map(|value| value.to_ascii_lowercase().contains("chunked"))
        .unwrap_or(false);
    // 部分客户端（如 curl 大请求体）会先等 100 Continue 再发送 body
    if header_value(&headers, "expect")
        .map(|value| value.trim().eq_ignore_ascii_case("100-continue"))
        .unwrap_or(false)
    {
        let _ = client.write_all(b"HTTP/1.1 100 Continue\r\n\r\n");
        let _ = client.flush();
    }
    let body = match read_body(&mut client, &headers, was_chunked, shutdown, leftover) {
        Ok(body) => body,
        Err(BodyError::TooLarge) => {
            let _ = write_json(&mut client, 413, &error_response("请求体超过 64MB 上限", "invalid_request_error"));
            return;
        }
        Err(BodyError::Io) => return,
    };
    let requested_model = match extract_model(&body) {
        Some(model) => model,
        None => {
            let _ = write_json(
                &mut client,
                400,
                &error_response("请求体缺少 model 字段，热切换路由无法选择模型", "invalid_request_error"),
            );
            return;
        }
    };
    let routes = build_routes(&config);
    let Some(route) = find_route(&routes, &requested_model) else {
        let preview: Vec<&str> = routes
            .iter()
            .filter(|route| listed_in_hint(route, config.dynamic_load_list_presets))
            .take(6)
            .map(|route| route.alias.as_str())
            .collect();
        let hint = if preview.is_empty() {
            "当前没有可用模型，请先在 CookLLM 中导入并配置模型预设".to_string()
        } else {
            format!("可用模型见 GET /v1/models，例如：{}", preview.join("、"))
        };
        let _ = write_json(
            &mut client,
            404,
            &error_response(
                &format!("未找到模型「{requested_model}」的运行预设（{hint}）"),
                "not_found_error",
            ),
        );
        return;
    };
    process::emit_log(
        app,
        "system",
        format!("热切换路由：请求 model={requested_model} → {} / {}", route.alias, route.profile_id),
    );
    trace_router(
        app,
        format!("req: model={requested_model} -> {} / {}", route.model_id, route.profile_id),
    );
    // `_active` 必须在整个转发（含 SSE 流式响应）期间存活，转发结束 Drop 时归还计数
    let (target, _active) = match ensure_target(app, &config, route) {
        Ok(admitted) => admitted,
        Err(EnsureError::Loading(alias)) => {
            let _ = write_json_with_header(
                &mut client,
                503,
                &error_response(&format!("正在加载模型「{alias}」，请稍后重试"), "model_loading"),
                "Retry-After: 5\r\n",
            );
            return;
        }
        Err(EnsureError::Busy(message)) => {
            let _ = write_json_with_header(
                &mut client,
                503,
                &error_response(&message, "model_busy"),
                "Retry-After: 5\r\n",
            );
            return;
        }
        Err(EnsureError::Stopped) => {
            trace_router(app, format!("req: rejected, service manually stopped ({})", route.alias));
            let _ = write_json_with_header(
                &mut client,
                503,
                &error_response(process::MANUAL_STOP_ERROR, "service_stopped"),
                "Retry-After: 30\r\n",
            );
            return;
        }
        Err(EnsureError::Failed(message)) => {
            let _ = write_json(&mut client, 500, &error_response(&message, "server_error"));
            return;
        }
    };

    let upstream_addr = (target.host.as_str(), target.port)
        .to_socket_addrs()
        .ok()
        .and_then(|mut addrs| addrs.next())
        .unwrap_or_else(|| SocketAddr::from(([127, 0, 0, 1], target.port)));
    let mut upstream = match TcpStream::connect_timeout(&upstream_addr, Duration::from_secs(10)) {
        Ok(stream) => stream,
        Err(error) => {
            let _ = write_json(
                &mut client,
                502,
                &error_response(&format!("连接引擎失败：{error}"), "server_error"),
            );
            return;
        }
    };
    let _ = upstream.set_nodelay(true);
    let _ = upstream.set_read_timeout(Some(IO_POLL));

    let rewritten = rewrite_request_head(
        &head,
        &method,
        &target.host,
        target.port,
        target.api_key.as_deref(),
        body.len(),
        was_chunked,
    );
    if upstream.write_all(&rewritten).is_err() || upstream.write_all(&body).is_err() {
        let _ = write_json(&mut client, 502, &error_response("转发请求到引擎失败", "server_error"));
        return;
    }
    let _ = upstream.flush();
    // 不能 shutdown(Write)：请求已带 Content-Length + Connection: close，部分引擎（如 Basalt）
    // 会把客户端半关闭误判成取消请求，直接返回空内容。
    pump_response(&mut upstream, &mut client, shutdown);
}

const STREAM_IDLE_TIMEOUT: Duration = Duration::from_secs(30 * 60);

fn pump_response(upstream: &mut TcpStream, client: &mut TcpStream, shutdown: &AtomicBool) {
    let mut buf = [0u8; 16 * 1024];
    let mut last_data = Instant::now();
    loop {
        match upstream.read(&mut buf) {
            Ok(0) => {
                let _ = client.shutdown(Shutdown::Write);
                return;
            }
            Ok(n) => {
                last_data = Instant::now();
                if client.write_all(&buf[..n]).is_err() {
                    return;
                }
                let _ = client.flush();
            }
            Err(error) if retryable(&error) => {
                if shutdown.load(Ordering::SeqCst) || last_data.elapsed() > STREAM_IDLE_TIMEOUT {
                    return;
                }
            }
            Err(_) => return,
        }
    }
}

fn retryable(error: &io::Error) -> bool {
    matches!(
        error.kind(),
        io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut | io::ErrorKind::Interrupted
    )
}

fn read_some(stream: &mut TcpStream, buf: &mut [u8], shutdown: &AtomicBool) -> io::Result<usize> {
    loop {
        match stream.read(buf) {
            Ok(n) => return Ok(n),
            Err(error) if retryable(&error) => {
                if shutdown.load(Ordering::SeqCst) {
                    return Ok(0);
                }
            }
            Err(error) => return Err(error),
        }
    }
}

const HEAD_TIMEOUT: Duration = Duration::from_secs(30);
const BODY_TIMEOUT: Duration = Duration::from_secs(120);

fn read_head(client: &mut TcpStream, shutdown: &AtomicBool) -> io::Result<(Vec<u8>, Vec<u8>)> {
    let started = Instant::now();
    let mut pending = Vec::new();
    let mut buf = [0u8; 16 * 1024];
    loop {
        if let Some(pos) = pending.windows(4).position(|w| w == b"\r\n\r\n") {
            // head 之后可能已经粘包读到了请求体开头，必须留给 read_body，不能丢弃
            let leftover = pending.split_off(pos + 4);
            return Ok((pending, leftover));
        }
        if pending.len() > MAX_HEAD_BYTES {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "head too large"));
        }
        if started.elapsed() > HEAD_TIMEOUT {
            return Err(io::Error::new(io::ErrorKind::TimedOut, "head timeout"));
        }
        let n = read_some(client, &mut buf, shutdown)?;
        if n == 0 {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "client closed"));
        }
        pending.extend_from_slice(&buf[..n]);
    }
}

#[derive(Debug)]
enum BodyError {
    TooLarge,
    Io,
}

fn read_body(
    client: &mut TcpStream,
    headers: &[(String, String)],
    chunked: bool,
    shutdown: &AtomicBool,
    leftover: Vec<u8>,
) -> Result<Vec<u8>, BodyError> {
    let started = Instant::now();
    let mut buf = [0u8; 16 * 1024];
    if chunked {
        let mut decoded = Vec::new();
        let mut raw = leftover;
        loop {
            let line_end = loop {
                if let Some(pos) = raw.windows(2).position(|w| w == b"\r\n") {
                    break pos;
                }
                if raw.len() > 4096 {
                    return Err(BodyError::TooLarge);
                }
                if started.elapsed() > BODY_TIMEOUT {
                    return Err(BodyError::Io);
                }
                let n = read_some(client, &mut buf, shutdown).map_err(|_| BodyError::Io)?;
                if n == 0 {
                    return Err(BodyError::Io);
                }
                raw.extend_from_slice(&buf[..n]);
            };
            let size_line = String::from_utf8_lossy(&raw[..line_end]).trim().to_string();
            raw.drain(..line_end + 2);
            let size = size_line
                .split(';')
                .next()
                .unwrap_or("")
                .trim()
                .parse::<usize>()
                .map_err(|_| BodyError::Io)?;
            if size == 0 {
                return Ok(decoded);
            }
            if decoded.len().saturating_add(size) > MAX_BODY_BYTES {
                return Err(BodyError::TooLarge);
            }
            while raw.len() < size + 2 {
                if started.elapsed() > BODY_TIMEOUT {
                    return Err(BodyError::Io);
                }
                let n = read_some(client, &mut buf, shutdown).map_err(|_| BodyError::Io)?;
                if n == 0 {
                    return Err(BodyError::Io);
                }
                raw.extend_from_slice(&buf[..n]);
            }
            decoded.extend_from_slice(&raw[..size]);
            raw.drain(..size + 2);
        }
    }
    let len = header_value(headers, "content-length")
        .and_then(|value| value.trim().parse::<usize>().ok())
        .unwrap_or(0);
    if len > MAX_BODY_BYTES {
        return Err(BodyError::TooLarge);
    }
    let mut body = leftover;
    if body.len() > len {
        body.truncate(len);
    }
    while body.len() < len {
        if started.elapsed() > BODY_TIMEOUT {
            return Err(BodyError::Io);
        }
        let n = read_some(client, &mut buf, shutdown).map_err(|_| BodyError::Io)?;
        if n == 0 {
            return Err(BodyError::Io);
        }
        let take = n.min(len - body.len());
        body.extend_from_slice(&buf[..take]);
    }
    Ok(body)
}

fn extract_model(body: &[u8]) -> Option<String> {
    let value: serde_json::Value = serde_json::from_slice(body).ok()?;
    let model = value.get("model")?.as_str()?.trim();
    if model.is_empty() {
        None
    } else {
        Some(model.to_string())
    }
}

fn request_line(head: &[u8]) -> (String, String) {
    let text = String::from_utf8_lossy(head);
    let mut parts = text.split_whitespace();
    (
        parts.next().unwrap_or_default().to_string(),
        parts.next().unwrap_or_default().to_string(),
    )
}

fn parse_headers(head: &[u8]) -> Vec<(String, String)> {
    let text = String::from_utf8_lossy(head);
    let mut lines = text.split("\r\n").skip(1);
    let mut headers = Vec::new();
    for line in lines.by_ref() {
        if line.is_empty() {
            break;
        }
        if let Some((name, value)) = line.split_once(':') {
            headers.push((name.trim().to_ascii_lowercase(), value.trim().to_string()));
        }
    }
    headers
}

fn header_value<'a>(headers: &'a [(String, String)], name: &str) -> Option<&'a str> {
    headers
        .iter()
        .find(|(key, _)| key == name)
        .map(|(_, value)| value.as_str())
}

/// 重写请求头：清除客户端鉴权与连接头，注入目标引擎密钥，强制 Connection: close 以便 SSE 正常收尾。
fn rewrite_request_head(
    head: &[u8],
    method: &str,
    target_host: &str,
    target_port: u16,
    engine_key: Option<&str>,
    body_len: usize,
    was_chunked: bool,
) -> Vec<u8> {
    let text = String::from_utf8_lossy(head);
    let mut lines = text.split("\r\n");
    let request_line = lines.next().unwrap_or_default();
    let mut out = Vec::with_capacity(head.len() + 128);
    out.extend_from_slice(request_line.as_bytes());
    out.extend_from_slice(b"\r\n");
    for line in lines {
        if line.is_empty() {
            break;
        }
        let Some((name, _)) = line.split_once(':') else { continue };
        let lower = name.trim().to_ascii_lowercase();
        if matches!(
            lower.as_str(),
            "authorization"
                | "x-api-key"
                | "connection"
                | "host"
                | "content-length"
                | "transfer-encoding"
                | "keep-alive"
                | "upgrade"
                | "expect"
        ) {
            continue;
        }
        out.extend_from_slice(line.as_bytes());
        out.extend_from_slice(b"\r\n");
    }
    out.extend_from_slice(format!("Host: {}:{}\r\n", target_host, target_port).as_bytes());
    if was_chunked || body_len > 0 || method.eq_ignore_ascii_case("POST") {
        out.extend_from_slice(format!("Content-Length: {body_len}\r\n").as_bytes());
    }
    out.extend_from_slice(b"Connection: close\r\n");
    if let Some(key) = engine_key.filter(|key| !key.trim().is_empty()) {
        out.extend_from_slice(b"Authorization: Bearer ");
        out.extend_from_slice(key.trim().as_bytes());
        out.extend_from_slice(b"\r\n");
    }
    out.extend_from_slice(b"\r\n");
    out
}

fn error_response(message: &str, error_type: &str) -> serde_json::Value {
    serde_json::json!({
        "error": {
            "message": message,
            "type": error_type,
            "code": error_type
        }
    })
}

fn write_json(client: &mut TcpStream, status: u16, body: &serde_json::Value) -> io::Result<()> {
    write_json_with_header(client, status, body, "")
}

fn write_json_with_header(
    client: &mut TcpStream,
    status: u16,
    body: &serde_json::Value,
    extra_headers: &str,
) -> io::Result<()> {
    let payload = serde_json::to_vec(body).unwrap_or_else(|_| b"{}".to_vec());
    let reason = match status {
        200 => "OK",
        400 => "Bad Request",
        401 => "Unauthorized",
        404 => "Not Found",
        413 => "Payload Too Large",
        500 => "Internal Server Error",
        502 => "Bad Gateway",
        503 => "Service Unavailable",
        _ => "Error",
    };
    let head = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json; charset=utf-8\r\nContent-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n{extra_headers}\r\n",
        payload.len()
    );
    client.write_all(head.as_bytes())?;
    client.write_all(&payload)?;
    client.flush()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Profile;

    fn test_profile() -> Profile {
        serde_json::from_value(serde_json::json!({
            "id": "p1", "name": "均衡", "port": 9931
        }))
        .unwrap()
    }

    fn test_config() -> AppConfig {
        let mut config = AppConfig::default();
        let profile = test_profile();
        config.models.push(crate::config::ModelAsset {
            id: "m1".into(),
            name: "Qwen3-32B-Q4_K_M.gguf".into(),
            display_name: Some("Qwen3-32B".into()),
            path: "D:/models/qwen.gguf".into(),
            size_bytes: 0,
            architecture: String::new(),
            quantization: String::new(),
            parameters: String::new(),
            profiles: vec![profile],
            profile_ids: Vec::new(),
            default_profile_id: Some("p1".into()),
            accent: "#000".into(),
            tags: Vec::new(),
            metadata_source: None,
            ple_path: None,
            split_info: None,
        });
        config
    }

    #[test]
    fn extract_model_reads_json_field() {
        assert_eq!(
            extract_model(br#"{"model":"Qwen3-32B","stream":true}"#).as_deref(),
            Some("Qwen3-32B")
        );
        assert_eq!(extract_model(br#"{"messages":[]}"#), None);
        assert_eq!(extract_model(br#"{"model":"  "}"#), None);
        assert_eq!(extract_model(b"not-json"), None);
    }

    #[test]
    fn build_routes_maps_alias_and_profile_variants() {
        let config = test_config();
        let routes = build_routes(&config);
        assert_eq!(find_route(&routes, "qwen3-32b").map(|r| r.profile_id.as_str()), Some("p1"));
        assert_eq!(find_route(&routes, "Qwen3-32B@均衡").map(|r| r.model_id.as_str()), Some("m1"));
        assert_eq!(find_route(&routes, "Qwen3-32B#p1").map(|r| r.model_id.as_str()), Some("m1"));
        assert!(find_route(&routes, "unknown").is_none());
    }

    #[test]
    fn listed_routes_only_include_alias_and_preset_names() {
        let config = test_config();
        let routes = build_routes(&config);
        let listed: Vec<&str> = routes
            .iter()
            .filter(|route| route.listed)
            .map(|route| route.alias.as_str())
            .collect();
        assert_eq!(listed, vec!["Qwen3-32B", "Qwen3-32B@均衡"]);
        assert!(listed.iter().all(|alias| !alias.contains('#')));
        // 关闭「列表含预设」后只剩默认别名
        let mut config = test_config();
        config.dynamic_load_list_presets = false;
        let routes_off = build_routes(&config);
        let listed_off: Vec<&str> = routes_off
            .iter()
            .filter(|route| listed_in_models(route, config.dynamic_load_list_presets))
            .map(|route| route.alias.as_str())
            .collect();
        assert_eq!(listed_off, vec!["Qwen3-32B"]);
        // #ID 变体仍保留在路由表里用于兼容旧客户端，只是不对外列出
        assert_eq!(
            find_route(&routes, "Qwen3-32B#p1").map(|r| r.alias.as_str()),
            Some("Qwen3-32B#p1")
        );
    }

    #[test]
    fn hint_skips_preset_variant_matching_default_alias() {
        let mut config = test_config();
        let mut alt = test_profile();
        alt.id = "p2".into();
        alt.name = "快速".into();
        config.models[0].profiles.push(alt);
        let routes = build_routes(&config);

        // 模型列表不做去重：默认别名 + 每个预设的 @变体
        let listed: Vec<&str> = routes
            .iter()
            .filter(|route| listed_in_models(route, true))
            .map(|route| route.alias.as_str())
            .collect();
        assert_eq!(listed, vec!["Qwen3-32B", "Qwen3-32B@均衡", "Qwen3-32B@快速"]);

        // 404 提示跳过与默认别名重复的 @默认预设名
        let hint: Vec<&str> = routes
            .iter()
            .filter(|route| listed_in_hint(route, true))
            .map(|route| route.alias.as_str())
            .collect();
        assert_eq!(hint, vec!["Qwen3-32B", "Qwen3-32B@快速"]);

        // 默认预设改为 p2 后，重复项自动变成 @均衡，不会出现两个“快速”
        config.models[0].default_profile_id = Some("p2".into());
        let routes = build_routes(&config);
        let hint: Vec<&str> = routes
            .iter()
            .filter(|route| listed_in_hint(route, true))
            .map(|route| route.alias.as_str())
            .collect();
        assert_eq!(hint, vec!["Qwen3-32B", "Qwen3-32B@均衡"]);

        // 仅默认模式下提示只剩默认名
        let hint_off: Vec<&str> = routes
            .iter()
            .filter(|route| listed_in_hint(route, false))
            .map(|route| route.alias.as_str())
            .collect();
        assert_eq!(hint_off, vec!["Qwen3-32B"]);

        // 被跳过的 @默认预设名 仍可解析命中
        assert_eq!(
            find_route(&routes, "Qwen3-32B@快速").map(|r| r.profile_id.as_str()),
            Some("p2")
        );
    }

    #[test]
    fn find_route_accepts_effort_suffix_but_not_partial_variants() {
        let config = test_config();
        let routes = build_routes(&config);
        // 客户端把思考强度拼在模型名后（例如 "Qwen4 35B A3B NVFP4 Xhigh"）
        assert_eq!(
            find_route(&routes, "Qwen3-32B Xhigh").map(|r| r.profile_id.as_str()),
            Some("p1")
        );
        assert_eq!(
            find_route(&routes, "Qwen3-32B@均衡 Xhigh").map(|r| r.profile_id.as_str()),
            Some("p1")
        );
        // @预设 / #ID 变体不能被默认别名误命中，未知名称也不能被前缀吞掉
        assert!(find_route(&routes, "Qwen3-32B@").is_none());
        assert!(find_route(&routes, "Qwen3-32Bx").is_none());
    }

    fn loopback_pair() -> (TcpStream, TcpStream) {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let addr = listener.local_addr().unwrap();
        let client = TcpStream::connect(addr).unwrap();
        let (server, _) = listener.accept().unwrap();
        (client, server)
    }

    #[test]
    fn read_head_keeps_body_bytes_coalesced_in_same_packet() {
        let (mut client, mut server) = loopback_pair();
        let body = b"{\"model\":1}";
        let head = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:9930\r\nContent-Length: {}\r\n\r\n",
            body.len()
        );
        let mut packet = head.into_bytes();
        packet.extend_from_slice(body);
        client.write_all(&packet).unwrap();

        let shutdown = AtomicBool::new(false);
        let (head_buf, leftover) = read_head(&mut server, &shutdown).unwrap();
        assert_eq!(leftover, body, "粘包里的 body 必须保留给 read_body");
        let headers = parse_headers(&head_buf);
        let got = read_body(&mut server, &headers, false, &shutdown, leftover).unwrap();
        assert_eq!(got, body);
    }

    #[test]
    fn read_body_decodes_chunked_leftover_from_head_packet() {
        let (mut client, mut server) = loopback_pair();
        let head = b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:9930\r\nTransfer-Encoding: chunked\r\n\r\n";
        let chunked = b"5\r\nhello\r\n0\r\n\r\n";
        let mut packet = head.to_vec();
        packet.extend_from_slice(chunked);
        client.write_all(&packet).unwrap();

        let shutdown = AtomicBool::new(false);
        let (head_buf, leftover) = read_head(&mut server, &shutdown).unwrap();
        let headers = parse_headers(&head_buf);
        let got = read_body(&mut server, &headers, true, &shutdown, leftover).unwrap();
        assert_eq!(got, b"hello");
    }

    #[test]
    fn in_flight_request_drains_before_switch_and_times_out_when_stuck() {
        // 模拟一个在途请求：切换应等待其释放
        {
            let mut state = switch_state();
            state.active = 1;
        }
        let active = ActiveRequest;
        let handle = thread::spawn(|| {
            let started = Instant::now();
            let drained = wait_for_drain(Duration::from_secs(3));
            (drained, started.elapsed())
        });
        thread::sleep(Duration::from_millis(150));
        // 超时很短时应返回 false 且不破坏状态
        assert!(!wait_for_drain(Duration::from_millis(50)));
        drop(active);
        let (drained, elapsed) = handle.join().unwrap();
        assert!(drained, "after in-flight request drops, drain must succeed");
        assert!(elapsed >= Duration::from_millis(140), "switch must wait for in-flight request, waited {elapsed:?}");
        assert_eq!(switch_state().active, 0);
    }

    #[test]
    fn validate_router_rejects_profile_port_conflict() {
        let mut config = test_config();
        config.dynamic_load_port = 9931;
        assert!(validate_router_config(&config).is_err());
        config.dynamic_load_port = 9930;
        assert!(validate_router_config(&config).is_ok());
        config.dynamic_load_port = 9932; // 9931 + 1 为内置 WebUI 代理端口
        assert!(validate_router_config(&config).is_err());
    }

    #[test]
    fn rewrite_head_replaces_auth_and_forces_close() {
        let head = b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:9930\r\nAuthorization: Bearer router-key\r\nContent-Type: application/json\r\nContent-Length: 2\r\n\r\n";
        let out = rewrite_request_head(head, "POST", "127.0.0.1", 9931, Some("engine-key"), 2, false);
        let text = String::from_utf8(out).unwrap();
        assert!(text.contains("Authorization: Bearer engine-key\r\n"));
        assert!(!text.contains("router-key"));
        assert!(text.contains("Host: 127.0.0.1:9931\r\n"));
        assert!(text.contains("Connection: close\r\n"));
    }
}
