use serde::{Deserialize, Serialize};
use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::{
        atomic::{AtomicBool, Ordering},
        Mutex, OnceLock,
    },
};

use tauri::AppHandle;

use crate::config::{read_config, NetworkConfig};
use crate::now_ms;

/// GPU 实时指标（nvidia-smi）：显存 MiB / 核心负载 % / 功耗 W / 温度 °C / 功耗上限 W；驱动不支持的字段为 None。
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct GpuStats {
    memory_used_mb: Option<f64>,
    memory_total_mb: Option<f64>,
    util_percent: Option<f64>,
    power_watts: Option<f64>,
    temperature_c: Option<f64>,
    power_limit_watts: Option<f64>,
}

/// 性能监测快照：按设置只采集启用的指标，未启用的项保持 None（前端不渲染对应磁贴）。
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct PerformanceStats {
    gpu: Option<GpuStats>,
    cpu_percent: Option<f64>,
    memory_used_mb: Option<f64>,
    memory_total_mb: Option<f64>,
}

/// nvidia-smi 路径缓存（OnceLock 缓存查找结果，包括「未找到」情形，避免无 N 卡机器重复拉起 cmd 搜索 PATH）。
static SMI_PATH_CACHE: OnceLock<Option<PathBuf>> = OnceLock::new();
/// 防止 GPU 查询堆积：上一轮还没返回时直接跳过本轮。
static GPU_QUERY_BUSY: AtomicBool = AtomicBool::new(false);

/// Windows 下动态加载驱动自带的 nvml.dll 直采 GPU 指标（微秒级、零子进程，无需额外依赖）。
/// 加载或初始化失败时静默返回 None，上层自动回退到 nvidia-smi.exe。
#[cfg(windows)]
mod nvml {
    use super::GpuStats;
    use std::ffi::{c_char, c_void, CStr, OsStr};
    use std::os::windows::ffi::OsStrExt;
    use std::path::PathBuf;
    use std::sync::OnceLock;
    use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};

    const NVML_SUCCESS: i32 = 0;
    const NVML_TEMPERATURE_GPU: u32 = 0;

    #[repr(C)]
    struct NvmlMemory {
        total: u64,
        free: u64,
        used: u64,
    }

    #[repr(C)]
    struct NvmlUtilization {
        gpu: u32,
        memory: u32,
    }

    type FnInit = unsafe extern "C" fn() -> i32;
    type FnGetHandle = unsafe extern "C" fn(u32, *mut *mut c_void) -> i32;
    type FnGetMemory = unsafe extern "C" fn(*mut c_void, *mut NvmlMemory) -> i32;
    type FnGetUtil = unsafe extern "C" fn(*mut c_void, *mut NvmlUtilization) -> i32;
    type FnGetPower = unsafe extern "C" fn(*mut c_void, *mut u32) -> i32;
    type FnGetTemp = unsafe extern "C" fn(*mut c_void, u32, *mut u32) -> i32;
    type FnGetStr = unsafe extern "C" fn(*mut c_void, *mut c_char, u32) -> i32;
    type FnGetComputeCap = unsafe extern "C" fn(*mut c_void, *mut i32, *mut i32) -> i32;

    pub(super) struct NvmlApi {
        device0: *mut c_void,
        get_handle: FnGetHandle,
        get_memory: FnGetMemory,
        get_util: Option<FnGetUtil>,
        get_power: Option<FnGetPower>,
        get_power_limit: Option<FnGetPower>,
        get_temp: Option<FnGetTemp>,
        get_name: Option<FnGetStr>,
        get_uuid: Option<FnGetStr>,
        get_compute_cap: Option<FnGetComputeCap>,
    }

    // NVML API 官方文档保证句柄与查询调用线程安全；DLL 句柄在进程生命周期内常驻不卸载。
    unsafe impl Send for NvmlApi {}
    unsafe impl Sync for NvmlApi {}

    unsafe fn load_sym<T>(module: *mut c_void, names: &[&[u8]]) -> Option<T> {
        for name in names {
            let ptr = GetProcAddress(module, name.as_ptr());
            if let Some(func) = ptr {
                return Some(std::mem::transmute_copy(&func));
            }
        }
        None
    }

    fn load_nvml_dll() -> *mut c_void {
        let mut candidates: Vec<PathBuf> = Vec::with_capacity(3);
        if let Ok(root) = std::env::var("SystemRoot") {
            candidates.push(PathBuf::from(root).join(r"System32\nvml.dll"));
        }
        if let Ok(pf) = std::env::var("ProgramFiles") {
            candidates.push(PathBuf::from(pf).join(r"NVIDIA Corporation\NVSMI\nvml.dll"));
        }
        candidates.push(PathBuf::from("nvml.dll"));

        for path in candidates {
            let wide: Vec<u16> = OsStr::new(&path)
                .encode_wide()
                .chain(std::iter::once(0))
                .collect();
            let handle = unsafe { LoadLibraryW(wide.as_ptr()) };
            if !handle.is_null() {
                return handle;
            }
        }
        std::ptr::null_mut()
    }

    pub(super) fn get() -> Option<&'static NvmlApi> {
        static INSTANCE: OnceLock<Option<NvmlApi>> = OnceLock::new();
        INSTANCE
            .get_or_init(|| unsafe {
                let module = load_nvml_dll();
                if module.is_null() {
                    return None;
                }
                let init: FnInit = load_sym(module, &[b"nvmlInit_v2\0", b"nvmlInit\0"])?;
                if init() != NVML_SUCCESS {
                    return None;
                }
                let get_handle: FnGetHandle = load_sym(
                    module,
                    &[b"nvmlDeviceGetHandleByIndex_v2\0", b"nvmlDeviceGetHandleByIndex\0"],
                )?;
                let get_memory: FnGetMemory = load_sym(module, &[b"nvmlDeviceGetMemoryInfo\0"])?;
                let mut device0: *mut c_void = std::ptr::null_mut();
                if get_handle(0, &mut device0) != NVML_SUCCESS || device0.is_null() {
                    return None;
                }
                Some(NvmlApi {
                    device0,
                    get_handle,
                    get_memory,
                    get_util: load_sym(module, &[b"nvmlDeviceGetUtilizationRates\0"]),
                    get_power: load_sym(module, &[b"nvmlDeviceGetPowerUsage\0"]),
                    get_power_limit: load_sym(
                        module,
                        &[
                            b"nvmlDeviceGetEnforcedPowerLimit\0",
                            b"nvmlDeviceGetPowerManagementLimit\0",
                        ],
                    ),
                    get_temp: load_sym(module, &[b"nvmlDeviceGetTemperature\0"]),
                    get_name: load_sym(module, &[b"nvmlDeviceGetName\0"]),
                    get_uuid: load_sym(module, &[b"nvmlDeviceGetUUID\0"]),
                    get_compute_cap: load_sym(module, &[b"nvmlDeviceGetCudaComputeCapability\0"]),
                })
            })
            .as_ref()
    }

    pub(super) fn query_stats() -> Option<GpuStats> {
        let api = get()?;
        let (memory_total_mb, memory_used_mb) = query_vram_mb_inner(api)
            .map(|(total, used, _)| (Some(total), Some(used)))
            .unwrap_or((None, None));
        let util_percent = api.get_util.and_then(|f| {
            let mut u = NvmlUtilization { gpu: 0, memory: 0 };
            (unsafe { f(api.device0, &mut u) } == NVML_SUCCESS).then_some(u.gpu as f64)
        });
        // 功耗保留 1 位小数（与 nvidia-smi 读数粒度一致，减少无意义浮点微抖动）
        let power_watts = api.get_power.and_then(|f| {
            let mut mw: u32 = 0;
            (unsafe { f(api.device0, &mut mw) } == NVML_SUCCESS)
                .then_some(((mw as f64 / 100.0).round()) / 10.0)
        });
        let power_limit_watts = api.get_power_limit.and_then(|f| {
            let mut mw: u32 = 0;
            (unsafe { f(api.device0, &mut mw) } == NVML_SUCCESS)
                .then_some(((mw as f64 / 100.0).round()) / 10.0)
        });
        let temperature_c = api.get_temp.and_then(|f| {
            let mut temp: u32 = 0;
            (unsafe { f(api.device0, NVML_TEMPERATURE_GPU, &mut temp) } == NVML_SUCCESS)
                .then_some(temp as f64)
        });
        if memory_total_mb.is_none()
            && memory_used_mb.is_none()
            && util_percent.is_none()
            && power_watts.is_none()
            && temperature_c.is_none()
        {
            return None;
        }
        Some(GpuStats {
            memory_used_mb,
            memory_total_mb,
            util_percent,
            power_watts,
            temperature_c,
            power_limit_watts,
        })
    }

    fn query_vram_mb_inner(api: &NvmlApi) -> Option<(f64, f64, f64)> {
        let mut mem = NvmlMemory { total: 0, free: 0, used: 0 };
        if unsafe { (api.get_memory)(api.device0, &mut mem) } != NVML_SUCCESS || mem.total == 0 {
            return None;
        }
        const MIB: f64 = 1024.0 * 1024.0;
        let total = (mem.total as f64 / MIB).round();
        let used = (mem.used as f64 / MIB).round();
        let free = (mem.free as f64 / MIB).round();
        Some((total, used, free))
    }

    pub(super) fn query_vram_mb() -> Option<(f64, f64, f64)> {
        query_vram_mb_inner(get()?)
    }

    pub(super) fn query_name() -> Option<String> {
        let api = get()?;
        let f = api.get_name?;
        let mut buf = [0u8; 128];
        if unsafe { f(api.device0, buf.as_mut_ptr() as *mut c_char, buf.len() as u32) } != NVML_SUCCESS {
            return None;
        }
        let s = unsafe { CStr::from_ptr(buf.as_ptr() as *const c_char) }
            .to_string_lossy()
            .trim()
            .to_string();
        (!s.is_empty()).then_some(s)
    }

    pub(super) fn query_compute_cap_major() -> Option<u32> {
        let api = get()?;
        let f = api.get_compute_cap?;
        let mut major: i32 = 0;
        let mut minor: i32 = 0;
        if unsafe { f(api.device0, &mut major, &mut minor) } != NVML_SUCCESS || major <= 0 {
            return None;
        }
        Some(major as u32)
    }

    pub(super) fn query_uuid(device_index: usize) -> Option<String> {
        let api = get()?;
        let f = api.get_uuid?;
        let device = if device_index == 0 {
            api.device0
        } else {
            let mut dev: *mut c_void = std::ptr::null_mut();
            if unsafe { (api.get_handle)(device_index as u32, &mut dev) } != NVML_SUCCESS || dev.is_null() {
                return None;
            }
            dev
        };
        let mut buf = [0u8; 128];
        if unsafe { f(device, buf.as_mut_ptr() as *mut c_char, buf.len() as u32) } != NVML_SUCCESS {
            return None;
        }
        let s = unsafe { CStr::from_ptr(buf.as_ptr() as *const c_char) }
            .to_string_lossy()
            .trim()
            .to_string();
        s.starts_with("GPU-").then_some(s)
    }
}

fn find_nvidia_smi() -> Option<PathBuf> {
    SMI_PATH_CACHE
        .get_or_init(|| {
            // 1) NVIDIA 驱动把 nvidia-smi 随 System32 安装，优先直取（零额外进程）
            std::env::var("SystemRoot")
                .ok()
                .map(|root| PathBuf::from(root).join(r"system32\nvidia-smi.exe"))
                .filter(|path| path.exists())
                // 2) 兜底：PATH 搜索（Windows `where`）
                .or_else(|| {
                    let mut command = std::process::Command::new("cmd");
                    command.args(["/C", "where", "nvidia-smi"]);
                    // CREATE_NO_WINDOW：GUI 进程拉起控制台程序 cmd 会新建一个可见控制台窗口
                    #[cfg(windows)]
                    {
                        use std::os::windows::process::CommandExt;
                        command.creation_flags(0x08000000);
                    }
                    let output = command.output().ok()?;
                    if !output.status.success() {
                        return None;
                    }
                    String::from_utf8(output.stdout)
                        .ok()?
                        .lines()
                        .map(|line| line.trim())
                        .find(|line| !line.is_empty())
                        .map(PathBuf::from)
                })
        })
        .clone()
}

/// 查询指定序号 NVIDIA GPU 的完整 UUID（格式如 GPU-xxxxxxxx-...），供 PolyStrata CUDA 引擎 --gpu 参数使用。
pub(crate) fn query_nvidia_gpu_uuid(device_index: usize) -> Option<String> {
    #[cfg(windows)]
    if let Some(uuid) = nvml::query_uuid(device_index) {
        return Some(uuid);
    }
    let path = find_nvidia_smi()?;
    let mut command = std::process::Command::new(&path);
    command
        .args(["--query-gpu=uuid", "--format=csv,noheader"])
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x08000000);
    }
    let output = command.output().ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8(output.stdout).ok()?;
    let uuids: Vec<&str> = text
        .lines()
        .map(str::trim)
        .filter(|line| line.starts_with("GPU-"))
        .collect();
    uuids.get(device_index).map(|u| (*u).to_string())
}

/// 查询一次 GPU 指标（单位 MiB / % / W）；多卡取第一行即 GPU0。优先走 NVML 直采，无 NVML 时回退 nvidia-smi。
fn query_gpu_stats() -> Option<GpuStats> {
    #[cfg(windows)]
    if let Some(stats) = nvml::query_stats() {
        return Some(stats);
    }
    let path = find_nvidia_smi()?;
    let mut command = std::process::Command::new(&path);
    command
        .args([
            "--query-gpu=memory.total,memory.used,utilization.gpu,power.draw,temperature.gpu,power.limit",
            "--format=csv,noheader,nounits",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    // CREATE_NO_WINDOW：nvidia-smi 是控制台程序，GUI 进程拉起时会闪出控制台窗口（每 2s 轮询一次）
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x08000000);
    }
    let output = command.output().ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8(output.stdout).ok()?;
    let line = text.lines().find(|line| !line.trim().is_empty())?;
    let fields: Vec<&str> = line.split(',').map(|field| field.trim()).collect();
    Some(GpuStats {
        memory_total_mb: fields.first().and_then(|value| value.parse::<f64>().ok()),
        memory_used_mb: fields.get(1).and_then(|value| value.parse::<f64>().ok()),
        util_percent: fields.get(2).and_then(|value| value.parse::<f64>().ok()),
        // 个别卡型不支持功耗 / 温度 / 功耗上限读数（输出 "N/A"）→ None，前端隐藏对应片段
        power_watts: fields.get(3).and_then(|value| value.parse::<f64>().ok()),
        temperature_c: fields.get(4).and_then(|value| value.parse::<f64>().ok()),
        power_limit_watts: fields.get(5).and_then(|value| value.parse::<f64>().ok()),
    })
}

/// 本机 NVIDIA 显卡静态属性缓存（型号 / 总显存 / CUDA 计算能力主版本），会话内只查一次。
#[derive(Debug, Clone)]
struct NvidiaStaticInfo {
    name: Option<String>,
    vram_total_mb: Option<f64>,
    compute_cap_major: Option<u32>,
}

fn query_nvidia_static_info() -> Option<&'static NvidiaStaticInfo> {
    static STATIC_INFO: OnceLock<Option<NvidiaStaticInfo>> = OnceLock::new();
    STATIC_INFO
        .get_or_init(|| {
            #[cfg(windows)]
            if nvml::get().is_some() {
                let name = nvml::query_name();
                let vram_total_mb = nvml::query_vram_mb().map(|(total, _, _)| total);
                let compute_cap_major = nvml::query_compute_cap_major();
                return Some(NvidiaStaticInfo {
                    name,
                    vram_total_mb,
                    compute_cap_major,
                });
            }
            let path = find_nvidia_smi()?;
            let mut command = Command::new(&path);
            command
                .args([
                    "--query-gpu=name,memory.total,compute_cap",
                    "--format=csv,noheader,nounits",
                ])
                .stdout(Stdio::piped())
                .stderr(Stdio::null());
            #[cfg(windows)]
            {
                use std::os::windows::process::CommandExt;
                command.creation_flags(0x08000000);
            }
            let output = command.output().ok()?;
            if !output.status.success() {
                return None;
            }
            let text = String::from_utf8(output.stdout).ok()?;
            let line = text.lines().find(|line| !line.trim().is_empty())?;
            let fields: Vec<&str> = line.split(',').map(str::trim).collect();
            let name = fields
                .first()
                .filter(|s| !s.is_empty())
                .map(|s| (*s).to_string());
            let vram_total_mb = fields.get(1).and_then(|v| v.parse::<f64>().ok());
            let compute_cap_major = fields
                .get(2)
                .and_then(|v| v.split('.').next())
                .and_then(|v| v.trim().parse::<u32>().ok());
            Some(NvidiaStaticInfo {
                name,
                vram_total_mb,
                compute_cap_major,
            })
        })
        .as_ref()
}

/// 系统级硬件概览：显卡厂商 / 显存 / 总物理内存，供「适配本机」一键边界计算使用。
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct HardwareInfo {
    vendor: String,
    supported: bool,
    /// GPU 总显存（MiB；无独显或非 NVIDIA 驱动时为空）
    vram_total_mb: Option<f64>,
    /// Windows 可见总物理内存（MiB）；非 Windows 平台为空
    system_ram_mb: Option<f64>,
    /// 显卡名称（当前仅 NVIDIA 可读，其余为空）
    gpu_name: Option<String>,
    /// CUDA 计算能力主版本（Blackwell 为 12；供前端判断 nvfp4 等 Blackwell 专属 KV 精度，非 NVIDIA 为空）
    compute_cap_major: Option<u32>,
    /// 逻辑 CPU 线程数，供预设生成估算线程参数
    cpu_threads: Option<u32>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct GpuInfo {
    pub(crate) vendor: String,
    supported: bool,
    /// GPU 总显存（MiB；无独显 / 非 NVIDIA 驱动时为空）
    vram_total_mb: Option<f64>,
}

/// GPU 实时显存占用与剩余快照（MiB），供社区探索页实时可跑性标注使用。
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct GpuVramStatus {
    vendor: String,
    supported: bool,
    total_mb: Option<f64>,
    used_mb: Option<f64>,
    free_mb: Option<f64>,
}

fn parse_nvidia_smi_vram_csv(line: &str) -> Option<(f64, f64, f64)> {
    let fields: Vec<&str> = line.split(',').map(|field| field.trim()).collect();
    let total_mb = fields.first()?.parse::<f64>().ok()?;
    let used_mb = fields.get(1)?.parse::<f64>().ok()?;
    let free_mb = fields
        .get(2)
        .and_then(|value| value.parse::<f64>().ok())
        .unwrap_or_else(|| (total_mb - used_mb).max(0.0));
    Some((total_mb, used_mb, free_mb))
}

fn query_gpu_vram_status() -> GpuVramStatus {
    #[cfg(windows)]
    if let Some((total_mb, used_mb, free_mb)) = nvml::query_vram_mb() {
        return GpuVramStatus {
            vendor: "nvidia".into(),
            supported: true,
            total_mb: Some(total_mb),
            used_mb: Some(used_mb),
            free_mb: Some(free_mb),
        };
    }
    let Some(path) = find_nvidia_smi() else {
        return GpuVramStatus {
            vendor: "unknown".into(),
            supported: false,
            total_mb: None,
            used_mb: None,
            free_mb: None,
        };
    };
    let mut command = std::process::Command::new(&path);
    command
        .args([
            "--query-gpu=memory.total,memory.used,memory.free",
            "--format=csv,noheader,nounits",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x08000000);
    }
    let parsed = command.output().ok().and_then(|output| {
        if !output.status.success() {
            return None;
        }
        let text = String::from_utf8(output.stdout).ok()?;
        let line = text.lines().find(|line| !line.trim().is_empty())?;
        parse_nvidia_smi_vram_csv(line)
    });
    match parsed {
        Some((total_mb, used_mb, free_mb)) => GpuVramStatus {
            vendor: "nvidia".into(),
            supported: true,
            total_mb: Some(total_mb),
            used_mb: Some(used_mb),
            free_mb: Some(free_mb),
        },
        None => GpuVramStatus {
            vendor: "nvidia".into(),
            supported: false,
            total_mb: None,
            used_mb: None,
            free_mb: None,
        },
    }
}

/// 实时读取显卡总显存、已用显存与真实空闲显存（MiB；异步放到阻塞线程池避免卡住 UI）。
#[tauri::command]
pub(crate) async fn get_gpu_vram_status() -> Result<GpuVramStatus, String> {
    tauri::async_runtime::spawn_blocking(query_gpu_vram_status)
        .await
        .map_err(|_| "显存查询任务已中断".into())
}

/// 探测显卡厂商 / 显存：优先走 NVML / 静态缓存，
/// AMD 通过 atiadlxx.dll（System32）存在性判断，其余视为未知。
pub(crate) fn get_gpu_info_sync() -> GpuInfo {
    static GPU_INFO_CACHE: OnceLock<GpuInfo> = OnceLock::new();
    GPU_INFO_CACHE
        .get_or_init(|| {
            let (vendor, supported, vram_total_mb) = if let Some(static_info) = query_nvidia_static_info() {
                ("nvidia".to_string(), true, static_info.vram_total_mb)
            } else if find_nvidia_smi().is_some() {
                ("nvidia".to_string(), true, None)
            } else if std::env::var("SystemRoot")
                .ok()
                .map(|root| PathBuf::from(root).join(r"system32\atiadlxx.dll"))
                .filter(|p| p.exists())
                .is_some()
            {
                ("amd".to_string(), false, None)
            } else {
                ("unknown".to_string(), false, None)
            };
            GpuInfo {
                vendor,
                supported,
                vram_total_mb,
            }
        })
        .clone()
}

/// 上一轮 GPU 查询仍在运行（驱动卡住）时跳过本轮，避免进程堆积。
fn query_gpu_stats_guarded() -> Option<GpuStats> {
    if GPU_QUERY_BUSY
        .compare_exchange(false, true, Ordering::Relaxed, Ordering::Relaxed)
        .is_err()
    {
        return None;
    }
    let stats = query_gpu_stats();
    GPU_QUERY_BUSY.store(false, Ordering::Relaxed);
    stats
}

/// CPU 采样基线：上一次 GetSystemTimes 的 (idle, total) 累计时长（100ns）。
static CPU_TIMES_CACHE: Mutex<Option<(u64, u64)>> = Mutex::new(None);

#[cfg(windows)]
fn cpu_time_totals() -> Option<(u64, u64)> {
    use windows_sys::Win32::Foundation::FILETIME;
    use windows_sys::Win32::System::Threading::GetSystemTimes;

    let mut idle = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
    let mut kernel = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
    let mut user = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
    if unsafe { GetSystemTimes(&mut idle, &mut kernel, &mut user) } == 0 {
        return None;
    }
    let ticks = |time: FILETIME| ((time.dwHighDateTime as u64) << 32) | time.dwLowDateTime as u64;
    // kernel 时间已包含 idle，总时长直接取 kernel + user
    Some((ticks(idle), ticks(kernel) + ticks(user)))
}

#[cfg(not(windows))]
fn cpu_time_totals() -> Option<(u64, u64)> {
    None
}

fn cpu_percent_delta(previous_idle: u64, previous_total: u64, idle: u64, total: u64) -> Option<f64> {
    let total_delta = total.checked_sub(previous_total)?;
    if total_delta == 0 {
        return None;
    }
    let idle_delta = idle.saturating_sub(previous_idle);
    let busy_delta = total_delta.saturating_sub(idle_delta);
    Some((busy_delta as f64 / total_delta as f64 * 100.0).clamp(0.0, 100.0))
}

/// 两次轮询之间的 CPU 忙碌占比；进程启动后的首次采样短暂等一个基线间隔，避免首帧只能显示 "--"。
fn sample_cpu_percent() -> Option<f64> {
    let (mut idle, mut total) = cpu_time_totals()?;
    let previous = {
        let mut cache = CPU_TIMES_CACHE.lock().ok()?;
        cache.replace((idle, total))
    };
    if previous.is_none() {
        std::thread::sleep(std::time::Duration::from_millis(120));
        (idle, total) = cpu_time_totals()?;
        let baseline = {
            let mut cache = CPU_TIMES_CACHE.lock().ok()?;
            cache.replace((idle, total))
        }?;
        return cpu_percent_delta(baseline.0, baseline.1, idle, total);
    }
    let (previous_idle, previous_total) = previous?;
    cpu_percent_delta(previous_idle, previous_total, idle, total)
}

#[cfg(windows)]
fn system_memory_usage_mb() -> Option<(f64, f64)> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};

    let mut status: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    status.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    if unsafe { GlobalMemoryStatusEx(&mut status) } == 0 {
        return None;
    }
    let total_mb = status.ullTotalPhys as f64 / (1024.0 * 1024.0);
    let available_mb = status.ullAvailPhys as f64 / (1024.0 * 1024.0);
    Some(((total_mb - available_mb).max(0.0), total_mb))
}

#[cfg(not(windows))]
fn system_memory_usage_mb() -> Option<(f64, f64)> {
    None
}

fn total_system_memory_mb() -> Option<f64> {
    system_memory_usage_mb().map(|(_, total_mb)| total_mb)
}

/// 性能监测快照：按设置只采集启用的指标，关闭项不再拉起 nvidia-smi。
#[tauri::command]
pub(crate) async fn get_performance_stats(
    include_gpu: bool,
    include_cpu: bool,
    include_memory: bool,
) -> Result<PerformanceStats, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let gpu = if include_gpu { query_gpu_stats_guarded() } else { None };
        let cpu_percent = if include_cpu { sample_cpu_percent() } else { None };
        let (memory_used_mb, memory_total_mb) = if include_memory {
            system_memory_usage_mb().map_or((None, None), |(used, total)| (Some(used), Some(total)))
        } else {
            (None, None)
        };
        PerformanceStats {
            gpu,
            cpu_percent,
            memory_used_mb,
            memory_total_mb,
        }
    })
    .await
    .map_err(|_| "性能查询任务已中断".into())
}

/// 汇总本机硬件能力：显卡 / 显存 + 总物理内存（供「适配本机」一键边界计算；异步执行避免阻塞 UI）。
#[tauri::command]
pub(crate) async fn get_gpu_info() -> GpuInfo {
    tauri::async_runtime::spawn_blocking(get_gpu_info_sync)
        .await
        .unwrap_or(GpuInfo {
            vendor: "unknown".into(),
            supported: false,
            vram_total_mb: None,
        })
}

#[tauri::command]
pub(crate) async fn hardware_info() -> HardwareInfo {
    tauri::async_runtime::spawn_blocking(hardware_info_sync)
        .await
        .unwrap_or(HardwareInfo {
            vendor: "unknown".into(),
            supported: false,
            gpu_name: None,
            vram_total_mb: None,
            system_ram_mb: None,
            cpu_threads: None,
            compute_cap_major: None,
        })
}

fn hardware_info_sync() -> HardwareInfo {
    static HARDWARE_CACHE: OnceLock<HardwareInfo> = OnceLock::new();
    HARDWARE_CACHE
        .get_or_init(|| {
            #[cfg(windows)]
            let system_ram_mb = total_system_memory_mb();
            #[cfg(not(windows))]
            let system_ram_mb = None;

            let info = get_gpu_info_sync();
            #[cfg(windows)]
            let vram_total_mb = info.supported.then_some(info.vram_total_mb).flatten();
            #[cfg(not(windows))]
            let vram_total_mb = None;
            let static_nv = if info.supported { query_nvidia_static_info() } else { None };
            let gpu_name = static_nv.and_then(|s| s.name.clone());
            let compute_cap_major = static_nv.and_then(|s| s.compute_cap_major);
            HardwareInfo {
                vendor: info.vendor,
                supported: info.supported,
                vram_total_mb,
                system_ram_mb,
                gpu_name,
                compute_cap_major,
                cpu_threads: std::thread::available_parallelism().ok().map(|count| count.get() as u32),
            }
        })
        .clone()
}

/// 从文件名或路径文本中提取 CUDA 完整版本（如 "12.4"、"13.4"、"11.8"、"13.2.86"）
pub(crate) fn extract_cuda_full_version(lower: &str) -> String {
    // 1. 扫描所有 "cuda" 出现位置（跳过 "cudart" 自身）
    let mut search_from = 0;
    while let Some(pos) = lower[search_from..].find("cuda") {
        let abs_pos = search_from + pos;
        search_from = abs_pos + 4;
        let after = &lower[abs_pos + 4..];
        if after.starts_with("rt") {
            continue;
        }
        let mut rest = after.trim_start_matches(|c| c == '-' || c == '_' || c == ' ');
        if rest.starts_with("cu") {
            rest = rest[2..].trim_start_matches(|c| c == '-' || c == '_');
        }
        if rest.starts_with(|c: char| c.is_ascii_digit()) {
            let mut out = String::new();
            for c in rest.chars() {
                if c.is_ascii_digit() || (c == '.' && !out.is_empty() && !out.ends_with('.')) {
                    out.push(c);
                } else {
                    break;
                }
            }
            while out.ends_with('.') {
                out.pop();
            }
            if !out.is_empty() {
                return out;
            }
        }
    }

    // 2. 扫描所有单独的 "cu" 后面直接跟数字（如 "cu12.4", "cu118", "cu12"）
    let mut search_from = 0;
    while let Some(pos) = lower[search_from..].find("cu") {
        let abs_pos = search_from + pos;
        search_from = abs_pos + 2;
        if lower[abs_pos..].starts_with("cuda") || lower[abs_pos..].starts_with("cudart") {
            continue;
        }
        let rest = lower[abs_pos + 2..].trim_start_matches(|c| c == '-' || c == '_');
        if rest.starts_with(|c: char| c.is_ascii_digit()) {
            let mut out = String::new();
            for c in rest.chars() {
                if c.is_ascii_digit() || (c == '.' && !out.is_empty() && !out.ends_with('.')) {
                    out.push(c);
                } else {
                    break;
                }
            }
            while out.ends_with('.') {
                out.pop();
            }
            if !out.is_empty() {
                return out;
            }
        }
    }

    String::new()
}

/// 提取 CUDA 主版本号（如 "12"、"13"、"11"）
pub(crate) fn extract_cuda_major_version(full_or_text: &str) -> String {
    let trimmed = full_or_text.trim();
    if trimmed.chars().next().map(|c| c.is_ascii_digit()).unwrap_or(false) {
        trimmed.split('.').next().unwrap_or("").to_string()
    } else {
        let full = extract_cuda_full_version(&trimmed.to_lowercase());
        full.split('.').next().unwrap_or("").to_string()
    }
}

/// 判断安装目录是否已包含指定主版本的 CUDA 运行时 dll（如 cudart64_12.dll / cublas64_12.dll）。
pub(crate) fn has_cuda_runtime_dll(dir: &Path, major: &str) -> bool {
    for name in [format!("cudart64_{}.dll", major), format!("cublas64_{}.dll", major), format!("cublasLt64_{}.dll", major)] {
        if dir.join(&name).is_file() {
            return true;
        }
    }
    if major == "11" && dir.join("cudart64_110.dll").is_file() {
        return true;
    }
    false
}

/// 判断安装目录是否具备指定主版本且完整的 CUDA 运行时（cudart 与 cublas 均就绪且未损坏）
pub(crate) fn is_cuda_runtime_complete(dir: &Path, major: &str) -> bool {
    if major.is_empty() {
        return false;
    }
    let has_cudart = dir.join(format!("cudart64_{}.dll", major)).is_file()
        || (major == "11" && dir.join("cudart64_110.dll").is_file());
    let has_cublas = dir.join(format!("cublas64_{}.dll", major)).is_file()
        || dir.join(format!("cublasLt64_{}.dll", major)).is_file();
    has_cudart && has_cublas
}

/// 获取指定目录下的 CUDA 版本（如 "12.4"、"13.4"、"12"）
pub(crate) fn get_installed_cuda_version(dir: &Path) -> Option<String> {
    if let Ok(text) = fs::read_to_string(dir.join("cuda_version.txt")) {
        let v = text.trim();
        if !v.is_empty() {
            return Some(v.to_string());
        }
    }
    let path_text = dir.to_string_lossy().to_lowercase();
    let from_path = extract_cuda_full_version(&path_text);
    if !from_path.is_empty() {
        return Some(from_path);
    }
    for major in ["13", "12", "11"] {
        if is_cuda_runtime_complete(dir, major) {
            return Some(major.to_string());
        }
    }
    for major in ["13", "12", "11"] {
        if has_cuda_runtime_dll(dir, major) {
            return Some(major.to_string());
        }
    }
    None
}

/// 直连客户端（忽略系统/手动代理）：当代理路径连接失败时降级重试，兼容浏览器侧 TUN/Clash 透明代理。
pub(crate) fn direct_client() -> &'static reqwest::blocking::Client {
    static CLIENT: OnceLock<reqwest::blocking::Client> = OnceLock::new();
    CLIENT.get_or_init(|| {
        reqwest::blocking::Client::builder()
            .user_agent(HF_UA)
            .connect_timeout(std::time::Duration::from_secs(10))
            .no_proxy()
            .build()
            .expect("构建直连网络客户端失败")
    })
}

pub(crate) const HF_UA: &str = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36";

/// 探测本机正在监听的代理端口（Clash 7897 / Clash 7890 / V2rayN 10809 等），返回可用地址。
/// 结果缓存 60 秒：本机代理端口在一次会话内几乎不变，而每次全量探测最坏 8×150ms，
/// 该函数被 fetch/download/avatar 等高频兜底链路反复调用。
pub(crate) fn probe_local_proxy() -> Option<String> {
    use std::net::{SocketAddr, TcpStream};
    use std::sync::atomic::AtomicU64;
    use std::time::Duration;
    const PORTS: &[u16] = &[7897, 7890, 7891, 10809, 10808, 1080, 8888, 2080];
    const PROBE_TIMEOUT_MS: u64 = 150;
    const CACHE_TTL_MS: u64 = 60_000;
    struct ProbeCache {
        at_ms: AtomicU64,
        value: Mutex<Option<Option<String>>>,
    }
    static CACHE: OnceLock<ProbeCache> = OnceLock::new();
    let cache = CACHE.get_or_init(|| ProbeCache { at_ms: AtomicU64::new(0), value: Mutex::new(None) });
    let now = now_ms();
    let cached = cache.value.lock().ok().and_then(|guard| guard.as_ref().cloned()).filter(|_| {
        now.saturating_sub(cache.at_ms.load(Ordering::Relaxed)) < CACHE_TTL_MS
    });
    if let Some(value) = cached {
        return value;
    }
    let fresh = PORTS.iter().find_map(|port| {
        let address = SocketAddr::from(([127, 0, 0, 1], *port));
        TcpStream::connect_timeout(&address, Duration::from_millis(PROBE_TIMEOUT_MS)).is_ok().then(|| format!("http://127.0.0.1:{}", port))
    });
    if let Ok(mut guard) = cache.value.lock() {
        *guard = Some(fresh.clone());
        cache.at_ms.store(now, Ordering::Relaxed);
    }
    fresh
}

/// 带指定代理地址的客户端
pub(crate) fn proxied_client(proxy_url: &str) -> Result<reqwest::blocking::Client, String> {
    let proxy = reqwest::Proxy::all(proxy_url).map_err(|error| format!("代理地址无效：{}", error))?;
    reqwest::blocking::Client::builder()
        .user_agent(HF_UA)
        .connect_timeout(std::time::Duration::from_secs(10))
        .proxy(proxy)
        .build()
        .map_err(|error| format!("初始化代理客户端失败：{}", error))
}

/// 把 huggingface.co 替换为国内镜像 hf-mirror.com
pub(crate) fn hf_mirror_url(url: &str) -> Option<String> {
    if url.contains("huggingface.co") {
        Some(url.replace("huggingface.co", "hf-mirror.com"))
    } else {
        None
    }
}

/// 通用多通道兜底（原四处逐行复制的通道切换逻辑）：配置代理 → 直连 → 本机探测代理端口 →
/// mirror=true 时追加 hf-mirror 镜像通道。`attempt` 为单通道尝试（url 参数已按通道替换为镜像地址）；
/// 返回第一个成功的通道结果，全部失败时返回各通道的错误明细，由调用方拼接最终提示文案。
pub(crate) fn with_net_fallback<T>(
    config_client: &reqwest::blocking::Client,
    url: &str,
    mirror: bool,
    mut attempt: impl FnMut(&reqwest::blocking::Client, &str) -> Result<T, String>,
) -> Result<T, Vec<String>> {
    let mut errors: Vec<String> = Vec::new();
    match attempt(config_client, url) {
        Ok(value) => return Ok(value),
        Err(error) => errors.push(format!("配置代理通道：{}", error)),
    }
    match attempt(direct_client(), url) {
        Ok(value) => return Ok(value),
        Err(error) => errors.push(format!("直连：{}", error)),
    }
    if let Some(proxy_url) = probe_local_proxy() {
        match proxied_client(&proxy_url) {
            Ok(proxied) => match attempt(&proxied, url) {
                Ok(value) => return Ok(value),
                Err(error) => errors.push(format!("本地代理 {}：{}", proxy_url, error)),
            },
            Err(error) => errors.push(format!("初始化本地代理 {} 失败：{}", proxy_url, error)),
        }
    } else {
        errors.push("未探测到本机代理端口".into());
    }
    if mirror {
        if let Some(mirror_url) = hf_mirror_url(url) {
            match attempt(direct_client(), &mirror_url) {
                Ok(value) => return Ok(value),
                Err(error) => errors.push(format!("镜像 hf-mirror.com：{}", error)),
            }
        }
    }
    Err(errors)
}

/// 魔塔社区多通道兜底：直连（国内最快） → 配置网络 → 本机探测代理端口
pub(crate) fn with_ms_net_fallback<T>(
    config_client: &reqwest::blocking::Client,
    url: &str,
    mut attempt: impl FnMut(&reqwest::blocking::Client, &str) -> Result<T, String>,
) -> Result<T, Vec<String>> {
    let mut errors: Vec<String> = Vec::new();
    match attempt(direct_client(), url) {
        Ok(value) => return Ok(value),
        Err(error) => errors.push(format!("直连：{}", error)),
    }
    match attempt(config_client, url) {
        Ok(value) => return Ok(value),
        Err(error) => errors.push(format!("配置网络通道：{}", error)),
    }
    if let Some(proxy_url) = probe_local_proxy() {
        match proxied_client(&proxy_url) {
            Ok(proxied) => match attempt(&proxied, url) {
                Ok(value) => return Ok(value),
                Err(error) => errors.push(format!("本地代理 {}：{}", proxy_url, error)),
            },
            Err(error) => errors.push(format!("初始化本地代理 {} 失败：{}", proxy_url, error)),
        }
    }
    Err(errors)
}

/* ==================== 阶段一：硬件探测（CUDA / Vulkan / CPU 推荐） ==================== */

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct HardwareSuggestion {
    pub(crate) recommended_backend: String,
    gpu_name: Option<String>,
    cuda_supported: bool,
    vulkan_supported: bool,
}

#[cfg(target_os = "windows")]
fn load_library_exists(dll_name: &str) -> bool {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleW, LoadLibraryW};
    let wide: Vec<u16> = std::ffi::OsStr::new(dll_name).encode_wide().chain(std::iter::once(0)).collect();
    unsafe {
        // 已加载则直接命中；否则尝试加载（FreeLibrary 不在 windows-sys 0.59 可用 API 中）
        !GetModuleHandleW(wide.as_ptr()).is_null() || !LoadLibraryW(wide.as_ptr()).is_null()
    }
}

#[cfg(not(target_os = "windows"))]
fn load_library_exists(_dll_name: &str) -> bool {
    false
}

fn system32_dll_present(name: &str) -> bool {
    let root = std::env::var("SystemRoot").unwrap_or_else(|_| "C:\\Windows".into());
    PathBuf::from(root).join("System32").join(name).exists()
}

/// 探测运行环境并推荐最合适的 llama.cpp 构建后端：cuda > vulkan > cpu（结果会话内缓存）。
pub(crate) fn detect_hardware_sync() -> HardwareSuggestion {
    static DETECT_CACHE: OnceLock<HardwareSuggestion> = OnceLock::new();
    DETECT_CACHE
        .get_or_init(|| {
            let static_nv = query_nvidia_static_info();
            let nvidia_present = static_nv.is_some()
                || find_nvidia_smi().is_some()
                || system32_dll_present("nvcuda.dll");
            let vulkan_present = load_library_exists("vulkan-1.dll") || system32_dll_present("vulkan-1.dll");
            let gpu_name = static_nv.and_then(|s| s.name.clone());
            let recommended_backend = if nvidia_present { "cuda" } else if vulkan_present { "vulkan" } else { "cpu" };
            HardwareSuggestion {
                recommended_backend: recommended_backend.into(),
                gpu_name,
                cuda_supported: nvidia_present,
                vulkan_supported: vulkan_present,
            }
        })
        .clone()
}

#[tauri::command]
pub(crate) async fn detect_hardware() -> HardwareSuggestion {
    tauri::async_runtime::spawn_blocking(detect_hardware_sync)
        .await
        .unwrap_or(HardwareSuggestion {
            recommended_backend: "cpu".into(),
            gpu_name: None,
            cuda_supported: false,
            vulkan_supported: false,
        })
}

/* ==================== 阶段二：代理与网络请求配置 ==================== */

/// 按配置构建 reqwest 客户端（带缓存）：网络配置不变时复用同一 Client，
/// 避免每个命令重建连接池 + TLS 会话（hf_avatar 每个作者调用一次，开销成倍放大）。
/// 配置变更（key 不匹配）时自动重建，无需手动失效。
pub(crate) fn build_net_client(network: &NetworkConfig) -> Result<reqwest::blocking::Client, String> {
    static CLIENT_CACHE: OnceLock<Mutex<Option<(String, reqwest::blocking::Client)>>> = OnceLock::new();
    let key = format!("{}|{}", network.proxy_mode, network.proxy_url.trim());
    if let Some(client) = CLIENT_CACHE.get_or_init(|| Mutex::new(None)).lock().ok().and_then(|guard| guard.as_ref().filter(|(cached_key, _)| cached_key == &key).map(|(_, client)| client.clone())) {
        return Ok(client);
    }
    let client = build_net_client_fresh(network)?;
    if let Ok(mut guard) = CLIENT_CACHE.get_or_init(|| Mutex::new(None)).lock() {
        *guard = Some((key, client.clone()));
    }
    Ok(client)
}

/// 实际构建逻辑（无缓存）：manual 注入 Proxy::all，system 走系统代理（默认行为），direct 直连并忽略代理。
fn build_net_client_fresh(network: &NetworkConfig) -> Result<reqwest::blocking::Client, String> {
    let mut builder = reqwest::blocking::Client::builder()
        .user_agent(HF_UA)
        .connect_timeout(std::time::Duration::from_secs(10));
    if network.proxy_mode == "manual" {
        let url = network.proxy_url.trim();
        if url.is_empty() {
            return Err("手动代理地址为空，请填写 http://127.0.0.1:7890 或 socks5://...".into());
        }
        let proxy = reqwest::Proxy::all(url).map_err(|error| format!("代理地址无效：{}", error))?;
        builder = builder.proxy(proxy);
    } else if network.proxy_mode == "direct" {
        // 直连：显式忽略系统代理 / 手动代理
        builder = builder.no_proxy();
    }
    builder.build().map_err(|error| format!("初始化网络客户端失败：{}", error))
}

/// 读取系统代理地址（仅 Windows）：读 HKCU 代理设置，ProxyEnable=1 时返回代理地址，否则返回 None。
#[cfg(windows)]
fn read_system_proxy_windows() -> Option<String> {
    use windows_sys::Win32::System::Registry::{HKEY, HKEY_CURRENT_USER, KEY_READ, RegCloseKey, RegOpenKeyExW, RegQueryValueExW};

    const SETTINGS_PATH: &str = "Software\\Microsoft\\Windows\\CurrentVersion\\Internet Settings";
    unsafe {
        let mut key: HKEY = std::ptr::null_mut();
        let path: Vec<u16> = SETTINGS_PATH.encode_utf16().chain(std::iter::once(0)).collect();
        if RegOpenKeyExW(HKEY_CURRENT_USER, path.as_ptr(), 0, KEY_READ, &mut key) != 0 || key.is_null() {
            return None;
        }
        let cleanup = || RegCloseKey(key);
        // ProxyEnable = 1 才启用代理
        let mut enabled: u32 = 0;
        let mut size = std::mem::size_of::<u32>() as u32;
        let name: Vec<u16> = "ProxyEnable".encode_utf16().chain(std::iter::once(0)).collect();
        let rc = RegQueryValueExW(key, name.as_ptr(), std::ptr::null(), std::ptr::null_mut(), &mut enabled as *mut u32 as *mut u8, &mut size);
        if rc != 0 || enabled == 0 {
            cleanup();
            return None;
        }
        // ProxyServer（可能形如 127.0.0.1:7890 或 http=...;https=...）
        let name2: Vec<u16> = "ProxyServer".encode_utf16().chain(std::iter::once(0)).collect();
        let mut buf = [0u16; 512];
        let mut buf_size = (buf.len() * std::mem::size_of::<u16>()) as u32;
        let rc = RegQueryValueExW(key, name2.as_ptr(), std::ptr::null(), std::ptr::null_mut(), buf.as_mut_ptr() as *mut u8, &mut buf_size);
        cleanup();
        if rc != 0 {
            return None;
        }
        let wide_end = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
        let raw = String::from_utf16_lossy(&buf[..wide_end]);
        // 取第一段并去掉 http=/https= 前缀
        let segment = raw.split(';').next().unwrap_or("").trim().trim_end_matches('/');
        let host = segment.rsplit('=').next().unwrap_or(segment).trim();
        if host.is_empty() { None } else { Some(host.to_string()) }
    }
}

#[tauri::command]
pub(crate) fn get_system_proxy() -> Option<String> {
    #[cfg(windows)]
    {
        read_system_proxy_windows()
    }
    #[cfg(not(windows))]
    {
        None
    }
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct ProxyTestResult {
    ok: bool,
    status: String,
    detail: String,
    latency_ms: u64,
}

/// 测试与 GitHub 的连通性：manual 走自定义代理，system 走系统代理（后台线程执行，避免阻塞 UI）。
fn test_proxy_connection_impl(network: NetworkConfig) -> Result<ProxyTestResult, String> {
    let client = build_net_client(&network)?;
    let target = "https://api.github.com/repos/ggml-org/llama.cpp/releases/latest".to_string();
    let start = now_ms();
    match client.get(&target).header("accept", "application/vnd.github+json").timeout(std::time::Duration::from_secs(25)).send() {
        Ok(response) => {
            let code = response.status().as_u16();
            let ok = (200..400).contains(&code);
            Ok(ProxyTestResult {
                ok,
                status: code.to_string(),
                detail: if ok { "连接成功，网络可用".into() } else { format!("服务返回 HTTP {}", code) },
                latency_ms: now_ms().saturating_sub(start),
            })
        }
        Err(error) => Ok(ProxyTestResult { ok: false, status: "ERR".into(), detail: format!("连接失败：{}", error), latency_ms: now_ms().saturating_sub(start) }),
    }
}

#[tauri::command]
pub(crate) async fn test_proxy_connection(
    app: AppHandle,
    proxy_mode: Option<String>,
    proxy_url: Option<String>,
) -> Result<ProxyTestResult, String> {
    let mut network = read_config(&app)?.network.unwrap_or_default();
    if let Some(mode) = proxy_mode {
        network.proxy_mode = mode;
    }
    if let Some(url) = proxy_url {
        network.proxy_url = url;
    }
    tauri::async_runtime::spawn_blocking(move || test_proxy_connection_impl(network))
        .await
        .map_err(|error| format!("连接测试任务中断：{}", error))?
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct LocalIpInfo {
    pub(crate) primary_ip: Option<String>,
}

/// 获取本机在局域网中的主力 IPv4 地址，供局域网共享模式展示与快速复制
#[tauri::command]
pub(crate) fn get_local_ip() -> LocalIpInfo {
    use std::net::UdpSocket;

    // 1) 优先通过路由探测主力出口 IP（零流量，向公共 DNS 寻路获取本机网卡 IP）
    let primary_ip = UdpSocket::bind("0.0.0.0:0").ok().and_then(|socket| {
        socket.connect("8.8.8.8:80").ok()?;
        let ip = socket.local_addr().ok()?.ip();
        if ip.is_loopback() {
            None
        } else {
            Some(ip.to_string())
        }
    }).or_else(|| {
        // 2) 离线局域网兜底：尝试解析 Windows ipconfig 命令输出
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            let mut cmd = std::process::Command::new("ipconfig");
            cmd.creation_flags(0x08000000);
            if let Ok(output) = cmd.output() {
                let text = String::from_utf8_lossy(&output.stdout);
                for line in text.lines() {
                    let trimmed = line.trim();
                    if (trimmed.contains("IPv4") || trimmed.contains("IP Address") || trimmed.contains("IP 地址")) && trimmed.contains(':') {
                        if let Some(ip_part) = trimmed.split(':').nth(1) {
                            let ip = ip_part.trim().trim_matches('(').split(')').next().unwrap_or("").trim();
                            if !ip.is_empty() && !ip.starts_with("127.") && !ip.starts_with("169.254.") {
                                return Some(ip.to_string());
                            }
                        }
                    }
                }
            }
        }
        None
    });

    LocalIpInfo { primary_ip }
}

#[cfg(test)]
mod tests {
    use super::parse_nvidia_smi_vram_csv;

    #[test]
    fn parse_nvidia_smi_vram_csv_reads_total_used_free() {
        assert_eq!(
            parse_nvidia_smi_vram_csv("16303, 2239, 13757"),
            Some((16303.0, 2239.0, 13757.0))
        );
        assert_eq!(
            parse_nvidia_smi_vram_csv("8192, 1500, N/A"),
            Some((8192.0, 1500.0, 6692.0))
        );
        assert_eq!(parse_nvidia_smi_vram_csv("N/A, N/A, N/A"), None);
    }
}
