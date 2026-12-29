use serde::{Deserialize, Serialize};
use std::{
    collections::{HashMap, HashSet},
    fs,
    path::{Path, PathBuf},
    sync::{Mutex, OnceLock},
    time::SystemTime,
};
use tauri::{AppHandle, Manager, State};
use tauri_plugin_dialog::DialogExt;

use crate::process::ProcessState;
use crate::system::get_installed_cuda_version;
use crate::{
    find_split_group_impl, now_ms, parse_split_filename, refresh_tray_menu, sync_global_shortcuts,
    verify_gguf_file_complete, DetectedSplitGroup,
};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct ModelAsset {
    pub(crate) id: String,
    pub(crate) name: String,
    /// 自定义显示名；空则回退到 name。
    #[serde(default)]
    pub(crate) display_name: Option<String>,
    pub(crate) path: String,
    pub(crate) size_bytes: u64,
    #[serde(default)]
    pub(crate) architecture: String,
    #[serde(default)]
    pub(crate) quantization: String,
    #[serde(default)]
    pub(crate) parameters: String,
    /// 该模型专属的运行预设。
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) profiles: Vec<Profile>,
    /// 旧版全局预设引用，仅用于读取旧配置文件以回填 profiles。
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) profile_ids: Vec<String>,
    /// 该模型的默认启动预设 id。
    #[serde(default)]
    pub(crate) default_profile_id: Option<String>,
    #[serde(default = "default_accent")]
    pub(crate) accent: String,
    /// 自定义标签（如角色扮演、代码、未知量化补录等）
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) tags: Vec<String>,
    /// 架构/参数量/量化来源（gguf / ninfer / filename）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) metadata_source: Option<String>,
    /// 外置 PLE / N-gram 嵌入表 GGUF 路径（llama.cpp 传 --ple，PolyStrata 传 --ple-gguf，零硬链接切换）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) ple_path: Option<String>,
    /// 分卷 GGUF 信息（单文件时缺省为 None）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) split_info: Option<ModelSplitInfo>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct ModelSplitInfo {
    pub(crate) total: u32,
    pub(crate) found: u32,
    pub(crate) parts: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) missing_parts: Vec<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct Profile {
    pub(crate) id: String,
    pub(crate) name: String,
    #[serde(default)]
    pub(crate) description: String,
    #[serde(default = "default_host")]
    pub(crate) host: String,
    #[serde(default = "default_port")]
    pub(crate) port: u16,
    #[serde(default)]
    pub(crate) gpu_layers: i32,
    #[serde(default = "default_context_size")]
    pub(crate) context_size: u32,
    #[serde(default = "default_threads")]
    pub(crate) threads: u16,
    #[serde(default = "default_parallel")]
    pub(crate) parallel: u32,
    #[serde(default = "default_batch_size")]
    pub(crate) batch_size: u32,
    #[serde(default = "default_ubatch_size")]
    pub(crate) ubatch_size: u32,
    #[serde(default = "default_flash_attention")]
    pub(crate) flash_attention: bool,
    #[serde(default)]
    pub(crate) ncmoe_layers: i32,
    #[serde(default)]
    pub(crate) mtp: bool,
    #[serde(default)]
    pub(crate) mtp_draft_path: Option<String>,
    #[serde(default = "default_spec_draft_n_max")]
    pub(crate) spec_draft_n_max: u32,
    /// 投机采样模式（none / mtp / dflash / draft）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) spec_type: Option<String>,
    #[serde(default = "default_cache_type")]
    pub(crate) cache_type_k: String,
    #[serde(default = "default_cache_type")]
    pub(crate) cache_type_v: String,
    #[serde(default)]
    pub(crate) jinja: bool,
    #[serde(default = "default_reasoning")]
    pub(crate) reasoning: String,
    #[serde(default = "default_reasoning")]
    pub(crate) reasoning_effort: String,
    #[serde(default)]
    pub(crate) reasoning_budget: Option<i32>,
    #[serde(default = "default_load_mode")]
    pub(crate) load_mode: String,
    #[serde(default = "default_temperature")]
    pub(crate) temperature: f64,
    #[serde(default = "default_top_p")]
    pub(crate) top_p: f64,
    #[serde(default = "default_min_p")]
    pub(crate) min_p: f64,
    #[serde(default)]
    pub(crate) extra_args: String,
    /// 访问 API Key（留空则不开启鉴权，传递给 --api-key）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) api_key: Option<String>,
    /// 该预设挂载的图像识别视觉模型（mmproj）；非空时以 --mmproj 附加启动。
    #[serde(default)]
    pub(crate) mmproj_path: Option<String>,
    /// 是否禁止将视觉模型卸载到显存，强制纯系统内存运行（--no-mmproj-offload）
    #[serde(default)]
    pub(crate) no_mmproj_offload: bool,
    /// 该预设关联的 llama.cpp / ninfer 引擎分支 ID；未指定或为空则跟随全局默认主引擎。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) engine_id: Option<String>,
    /// ninfer / ninfer-kvmem 专属：KV 缓存量化格式（如 bf16 / int8 / fp8 / rk8v4 / rk4v4 / rk4v4-e8 / rk2v4-e8 / nvfp4 / k8v4）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) kv_dtype: Option<String>,
    /// ninfer 专属：预填充分块 Token 数（128 的倍数，如 256 / 512）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) prefill_chunk: Option<u32>,
    /// ninfer 专属：快速预热内核开关（--fast-prefill-kernel）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) fast_prefill_kernel: Option<bool>,
    /// ninfer 专属：显存分配策略（strict / mixed / default）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) cuda_memory_policy: Option<String>,
    /// ninfer 专属：CUDA 显卡序号（--device N）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) device_index: Option<u32>,
    /// ninfer 专属：硬件调优 Profile（off / auto / calibrate）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) device_profile: Option<String>,
    /// ninfer 专属：自定义 Jinja 对话模板路径（--chat-template FILE）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) chat_template_path: Option<String>,
    /// ninfer 专属：硬件路线 profile 配置文件路径（--device-profile-path FILE）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) device_profile_path: Option<String>,
    /// ninfer 专属：自适应 MTP 投机采样开关
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) spec_mtp: Option<bool>,
    /// ninfer 专属：投机采样算法（mtp / dflash / dflash2）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) ninfer_spec_type: Option<String>,
    /// ninfer 专属：草稿 Token 步数（--draft-tokens N，DFlash 家族默认 5、MTP 默认 4）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) draft_tokens: Option<u32>,
    /// ninfer 专属：自适应草稿衰减（--adaptive-mtp）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) adaptive_mtp: Option<bool>,
    /// ninfer 专属：N-gram 匹配步数（--ngram-draft-tokens N）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) ngram_draft_tokens: Option<u32>,
    /// 单 ninfer 专属：系统内存借用大小（--host-cache-mib MiB）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) host_cache_mib: Option<u32>,
    /// 单 ninfer 专属：KV 缓存总上限（--kv-capacity tokens）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) kv_capacity: Option<u32>,
    /// ninfer-kvmem 专属：GPU 历史 KV 预算（--kvmem-budget tokens）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) kvmem_budget: Option<u32>,
    /// ninfer-kvmem 专属：GPU 生成预留显存（--kvmem-gen-reserve tokens）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) kvmem_gen_reserve: Option<u32>,
    /// ninfer-kvmem 专属：主机内存预算配额（--kvmem-host-mib MiB）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) kvmem_host_mib: Option<u32>,
    /// ninfer-kvmem / polystrata-kvmem 专属：历史会话保持数量（--kvmem-sessions / --retained-sessions 1..16）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) kvmem_sessions: Option<u32>,
    /// KVMem 专属：固定保留开头前缀 Token 数（--sink；留空或 0 为自动对称保留，PolyStrata 质量档推荐 8192）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) kvmem_sink_tokens: Option<u32>,
    /// KVMem PolyStrata v0.20.poly2+ 专属：固定保留尾部最近 Token 数（--recent；留空或 0 自动，质量档推荐 8192）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) kvmem_recent_tokens: Option<u32>,
    /// KVMem PolyStrata v0.20.poly2+ 专属：保留历史会话的最小完整 Token 门槛（--cache-min-tokens；0 关闭，质量档推荐 2048）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) kvmem_cache_min_tokens: Option<u32>,
    /// KVMem PolyStrata v0.20.poly2+ 专属：Qwen4 DMTP 权重目录路径或 "auto"（--dmtp-dir）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) dmtp_dir: Option<String>,
    /// KVMem PolyStrata v0.20.poly2+ 专属：DMTP 权重格式（--dmtp-weights：auto | nvfp4 | q8 | bf16）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) dmtp_weights: Option<String>,
    /// KVMem PolyStrata v0.20.poly2+ 专属：DMTP 第 4 层全注意力窗口上限（--dmtp-full-window：auto 或非负整数）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) dmtp_full_window: Option<String>,
    /// KVMem PolyStrata v0.20.poly2+ 专属：共享 2-bit 短表草稿筛选（--draft-screen）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) draft_screen: Option<bool>,
    /// KVMem PolyStrata v0.20.poly2+ 专属：非贪婪采样精确 Leviathan 拒绝采样（--leviathan）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) leviathan: Option<bool>,
    /// KVMem PolyStrata v0.20.poly2+ 专属：思考未收口自动闭合续写（--reasoning-close-retry，默认开启）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) reasoning_close_retry: Option<bool>,
    /// KVMem PolyStrata v0.20.poly2+ 专属：GPU Overlay / CPU 视觉空闲卸载秒数（--vision-idle-s，默认 120）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) vision_idle_seconds: Option<u32>,
    /// ninfer 专属：默认输出 Token 上限（--default-max-tokens；0 = 不限制生成到上下文耗尽。
    /// 思考 token 计入输出上限，服务端默认 8192 会截断 xhigh 长思考；NInfer 官方模板即为 0）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) default_max_tokens: Option<u32>,
    /// top-k 采样（--top-k N；NInfer 官方模板为 20，llama.cpp 为 40，0 = 关闭）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) top_k: Option<u32>,
    /// 采样随机种子（--seed N；-1 表示每次随机）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) seed: Option<i64>,
    /// ninfer 专属：CUDA Graph 驱动状态预留显存（--cuda-graph-allowance-mib MiB；NInfer 官方模板为 72）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) cuda_graph_allowance_mib: Option<u32>,
    /// ninfer 专属：启用图片与视频输入（--vision）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) vision: Option<bool>,
    /// ninfer 专属：快捷开启 CPU 视觉（--vision-cpu）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) vision_cpu: Option<bool>,
    /// ninfer 专属：视觉组件放置位置（--vision-residency，如 resident / overlay）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) vision_residency: Option<String>,
    /// ninfer 专属：每项媒体的视觉 token 上限（--vision-max-merged N）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) vision_max_merged: Option<u32>,
    /// ninfer 专属：已处理媒体缓存 MiB（--media-cache-mib MiB）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) media_cache_mib: Option<u32>,
    /// ninfer 专属：活跃媒体总预算 MiB（--media-live-mib MiB）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) media_live_mib: Option<u32>,
    /// ninfer 专属：媒体预处理线程数（--media-preprocess-threads N）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) media_preprocess_threads: Option<u32>,
    /// ninfer 专属：GDN 循环状态采用 FP16（--gdn-state-fp16）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) gdn_state_fp16: Option<bool>,
    /// ninfer 专属：混合前缀缓存优化（--use-alt-prefix-caching）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) use_alt_prefix_caching: Option<bool>,
    /// ninfer 专属：GPU 状态快照槽位（--device-snapshot-slots N）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) device_snapshot_slots: Option<u32>,
    /// ninfer 专属：保留历史思考（--preserve-thinking）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) preserve_thinking: Option<bool>,
    /// PolyStrata 专属：显存安全预留 MiB（--vram-reserve-mib；原版默认 768，KVMem 版默认 256）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) vram_reserve_mib: Option<u32>,
    /// PolyStrata 专属：内存专家池上限 MiB（--ram-experts-mib；-1 关闭以保 Decode 速度，-2 自动，>0 指定 MiB）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) ram_experts_mib: Option<i32>,
    /// 原版 PolyStrata 专属：专家热度剖析文件路径（--expert-profile FILE，可选）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) expert_profile_path: Option<String>,
    /// 原版 PolyStrata 专属：显存专家路由偏置（--cache-bias F，默认 0 关闭）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) poly_cache_bias: Option<f32>,
    /// 原版 PolyStrata 专属：CPU 尾部专家跳过阈值（--tail-skip N，默认 0 关闭）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) poly_tail_skip: Option<u32>,
    /// 原版 PolyStrata 专属：异步延迟计算秩（--defer-rank N，-1 关闭，>=0 开启）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) poly_defer_rank: Option<i32>,
    /// 原版 PolyStrata 专属：长历史 KV 卸载模式（off 全放显存 | resident 流式 --kv-resident | basinkv 稀疏 --basinkv）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) poly_kv_offload: Option<String>,
    /// 原版 PolyStrata 专属：显存常驻 KV Token 数（resident 模式对应 --kv-resident；basinkv 模式对应 --basinkv-resident）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) poly_kv_resident: Option<u32>,
    /// 原版 PolyStrata v0.2.20-poly.12+ 专属：精选草稿词表预设或文件路径（--draft-vocab-file：auto / cjk / en / latin / fr / cyrillic / arabic / 自定义路径）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) poly_draft_vocab: Option<String>,
    /// 原版 PolyStrata v0.2.20-poly.12+ 专属：4-bit Q4_0 草稿 LM Head（--draft-head-q4，CUDA/HIP，省 31%~47% 草稿头显存）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) poly_draft_head_q4: Option<bool>,
    /// Basalt 专属：草稿器选择（auto 自动 | dflash2 | mtp | dmtp | off 关闭）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) basalt_drafter: Option<String>,
    /// Basalt 专属：投机验证窗口大小（--spec N；None 表示跟随模型默认）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) basalt_spec: Option<u32>,
    /// Basalt 专属：视觉模式（dynamic 动态按需加载 | off 关闭 | cpu；旧的 gpu 选项已下线，启动时回退 dynamic）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) basalt_vision: Option<String>,
    /// Basalt 专属：多轮视觉对话缓存图像嵌入（--media-cache，配合 --vision dynamic 使用；默认 true）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) basalt_media_cache: Option<bool>,
    /// Basalt 专属：思考块最大围栏代码块数（--thinking-max-codeblocks N；0/None 关闭，建议 6~8 防代码思考死循环）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) basalt_thinking_max_codeblocks: Option<u32>,
    /// Basalt 专属：PLE n-gram 表读取模式（auto 引擎默认 | direct | ram）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) basalt_ple_io: Option<String>,
    /// Basalt 专属：内存专家池上限 GiB（--resident-budget-gib N；None/0 自动）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) basalt_resident_budget_gib: Option<u32>,
    /// Basalt 专属：CPU 专家计算工作线程数（--pool-workers N；None/0 自动）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) basalt_pool_workers: Option<u32>,
    /// Basalt 专属：PLE n-gram 内存行缓存条数（--ple-row-cache N；None/0 不传参交给引擎默认）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) basalt_ple_row_cache: Option<u32>,
    /// Basalt 专属：显存常驻 KV Token 数（--kv-resident N；0 = 弹性 KV 池，推荐 >= 20480 如 49152 静态锁死长上下文防 WDDM 断流）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) basalt_kv_resident: Option<u32>,
    /// Basalt 专属：自动收缩超出剩余上下文的 max_tokens 防止报 400（--fit-max-tokens；默认 true）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) basalt_fit_max_tokens: Option<bool>,
    /// Basalt 专属：显式开启锁页内存专家池（--resident-experts；None/false 不传参交给引擎默认）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) basalt_resident_experts: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct LlamaEngine {
    pub(crate) id: String,
    pub(crate) name: String,
    pub(crate) path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) backend: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) cuda_version: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) version: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) created_at: Option<u64>,
    /// 引擎架构类型：llamacpp（默认） | ninfer | ninfer_kvmem
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) engine_type: Option<String>,
}

fn default_host() -> String { "0.0.0.0".into() }
fn default_port() -> u16 { 9931 }
fn default_context_size() -> u32 { 8192 }
fn default_threads() -> u16 { 8 }
fn default_batch_size() -> u32 { 512 }
fn default_flash_attention() -> bool { true }
fn default_temperature() -> f64 { 0.7 }
fn default_top_p() -> f64 { 0.9 }
fn default_min_p() -> f64 { 0.05 }
fn default_accent() -> String { "violet".into() }
fn default_parallel() -> u32 { 1 }
fn default_ubatch_size() -> u32 { 256 }
fn default_cache_type() -> String { "f32".into() }
fn default_reasoning() -> String { "auto".into() }
fn default_load_mode() -> String { "mmap".into() }
fn default_spec_draft_n_max() -> u32 { 3 }

fn default_dynamic_load_port() -> u16 { 9930 }
fn default_dynamic_load_host() -> String { "127.0.0.1".into() }
fn default_dynamic_load_mode() -> String { "wait".into() }
fn default_dynamic_load_list_presets() -> bool { true }

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct AppConfig {
    #[serde(default)]
    pub(crate) server_path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) active_engine_id: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) engines: Vec<LlamaEngine>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) models: Vec<ModelAsset>,
    /// 旧版全局预设池，仅兼容旧配置文件；新配置的预设已内置于每个模型。
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) profiles: Vec<Profile>,
    /// 界面主题：light(默认) 或 dark。
    #[serde(default)]
    pub(crate) theme: Option<String>,
    /// 全局标签库池（用户自定义维护的标签列表）
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) custom_tags: Vec<String>,
    /// 界面语言：zh（默认）/ en，设置页可切换并持久化
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) language: Option<String>,
    /// 性能监测总开关（默认开启；关闭后整块指标与轮询一起停止）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) perf_monitor_enabled: Option<bool>,
    /// GPU 负载 / 显存监测（默认开启；无 NVIDIA 驱动时自动隐藏）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) gpu_monitor_enabled: Option<bool>,
    /// CPU 使用率监测（默认开启，仅在总开关开启时生效）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) monitor_cpu_enabled: Option<bool>,
    /// 系统内存监测（默认开启，仅在总开关开启时生效）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) monitor_memory_enabled: Option<bool>,
    /// 显卡温度实时读数（默认开启；无 NVIDIA 驱动时自动隐藏）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) gpu_temp_enabled: Option<bool>,
    /// 显存占用监测（默认开启；旧配置缺省时跟随 GPU 开关）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) vram_monitor_enabled: Option<bool>,
    /// 显卡功耗监测（默认开启；旧配置缺省时跟随 GPU 开关）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) power_monitor_enabled: Option<bool>,
    /// 性能卡片指标顺序（gpu / vram / power / temp / cpu / memory）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) perf_item_order: Option<Vec<String>>,
    /// 性能卡片每项展示样式（large / medium / small / text）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) perf_item_styles: Option<HashMap<String, String>>,
    /// 性能卡片自定义预设（名称、指标顺序与每项展示样式）。
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) perf_presets: Vec<PerfPreset>,
    /// 社区探索「刻面筛选」侧边栏是否折叠（默认展开）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) explore_sidebar_collapsed: Option<bool>,
    /// Hugging Face 授权 Token（门禁模型下载必需；明文保存在本地配置文件中）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) hf_token: Option<String>,
    /// 最近一次 whoami 验证通过的用户名（设置页展示「已绑定」状态用）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) hf_token_user: Option<String>,
    pub(crate) preferred_model_id: Option<String>,
    pub(crate) preferred_profile_id: Option<String>,
    /// 网络与代理配置（跟随系统 / 手动代理 / GitHub 镜像）；缺省为跟随系统。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) network: Option<NetworkConfig>,
    /// 自定义 llama.cpp 安装目录；缺省为应用数据目录下的 llamacpp。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) llamacpp_dir: Option<String>,
    /// 模型存储根目录（社区下载 / 自动扫描）；缺省为应用数据目录下的 models。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) models_dir: Option<String>,
    /// 社区下载分段并行线程数：缺省自动（按文件大小分 2~8 段）；1 = 单流不分段；n≥2 = 固定段数（夹到 [2, 8]）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) download_threads: Option<u32>,
    /// 启动时自动检查应用更新；缺省开启。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) auto_update_enabled: Option<bool>,
    /// 关闭主窗口时是否最小化到托盘（缺省开启）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) minimize_to_tray_on_close: Option<bool>,
    /// 用户选定的硬件加速后端（cuda / vulkan / cpu）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) llama_backend: Option<String>,
    /// 用户选定的 CUDA 版本偏好（如 "13"、"13.4"、"12" 等）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) llama_cuda_version: Option<String>,
    /// llama.cpp 更新通道：nightly（默认，最新构建版 bXXXX）| stable（官方正式版 vX.Y.Z）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) llama_release_channel: Option<String>,
    /// 全局快捷键自定义配置
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) shortcuts: Option<ShortcutsConfig>,
    /// NInfer 转换器独立整合包 GitHub 仓库（owner/repo）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) ninfer_converter_repo: Option<String>,
    /// 自定义本地 NInfer 转换器目录；缺省为应用数据目录下的 ninfer_converter
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) ninfer_converter_dir: Option<String>,
    /// 是否开启实验室功能与左侧「实验室」菜单（默认开启）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) lab_enabled: Option<bool>,
    /// 左侧菜单栏自定义顺序（支持含 settings 在内的全部菜单项拖动排序）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) sidebar_nav_order: Option<Vec<String>>,
    /// 左侧菜单栏已隐藏项（仅允许 explore / playground / logs / lab）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) sidebar_hidden_pages: Option<Vec<String>>,
    /// NInfer 转换历史记录
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) ninfer_convert_history: Vec<NinferConvertHistoryItem>,
    /// 动态换载：按 API 请求中的 model 自动切换模型与引擎（默认关闭，独立端口）。
    #[serde(default)]
    pub(crate) dynamic_load_enabled: bool,
    /// 动态换载常驻监听端口（默认 9930，预设端口保持不变）。
    #[serde(default = "default_dynamic_load_port")]
    pub(crate) dynamic_load_port: u16,
    /// 动态换载监听地址：127.0.0.1（默认）或 0.0.0.0（局域网）。
    #[serde(default = "default_dynamic_load_host")]
    pub(crate) dynamic_load_host: String,
    /// 动态换载切换策略：wait（等待新引擎就绪后转发）或 reject（立即返回 503）。
    #[serde(default = "default_dynamic_load_mode")]
    pub(crate) dynamic_load_mode: String,
    /// 动态换载统一 API Key（可选；留空则路由不要求客户端鉴权，转发时使用目标引擎自身密钥）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) dynamic_load_api_key: Option<String>,
    /// 动态换载：`/v1/models` 是否列出各预设别名（`模型@预设名`）；关闭后仅返回默认别名。
    #[serde(default = "default_dynamic_load_list_presets")]
    pub(crate) dynamic_load_list_presets: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct NinferConvertHistoryItem {
    #[serde(default)]
    pub(crate) id: String,
    #[serde(default)]
    pub(crate) source_path: String,
    #[serde(default)]
    pub(crate) source_name: String,
    #[serde(default)]
    pub(crate) output_path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) size_bytes: Option<u64>,
    #[serde(default)]
    pub(crate) status: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) include_mtp: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) vision_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) recipe: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) error: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) duration_sec: Option<u64>,
    #[serde(default)]
    pub(crate) created_at: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct PerfPreset {
    #[serde(default)]
    pub(crate) id: String,
    #[serde(default)]
    pub(crate) name: String,
    #[serde(default)]
    pub(crate) order: Vec<String>,
    #[serde(default)]
    pub(crate) styles: HashMap<String, String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct ShortcutsConfig {
    #[serde(default = "default_false")]
    pub(crate) enabled: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) toggle_window: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) start_server: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) stop_server: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) switch_engine: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct NetworkConfig {
    /// "system"（跟随系统代理）/ "manual"（手动 HTTP/SOCKS5）/ "direct"（直连）
    #[serde(default = "default_proxy_mode")]
    pub(crate) proxy_mode: String,
    #[serde(default)]
    pub(crate) proxy_url: String,
}

fn default_proxy_mode() -> String {
    "system".into()
}

impl Default for NetworkConfig {
    fn default() -> Self {
        Self {
            proxy_mode: default_proxy_mode(),
            proxy_url: String::new(),
        }
    }
}

fn default_false() -> bool {
    false
}

impl Default for ShortcutsConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            toggle_window: Some("Alt+Shift+C".to_string()),
            start_server: Some("Alt+Shift+S".to_string()),
            stop_server: Some("Alt+Shift+X".to_string()),
            switch_engine: Some("Alt+Shift+E".to_string()),
        }
    }
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            server_path: String::new(),
            active_engine_id: None,
            engines: Vec::new(),
            models: Vec::new(),
            profiles: vec![Profile {
                id: "balanced".into(),
                name: "均衡模式".into(),
                description: "日常对话与编码的推荐配置".into(),
                host: default_host(),
                port: 9931,
                gpu_layers: 35,
                context_size: 8192,
                threads: 8,
                parallel: default_parallel(),
                batch_size: 512,
                ubatch_size: default_ubatch_size(),
                flash_attention: true,
                ncmoe_layers: 0,
                mtp: false,
                mtp_draft_path: None,
                spec_draft_n_max: default_spec_draft_n_max(),
                spec_type: None,
                cache_type_k: default_cache_type(),
                cache_type_v: default_cache_type(),
                jinja: true,
                reasoning: default_reasoning(),
                reasoning_effort: default_reasoning(),
                reasoning_budget: None,
                load_mode: default_load_mode(),
                temperature: 0.7,
                top_p: 0.9,
                min_p: 0.05,
                extra_args: String::new(),
                api_key: None,
                mmproj_path: None,
                no_mmproj_offload: false,
                engine_id: None,
                kv_dtype: None,
                prefill_chunk: None,
                fast_prefill_kernel: None,
                cuda_memory_policy: None,
                device_index: None,
                device_profile: None,
                chat_template_path: None,
                device_profile_path: None,
                spec_mtp: None,
                ninfer_spec_type: None,
                draft_tokens: None,
                adaptive_mtp: None,
                ngram_draft_tokens: None,
                host_cache_mib: None,
                kv_capacity: None,
                kvmem_budget: None,
                kvmem_gen_reserve: None,
                kvmem_host_mib: None,
                kvmem_sessions: None,
                kvmem_sink_tokens: None,
                kvmem_recent_tokens: None,
                kvmem_cache_min_tokens: None,
                dmtp_dir: None,
                dmtp_weights: None,
                dmtp_full_window: None,
                draft_screen: None,
                leviathan: None,
                reasoning_close_retry: None,
                vision_idle_seconds: None,
                default_max_tokens: None,
                top_k: None,
                seed: None,
                cuda_graph_allowance_mib: None,
                vision: None,
                vision_cpu: None,
                vision_residency: None,
                vision_max_merged: None,
                media_cache_mib: None,
                media_live_mib: None,
                media_preprocess_threads: None,
                gdn_state_fp16: None,
                use_alt_prefix_caching: None,
                device_snapshot_slots: None,
                preserve_thinking: None,
                vram_reserve_mib: None,
                ram_experts_mib: None,
                expert_profile_path: None,
                poly_cache_bias: None,
                poly_tail_skip: None,
                poly_defer_rank: None,
                poly_kv_offload: None,
                poly_kv_resident: None,
                poly_draft_vocab: None,
                poly_draft_head_q4: None,
                basalt_drafter: None,
                basalt_spec: None,
                basalt_vision: None,
                basalt_media_cache: None,
                basalt_thinking_max_codeblocks: None,
                basalt_ple_io: None,
                basalt_resident_budget_gib: None,
                basalt_pool_workers: None,
                basalt_ple_row_cache: None,
                basalt_kv_resident: None,
                basalt_fit_max_tokens: None,
                basalt_resident_experts: None,
            }],
            theme: None,
            custom_tags: Vec::new(),
            language: None,
            perf_monitor_enabled: None,
            gpu_monitor_enabled: None,
            monitor_cpu_enabled: None,
            monitor_memory_enabled: None,
            gpu_temp_enabled: None,
            vram_monitor_enabled: None,
            power_monitor_enabled: None,
            perf_item_order: None,
            perf_item_styles: None,
            perf_presets: Vec::new(),
            explore_sidebar_collapsed: None,
            hf_token: None,
            hf_token_user: None,
            preferred_model_id: None,
            preferred_profile_id: None,
            network: None,
            llamacpp_dir: None,
            models_dir: None,
            download_threads: None,
            auto_update_enabled: None,
            minimize_to_tray_on_close: None,
            llama_backend: None,
            llama_cuda_version: None,
            llama_release_channel: None,
            shortcuts: Some(ShortcutsConfig::default()),
            ninfer_converter_repo: None,
            ninfer_converter_dir: None,
            lab_enabled: Some(true),
            sidebar_nav_order: None,
            sidebar_hidden_pages: None,
            ninfer_convert_history: Vec::new(),
            dynamic_load_enabled: false,
            dynamic_load_port: default_dynamic_load_port(),
            dynamic_load_host: default_dynamic_load_host(),
            dynamic_load_mode: default_dynamic_load_mode(),
            dynamic_load_api_key: None,
            dynamic_load_list_presets: default_dynamic_load_list_presets(),
        }
    }
}

fn config_path(app: &AppHandle) -> Result<PathBuf, String> {
    let directory = app.path().app_config_dir().map_err(|error| error.to_string())?;
    fs::create_dir_all(&directory).map_err(|error| error.to_string())?;
    Ok(directory.join("config.json"))
}

/// 配置读取缓存：按（路径, mtime）命中，避免每个命令都重新读盘解析 JSON
/// （hf_avatar 每个作者一次、hf_download / start_server 等十余处高频调用）。
/// save_config 落盘后 mtime 变化，缓存自动失效，无需手动清理。
struct ConfigCacheEntry {
    path: PathBuf,
    modified: Option<SystemTime>,
    config: AppConfig,
}
static CONFIG_CACHE: OnceLock<Mutex<Option<ConfigCacheEntry>>> = OnceLock::new();

fn file_mtime(path: &Path) -> Option<SystemTime> {
    fs::metadata(path).and_then(|meta| meta.modified()).ok()
}

pub(crate) fn read_config(app: &AppHandle) -> Result<AppConfig, String> {
    let path = config_path(app)?;
    if !path.exists() {
        return Ok(AppConfig::default());
    }
    let modified = file_mtime(&path);
    if let Ok(guard) = CONFIG_CACHE.get_or_init(|| Mutex::new(None)).lock() {
        if let Some(entry) = guard.as_ref() {
            if entry.path == path && entry.modified == modified {
                return Ok(entry.config.clone());
            }
        }
    }
    let contents = fs::read_to_string(&path).map_err(|error| error.to_string())?;
    let mut config: AppConfig = serde_json::from_str(&contents).map_err(|error| error.to_string())?;
    for eng in &mut config.engines {
        let p = PathBuf::from(&eng.path);
        if let Some(parent) = p.parent() {
            if let Some(installed) = get_installed_cuda_version(parent) {
                eng.cuda_version = Some(installed);
            }
        }
    }
    if let Some(ref mut sc) = config.shortcuts {
        if sc.switch_engine.as_deref() == Some("Ctrl+E") {
            sc.switch_engine = Some("Alt+Shift+E".to_string());
        }
    }
    if let Ok(mut guard) = CONFIG_CACHE.get_or_init(|| Mutex::new(None)).lock() {
        *guard = Some(ConfigCacheEntry { path: path.clone(), modified, config: config.clone() });
    }
    Ok(config)
}

#[tauri::command]
pub(crate) fn load_config(app: AppHandle) -> Result<AppConfig, String> {
    read_config(&app)
}

fn save_config_internal(app: &AppHandle, config: &AppConfig, sync_shortcuts: bool) -> Result<(), String> {
    let path = config_path(app)?;
    let temporary = path.with_extension("json.tmp");
    let backup = path.with_extension("json.bak");
    let contents = serde_json::to_vec_pretty(config).map_err(|error| error.to_string())?;
    fs::write(&temporary, &contents).map_err(|error| error.to_string())?;
    // Windows 的 rename 不能覆盖已存在目标：旧文件先挪为 .bak，rename 失败立即回滚，任何一步中断都不会丢配置
    if path.exists() {
        fs::rename(&path, &backup).map_err(|error| error.to_string())?;
    }
    if let Err(error) = fs::rename(&temporary, &path) {
        let _ = fs::rename(&backup, &path);
        return Err(error.to_string());
    }
    let _ = fs::remove_file(&backup);
    if let Ok(mut guard) = CONFIG_CACHE.get_or_init(|| Mutex::new(None)).lock() {
        *guard = None;
    }
    refresh_tray_menu(app);
    if sync_shortcuts {
        sync_global_shortcuts(app, config);
    }
    // 动态换载路由随配置即时生效（开关、端口、密钥变更无需重启应用）
    crate::api_router::sync_router(app);
    Ok(())
}

#[tauri::command]
pub(crate) fn save_config(app: AppHandle, config: AppConfig) -> Result<(), String> {
    save_config_internal(&app, &config, true)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct ConfigBackupEnvelope {
    kind: String,
    version: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    exported_at: Option<u64>,
    config: AppConfig,
}

/// 导出当前配置。去掉 Hugging Face Token 及绑定用户名、预设 API Key、动态换载密钥，避免令牌与隐私信息外泄。
#[tauri::command]
pub(crate) async fn export_config_backup(app: AppHandle) -> Result<String, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let mut config = read_config(&app)?;
        config.hf_token = None;
        config.hf_token_user = None;
        config.dynamic_load_api_key = None;
        for model in &mut config.models {
            for profile in &mut model.profiles {
                profile.api_key = None;
            }
        }
        for profile in &mut config.profiles {
            profile.api_key = None;
        }
        let backup = ConfigBackupEnvelope {
            kind: "cookllm-config".into(),
            version: 2,
            exported_at: Some(now_ms()),
            config,
        };
        let contents = serde_json::to_vec_pretty(&backup).map_err(|error| error.to_string())?;
        let file_name = format!("CookLLM-config-{}.json", backup.exported_at.unwrap_or(0));
        let Some(target) = app
            .dialog()
            .file()
            .set_file_name(&file_name)
            .add_filter("CookLLM 配置", &["json"])
            .blocking_save_file()
        else {
            return Ok(String::new());
        };
        let Some(path) = target.as_path() else {
            return Err("无法写入所选路径".into());
        };
        fs::write(path, contents).map_err(|error| error.to_string())?;
        Ok(path.to_string_lossy().to_string())
    })
    .await
    .map_err(|e| format!("导出配置任务中断：{e}"))?
}

/// 读取一份备份。返回包含信封元数据和配置内容的 Envelope。
#[tauri::command]
pub(crate) async fn pick_config_backup(app: AppHandle) -> Result<Option<ConfigBackupEnvelope>, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let Some(file_path) = app
            .dialog()
            .file()
            .add_filter("CookLLM 配置", &["json"])
            .blocking_pick_file()
        else {
            return Ok(None);
        };
        let Some(path) = file_path.as_path() else {
            return Err("无法读取所选文件".into());
        };
        let contents = fs::read_to_string(path).map_err(|error| error.to_string())?;
        let value: serde_json::Value =
            serde_json::from_str(&contents).map_err(|error| format!("配置文件不是有效 JSON：{}", error))?;
        let (kind, version, exported_at, config_value) =
            if value.get("kind").and_then(|item| item.as_str()) == Some("cookllm-config") {
                let v = value.get("version").and_then(|item| item.as_u64()).unwrap_or(1) as u32;
                let at = value
                    .get("exported_at")
                    .or_else(|| value.get("exportedAt"))
                    .and_then(|item| item.as_u64());
                let cfg = value
                    .get("config")
                    .cloned()
                    .ok_or_else(|| "配置备份缺少 config 字段".to_string())?;
                ("cookllm-config".to_string(), v, at, cfg)
            } else if value.get("models").is_some() || value.get("serverPath").is_some() {
                ("cookllm-config".to_string(), 1, None, value)
            } else {
                return Err("这不是 CookLLM 配置备份".into());
            };
        let config: AppConfig =
            serde_json::from_value(config_value).map_err(|error| format!("配置备份无法识别：{}", error))?;
        Ok(Some(ConfigBackupEnvelope {
            kind,
            version,
            exported_at,
            config,
        }))
    })
    .await
    .map_err(|e| format!("读取配置备份中断：{e}"))?
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct DeleteModelFilesResult {
    pub(crate) deleted_paths: Vec<String>,
    pub(crate) deleted_bytes: u64,
}

fn normalize_model_path_key(path: &Path) -> String {
    let resolved = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
    let raw = resolved.to_string_lossy();
    #[cfg(target_os = "windows")]
    {
        raw.trim_start_matches("\\\\?\\").to_lowercase()
    }
    #[cfg(not(target_os = "windows"))]
    {
        raw.into_owned()
    }
}

fn is_allowed_model_disk_file(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
        return false;
    };
    let lower = name.to_ascii_lowercase();
    lower.ends_with(".gguf")
        || lower.ends_with(".ninfer")
        || lower.ends_with(".basalt")
        || lower.contains(".ninfer.part-")
        || lower.ends_with(".ninfer.conversion.json")
}

/// 解析待彻底删除模型在磁盘上关联的真实模型文件集合（自动纳入分卷 GGUF / 分卷 .ninfer，
/// 并跳过仍被其他未移除模型引用的路径，同时限定扩展名为受控模型文件）。
pub(crate) fn collect_registered_model_delete_targets(
    config: &AppConfig,
    model_ids: &[String],
) -> Vec<PathBuf> {
    let id_set: HashSet<&str> = model_ids.iter().map(String::as_str).collect();
    if id_set.is_empty() {
        return Vec::new();
    }

    let mut protected_keys = HashSet::new();
    for model in &config.models {
        if id_set.contains(model.id.as_str()) {
            continue;
        }
        let primary = Path::new(model.path.trim());
        if !model.path.trim().is_empty() {
            protected_keys.insert(normalize_model_path_key(primary));
        }
        if let Some(split) = &model.split_info {
            for part in &split.parts {
                if !part.trim().is_empty() {
                    protected_keys.insert(normalize_model_path_key(Path::new(part.trim())));
                }
            }
        }
    }

    let mut seen_keys = HashSet::new();
    let mut targets = Vec::new();
    let mut push_candidate = |p: PathBuf| {
        if p.as_os_str().is_empty() || !is_allowed_model_disk_file(&p) {
            return;
        }
        let key = normalize_model_path_key(&p);
        if protected_keys.contains(&key) || !seen_keys.insert(key) {
            return;
        }
        targets.push(p);
    };

    for model in &config.models {
        if !id_set.contains(model.id.as_str()) {
            continue;
        }
        let trimmed = model.path.trim();
        if trimmed.is_empty() {
            continue;
        }
        let primary = PathBuf::from(trimmed);
        let lower_primary = trimmed.to_ascii_lowercase();

        push_candidate(primary.clone());

        if let Some(split) = &model.split_info {
            for part in &split.parts {
                let pt = part.trim();
                if !pt.is_empty() {
                    push_candidate(PathBuf::from(pt));
                }
            }
        }

        if lower_primary.ends_with(".gguf") {
            if let Some(group) = find_split_group_impl(&primary) {
                for part in group.parts {
                    push_candidate(PathBuf::from(part));
                }
            }
        } else if lower_primary.ends_with(".ninfer") {
            if let (Some(parent), Some(fname)) = (primary.parent(), primary.file_name().and_then(|s| s.to_str())) {
                let prefix = format!("{fname}.part-");
                if let Ok(entries) = fs::read_dir(parent) {
                    for entry in entries.flatten() {
                        let p = entry.path();
                        if p.is_file() {
                            if let Some(name) = p.file_name().and_then(|s| s.to_str()) {
                                if name.starts_with(&prefix) {
                                    push_candidate(p);
                                }
                            }
                        }
                    }
                }
                let sidecar = PathBuf::from(format!("{}.conversion.json", primary.to_string_lossy()));
                if sidecar.is_file() {
                    push_candidate(sidecar);
                }
            }
        }
    }

    targets
}

/// 彻底删除已登记模型的磁盘文件（仅允许删除当前配置中已注册的模型主体及其分卷文件，
/// 运行中的模型会被拦截；未传入或磁盘已缺失的文件自动跳过）。
#[tauri::command]
pub(crate) async fn delete_registered_model_files(
    app: AppHandle,
    state: State<'_, ProcessState>,
    model_ids: Vec<String>,
) -> Result<DeleteModelFilesResult, String> {
    if model_ids.is_empty() {
        return Ok(DeleteModelFilesResult {
            deleted_paths: Vec::new(),
            deleted_bytes: 0,
        });
    }

    if let Ok(guard) = state.0.lock() {
        if let Some(proc) = guard.as_ref() {
            if let Some(running_id) = proc.status.model_id.as_deref() {
                if model_ids.iter().any(|id| id == running_id) {
                    return Err("目标模型正在运行中，请先停止服务后再删除文件".into());
                }
            }
        }
    }

    tauri::async_runtime::spawn_blocking(move || {
        let config = read_config(&app)?;
        let targets = collect_registered_model_delete_targets(&config, &model_ids);
        let mut deleted_paths = Vec::new();
        let mut deleted_bytes = 0u64;

        for target in targets {
            if !target.exists() {
                continue;
            }
            if !target.is_file() {
                continue;
            }
            let bytes = fs::metadata(&target).map(|m| m.len()).unwrap_or(0);
            fs::remove_file(&target)
                .map_err(|error| format!("删除模型文件失败（{}）：{}", target.display(), error))?;
            deleted_bytes = deleted_bytes.saturating_add(bytes);
            deleted_paths.push(target.to_string_lossy().to_string());
        }

        Ok(DeleteModelFilesResult {
            deleted_paths,
            deleted_bytes,
        })
    })
    .await
    .map_err(|error| format!("删除模型文件任务已中断：{error}"))?
}

/// 根据参考分卷文件名（如 `Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf`）生成指定卷号的目标文件名，
/// 完整保留前缀、分隔符、零填充位数与后缀大小写。
pub(crate) fn build_split_part_filename(reference_filename: &str, target_part: u32) -> Option<(String, u32)> {
    let stem_end = reference_filename.len().checked_sub(5)?;
    let stem = reference_filename.get(..stem_end)?;
    let ext = reference_filename.get(stem_end..)?;
    if !ext.eq_ignore_ascii_case(".gguf") {
        return None;
    }

    let bytes = stem.as_bytes();
    let mut of_pos = None;
    for i in 0..bytes.len().saturating_sub(3) {
        if (bytes[i] == b'-' || bytes[i] == b'_')
            && bytes[i + 1].eq_ignore_ascii_case(&b'o')
            && bytes[i + 2].eq_ignore_ascii_case(&b'f')
            && (bytes[i + 3] == b'-' || bytes[i + 3] == b'_')
        {
            of_pos = Some(i);
        }
    }
    let of_pos = of_pos?;
    let left = &stem[..of_pos];
    let right = &stem[of_pos + 4..];

    let total_parts: u32 = right.parse().ok()?;
    if total_parts <= 1 || total_parts > 9999 {
        return None;
    }
    if target_part < 1 || target_part > total_parts {
        return None;
    }

    let last_sep = left.rfind(|c| c == '-' || c == '_' || c == '.')?;
    let part_str = &left[last_sep + 1..];
    let current_part: u32 = part_str.parse().ok()?;
    if current_part < 1 || current_part > total_parts {
        return None;
    }

    let prefix_with_sep = &left[..=last_sep];
    if last_sep == 0 {
        return None;
    }
    let mid_and_right = &stem[of_pos..];
    let width = part_str.len().max(1);
    Some((
        format!("{prefix_with_sep}{target_part:0width$}{mid_and_right}{ext}"),
        total_parts,
    ))
}

/// 识别独立的 N-gram / Engram 共享嵌入表文件（如 `Qwen4-35B-A3B-ngram-BF16.gguf`、`*-engram-Q8_0.gguf`）
pub(crate) fn is_ngram_aux_filename(filename: &str) -> bool {
    let lower = filename.to_ascii_lowercase();
    if !lower.ends_with(".gguf") || parse_split_filename(filename).is_some() {
        return false;
    }
    let stem = &lower[..lower.len().saturating_sub(5)];
    stem.split(|c: char| c == '-' || c == '_' || c == '.' || c == ' ')
        .any(|tok| tok == "ngram" || tok == "engram")
}

fn is_same_volume(a: &Path, b: &Path) -> bool {
    #[cfg(target_os = "windows")]
    {
        use std::path::Component;
        let prefix_of = |p: &Path| -> Option<String> {
            match p.components().next() {
                Some(Component::Prefix(pre)) => {
                    Some(pre.as_os_str().to_string_lossy().to_ascii_lowercase())
                }
                _ => None,
            }
        };
        match (prefix_of(a), prefix_of(b)) {
            (Some(pa), Some(pb)) => pa == pb,
            _ => true,
        }
    }
    #[cfg(not(target_os = "windows"))]
    {
        let _ = (a, b);
        true
    }
}

fn is_cross_device_error(err: &std::io::Error) -> bool {
    #[cfg(target_os = "windows")]
    {
        if err.raw_os_error() == Some(17) {
            return true;
        }
    }
    #[cfg(unix)]
    {
        if err.raw_os_error() == Some(18) {
            return true;
        }
    }
    err.kind() == std::io::ErrorKind::CrossesDevices
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct LinkSplitShardResult {
    /// "hardlink" | "copy" | "same_file" | "cross_device"
    pub mode: String,
    pub target_path: String,
    pub source_bytes: u64,
    pub group: Option<DetectedSplitGroup>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct SplitShardCandidate {
    pub path: String,
    pub file_name: String,
    pub folder_hint: String,
    pub size_bytes: u64,
    /// "ngram" | "shard"
    pub kind: String,
    pub same_drive: bool,
}

pub(crate) fn link_split_shard_impl(
    primary_path: &Path,
    part_index: u32,
    source_path: &Path,
    overwrite: bool,
    allow_copy_fallback: bool,
) -> Result<LinkSplitShardResult, String> {
    let ref_name = primary_path
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| "主模型路径无效".to_string())?;
    let parent = primary_path
        .parent()
        .ok_or_else(|| "无法解析主模型所在目录".to_string())?;
    let (target_filename, total_parts) = build_split_part_filename(ref_name, part_index)
        .ok_or_else(|| format!("无法按分卷规范生成第 {part_index} 卷目标文件名（参考：{ref_name}）"))?;
    if part_index < 1 || part_index > total_parts {
        return Err(format!("分卷序号超出范围：{part_index} / {total_parts}"));
    }

    if !source_path.is_file() {
        return Err(format!("所选文件不存在或不是有效文件：{}", source_path.display()));
    }
    let src_ext_ok = source_path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.eq_ignore_ascii_case("gguf"))
        .unwrap_or(false);
    if !src_ext_ok {
        return Err("仅支持关联 .gguf 格式的分卷或 N-gram 嵌入表文件".into());
    }

    let source_bytes = fs::metadata(source_path)
        .map_err(|e| format!("无法读取源文件信息：{e}"))?
        .len();
    let target_path = parent.join(&target_filename);

    let norm_src = normalize_model_path_key(source_path);
    let norm_primary = normalize_model_path_key(primary_path);
    let norm_target = normalize_model_path_key(&target_path);
    if norm_src == norm_target {
        let group = find_split_group_impl(primary_path);
        return Ok(LinkSplitShardResult {
            mode: "same_file".into(),
            target_path: target_path.to_string_lossy().to_string(),
            source_bytes,
            group,
        });
    }
    if norm_src == norm_primary && norm_primary != norm_target {
        return Err("不能将当前主分卷自身关联为其他分卷".into());
    }

    verify_gguf_file_complete(source_path)?;

    if target_path.exists() && !overwrite {
        return Err(format!("目标分卷文件已存在：{target_filename}，请确认后再替换"));
    }

    let tmp_name = format!(
        ".{target_filename}.cookllm-link-{}-{}",
        std::process::id(),
        now_ms()
    );
    let tmp_path = parent.join(tmp_name);
    let _ = fs::remove_file(&tmp_path);

    let mode = match fs::hard_link(source_path, &tmp_path) {
        Ok(()) => "hardlink",
        Err(err) if is_cross_device_error(&err) => {
            let _ = fs::remove_file(&tmp_path);
            if !allow_copy_fallback {
                return Ok(LinkSplitShardResult {
                    mode: "cross_device".into(),
                    target_path: target_path.to_string_lossy().to_string(),
                    source_bytes,
                    group: None,
                });
            }
            fs::copy(source_path, &tmp_path)
                .map_err(|copy_err| {
                    let _ = fs::remove_file(&tmp_path);
                    format!("跨盘复制分卷文件失败：{copy_err}")
                })?;
            "copy"
        }
        Err(err) => {
            let _ = fs::remove_file(&tmp_path);
            return Err(format!("创建分卷硬链接失败：{err}"));
        }
    };

    if target_path.exists() {
        if let Err(err) = fs::remove_file(&target_path) {
            let _ = fs::remove_file(&tmp_path);
            return Err(format!("替换既有分卷失败（可能被其他程序占用）：{err}"));
        }
    }
    if let Err(err) = fs::rename(&tmp_path, &target_path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(format!("落盘目标分卷文件名失败：{err}"));
    }

    let group = find_split_group_impl(primary_path);
    Ok(LinkSplitShardResult {
        mode: mode.into(),
        target_path: target_path.to_string_lossy().to_string(),
        source_bytes,
        group,
    })
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct PreparePleMountResult {
    /// 若挂载外置 PLE 前自动移除了同目录中的冗余硬链接尾卷，此处返回被移除的文件名
    pub(crate) removed_hardlink: Option<String>,
    /// 目录中是否存在非硬链接的独立尾卷文件（未自动删除以免误删唯一副本）
    pub(crate) has_standalone_trailing_shard: bool,
    /// 外置 PLE / N-gram 文件自身字节数（便于非分卷模型或前端校验展示）
    pub(crate) ple_size_bytes: u64,
    /// 清理后的最新分卷快照（total_bytes 已合并计入外置 PLE 文件体积）
    pub(crate) group: Option<DetectedSplitGroup>,
}

/// 查询文件的硬链接引用计数（NTFS 下 nNumberOfLinks >= 2 表示仍有其他路径指向同一数据块，可安全解链）
fn file_hardlink_count(path: &Path) -> Option<u32> {
    #[cfg(windows)]
    {
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::Storage::FileSystem::{
            GetFileInformationByHandle, BY_HANDLE_FILE_INFORMATION,
        };
        let file = fs::File::open(path).ok()?;
        let mut info: BY_HANDLE_FILE_INFORMATION = unsafe { std::mem::zeroed() };
        let ok = unsafe { GetFileInformationByHandle(file.as_raw_handle() as _, &mut info) };
        if ok != 0 {
            Some(info.nNumberOfLinks)
        } else {
            None
        }
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        fs::metadata(path).ok().map(|m| m.nlink() as u32)
    }
    #[cfg(not(any(windows, unix)))]
    {
        let _ = path;
        None
    }
}

pub(crate) fn prepare_ple_mount_impl(
    primary_path: &Path,
    ple_path: &Path,
) -> Result<PreparePleMountResult, String> {
    if !ple_path.is_file() {
        return Err(format!("所选 PLE / N-gram 文件不存在：{}", ple_path.display()));
    }
    let ext_ok = ple_path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.eq_ignore_ascii_case("gguf"))
        .unwrap_or(false);
    if !ext_ok {
        return Err("仅支持挂载 .gguf 格式的 PLE / N-gram 嵌入表文件".into());
    }
    verify_gguf_file_complete(ple_path)?;

    let mut removed_hardlink: Option<String> = None;
    let mut has_standalone_trailing_shard = false;

    if let (Some(ref_name), Some(parent)) = (
        primary_path.file_name().and_then(|n| n.to_str()),
        primary_path.parent(),
    ) {
        if let Some((_, _, total)) = parse_split_filename(ref_name) {
            if total >= 2 {
                if let Some((trailing_name, _)) = build_split_part_filename(ref_name, total) {
                    let trailing_path = parent.join(&trailing_name);
                    if trailing_path.is_file()
                        && normalize_model_path_key(&trailing_path) != normalize_model_path_key(ple_path)
                    {
                        if file_hardlink_count(&trailing_path).unwrap_or(1) >= 2 {
                            fs::remove_file(&trailing_path).map_err(|err| {
                                format!("移除旧硬链接分卷 {trailing_name} 失败（可能被其他程序占用）：{err}")
                            })?;
                            removed_hardlink = Some(trailing_name);
                        } else {
                            has_standalone_trailing_shard = true;
                        }
                    }
                }
            }
        }
    }

    let ple_size_bytes = fs::metadata(ple_path).map(|m| m.len()).unwrap_or(0);
    let group = crate::find_split_group_with_ple(primary_path, Some(ple_path));
    Ok(PreparePleMountResult {
        removed_hardlink,
        has_standalone_trailing_shard,
        ple_size_bytes,
        group,
    })
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct UnlinkSplitShardResult {
    pub(crate) removed_file: String,
    pub(crate) group: Option<DetectedSplitGroup>,
}

pub(crate) fn unlink_split_shard_impl(
    primary_path: &Path,
    part_index: u32,
) -> Result<UnlinkSplitShardResult, String> {
    if part_index <= 1 {
        return Err("第 1 卷为主模型文件，不能通过清除硬链接移除".into());
    }
    let ref_name = primary_path
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| "主模型路径无效".to_string())?;
    let parent = primary_path
        .parent()
        .ok_or_else(|| "无法解析主模型所在目录".to_string())?;
    let (target_filename, total_parts) = build_split_part_filename(ref_name, part_index)
        .ok_or_else(|| format!("无法按分卷规范定位第 {part_index} 卷目标文件名（参考：{ref_name}）"))?;
    if part_index > total_parts {
        return Err(format!("分卷序号超出范围：{part_index} / {total_parts}"));
    }
    let target_path = parent.join(&target_filename);
    if !target_path.is_file() {
        return Err(format!("第 {part_index} 卷文件不存在：{target_filename}"));
    }
    // 安全防线：仅允许移除真正的硬链接入口（引用计数 >= 2），绝不误删磁盘上的唯一独立文件
    if file_hardlink_count(&target_path).unwrap_or(1) < 2 {
        return Err(format!(
            "第 {part_index} 卷（{target_filename}）是独立文件而非硬链接，为避免误删唯一数据已拦截"
        ));
    }
    fs::remove_file(&target_path).map_err(|err| {
        format!("清除第 {part_index} 卷硬链接失败（可能被其他程序占用）：{err}")
    })?;
    let group = find_split_group_impl(primary_path);
    Ok(UnlinkSplitShardResult {
        removed_file: target_filename,
        group,
    })
}

/// 清除通过硬链接创建的分卷入口（仅解链 nNumberOfLinks >= 2 的硬链接，保留原始共享文件）
#[tauri::command]
pub(crate) async fn unlink_split_shard(
    state: State<'_, ProcessState>,
    model_id: Option<String>,
    primary_path: String,
    part_index: u32,
) -> Result<UnlinkSplitShardResult, String> {
    if let Some(mid) = model_id.as_deref() {
        if let Ok(guard) = state.0.lock() {
            if let Some(proc) = guard.as_ref() {
                if proc.status.model_id.as_deref() == Some(mid) {
                    return Err("目标模型正在运行中，请先停止服务后再清除硬链接分卷".into());
                }
            }
        }
    }
    tauri::async_runtime::spawn_blocking(move || {
        unlink_split_shard_impl(Path::new(&primary_path), part_index)
    })
    .await
    .map_err(|e| format!("清除硬链接分卷任务异常中断：{e}"))?
}

/// 挂载外置 PLE 前校验 GGUF 完整性，并与旧硬链接尾卷实现「二选一」互斥（安全解链硬链接尾卷，保留原始共享文件）
#[tauri::command]
pub(crate) async fn prepare_ple_mount(
    state: State<'_, ProcessState>,
    model_id: Option<String>,
    primary_path: String,
    ple_path: String,
) -> Result<PreparePleMountResult, String> {
    if let Some(mid) = model_id.as_deref() {
        if let Ok(guard) = state.0.lock() {
            if let Some(proc) = guard.as_ref() {
                if proc.status.model_id.as_deref() == Some(mid) {
                    return Err("目标模型正在运行中，请先停止服务后再修改外置 PLE 挂载".into());
                }
            }
        }
    }
    tauri::async_runtime::spawn_blocking(move || {
        prepare_ple_mount_impl(Path::new(&primary_path), Path::new(&ple_path))
    })
    .await
    .map_err(|e| format!("外置 PLE 挂载预处理任务异常中断：{e}"))?
}

/// 手动关联或替换分卷 GGUF 的指定分片（同盘优先零空间硬链接，跨盘在用户确认后安全复制）。
#[tauri::command]
pub(crate) async fn link_split_shard(
    state: State<'_, ProcessState>,
    model_id: Option<String>,
    primary_path: String,
    part_index: u32,
    source_path: String,
    overwrite: Option<bool>,
    allow_copy_fallback: Option<bool>,
) -> Result<LinkSplitShardResult, String> {
    if let Some(mid) = model_id.as_deref() {
        if let Ok(guard) = state.0.lock() {
            if let Some(proc) = guard.as_ref() {
                if proc.status.model_id.as_deref() == Some(mid) {
                    return Err("目标模型正在运行中，请先停止服务后再关联或替换分卷".into());
                }
            }
        }
    }

    let primary = PathBuf::from(primary_path.trim());
    let source = PathBuf::from(source_path.trim());
    let overwrite_flag = overwrite.unwrap_or(false);
    let copy_flag = allow_copy_fallback.unwrap_or(false);

    tauri::async_runtime::spawn_blocking(move || {
        link_split_shard_impl(&primary, part_index, &source, overwrite_flag, copy_flag)
    })
    .await
    .map_err(|error| format!("关联分卷任务已中断：{error}"))?
}

fn family_hint_token(name: &str) -> Option<String> {
    let lower = name.to_ascii_lowercase();
    for token in lower.split(|c: char| c == '-' || c == '_' || c == '.' || c == ' ') {
        if token.len() >= 3 && token.chars().any(|c| c.is_ascii_alphabetic()) {
            return Some(token.to_string());
        }
    }
    None
}

pub(crate) fn find_split_shard_candidates_impl(
    primary_path: &Path,
    models_dir: Option<&Path>,
    part_index: u32,
) -> Vec<SplitShardCandidate> {
    let Some(ref_name) = primary_path.file_name().and_then(|n| n.to_str()) else {
        return Vec::new();
    };
    let primary_prefix = parse_split_filename(ref_name)
        .map(|(p, _, _)| p)
        .unwrap_or_else(|| {
            ref_name
                .strip_suffix(".gguf")
                .or_else(|| ref_name.strip_suffix(".GGUF"))
                .unwrap_or(ref_name)
                .to_string()
        });
    let primary_parent = primary_path.parent();
    let target_name_lower = build_split_part_filename(ref_name, part_index)
        .map(|(n, _)| n.to_ascii_lowercase());
    let primary_key = normalize_model_path_key(primary_path);
    let target_key = primary_parent
        .zip(target_name_lower.as_deref())
        .map(|(p, n)| normalize_model_path_key(&p.join(n)));

    let mut scan_roots: Vec<(PathBuf, usize)> = Vec::new();
    if let Some(parent) = primary_parent {
        scan_roots.push((parent.to_path_buf(), 1));
        if let Some(grand) = parent.parent() {
            scan_roots.push((grand.to_path_buf(), 2));
        }
    }
    if let Some(dir) = models_dir {
        if dir.is_dir() {
            scan_roots.push((dir.to_path_buf(), 3));
        }
    }

    let mut visited_dirs: HashSet<String> = HashSet::new();
    let mut seen_files: HashSet<String> = HashSet::new();
    let mut candidates: Vec<SplitShardCandidate> = Vec::new();
    let mut scanned_entries = 0usize;
    const MAX_SCANNED_ENTRIES: usize = 2500;

    fn walk(
        dir: &Path,
        depth: usize,
        max_depth: usize,
        visited_dirs: &mut HashSet<String>,
        seen_files: &mut HashSet<String>,
        scanned_entries: &mut usize,
        out: &mut Vec<PathBuf>,
    ) {
        if depth > max_depth || *scanned_entries >= MAX_SCANNED_ENTRIES {
            return;
        }
        let dir_key = normalize_model_path_key(dir);
        if !visited_dirs.insert(dir_key) {
            return;
        }
        let Ok(entries) = fs::read_dir(dir) else {
            return;
        };
        for entry in entries.flatten() {
            if *scanned_entries >= MAX_SCANNED_ENTRIES {
                break;
            }
            *scanned_entries += 1;
            let p = entry.path();
            let Ok(ft) = entry.file_type() else {
                continue;
            };
            if ft.is_dir() {
                if let Some(name) = p.file_name().and_then(|n| n.to_str()) {
                    if name.starts_with('.') || name.eq_ignore_ascii_case("node_modules") {
                        continue;
                    }
                }
                walk(&p, depth + 1, max_depth, visited_dirs, seen_files, scanned_entries, out);
            } else if ft.is_file() {
                let is_gguf = p
                    .extension()
                    .and_then(|e| e.to_str())
                    .map(|e| e.eq_ignore_ascii_case("gguf"))
                    .unwrap_or(false);
                if is_gguf && seen_files.insert(normalize_model_path_key(&p)) {
                    out.push(p);
                }
            }
        }
    }

    let mut files = Vec::new();
    for (root, max_depth) in scan_roots {
        walk(
            &root,
            0,
            max_depth,
            &mut visited_dirs,
            &mut seen_files,
            &mut scanned_entries,
            &mut files,
        );
    }

    let primary_prefix_lower = primary_prefix.to_ascii_lowercase();
    let family_hint = family_hint_token(&primary_prefix);

    for file in files {
        let key = normalize_model_path_key(&file);
        if key == primary_key || target_key.as_deref() == Some(key.as_str()) {
            continue;
        }
        let Some(fname) = file.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        let lower = fname.to_ascii_lowercase();
        if lower.contains("mmproj") {
            continue;
        }
        let kind = if is_ngram_aux_filename(fname) {
            "ngram"
        } else if let Some((f_prefix, f_part, _)) = parse_split_filename(fname) {
            if f_part == part_index && f_prefix.to_ascii_lowercase() != primary_prefix_lower {
                "shard"
            } else {
                continue;
            }
        } else {
            continue;
        };

        let size_bytes = fs::metadata(&file).map(|m| m.len()).unwrap_or(0);
        if size_bytes < 24 {
            continue;
        }
        let folder_hint = file
            .parent()
            .and_then(|p| p.file_name())
            .and_then(|n| n.to_str())
            .unwrap_or("")
            .to_string();
        let same_drive = is_same_volume(primary_path, &file);
        candidates.push(SplitShardCandidate {
            path: file.to_string_lossy().to_string(),
            file_name: fname.to_string(),
            folder_hint,
            size_bytes,
            kind: kind.into(),
            same_drive,
        });
    }

    candidates.sort_by(|a, b| {
        let score = |item: &SplitShardCandidate| -> (u8, u8, u8) {
            let fam_match = family_hint
                .as_deref()
                .map(|tok| item.file_name.to_ascii_lowercase().contains(tok))
                .unwrap_or(false);
            (
                if fam_match { 0 } else { 1 },
                if item.kind == "ngram" { 0 } else { 1 },
                if item.same_drive { 0 } else { 1 },
            )
        };
        score(a)
            .cmp(&score(b))
            .then_with(|| a.file_name.to_ascii_lowercase().cmp(&b.file_name.to_ascii_lowercase()))
    });
    candidates.truncate(30);
    candidates
}

/// 扫描本机模型目录，发现可用于手动关联的共享 N-gram 表或同序分卷候选文件。
#[tauri::command]
pub(crate) async fn find_split_shard_candidates(
    primary_path: String,
    models_dir: Option<String>,
    part_index: u32,
) -> Vec<SplitShardCandidate> {
    let primary = PathBuf::from(primary_path.trim());
    let dir = models_dir
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);
    tauri::async_runtime::spawn_blocking(move || {
        find_split_shard_candidates_impl(&primary, dir.as_deref(), part_index)
    })
    .await
    .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_model(id: &str, path: &str, parts: Vec<String>) -> ModelAsset {
        ModelAsset {
            id: id.into(),
            name: id.into(),
            display_name: None,
            path: path.into(),
            size_bytes: 0,
            architecture: String::new(),
            quantization: String::new(),
            parameters: String::new(),
            profiles: Vec::new(),
            profile_ids: Vec::new(),
            default_profile_id: None,
            accent: "violet".into(),
            tags: Vec::new(),
            metadata_source: None,
            ple_path: None,
            split_info: if parts.is_empty() {
                None
            } else {
                Some(ModelSplitInfo {
                    total: parts.len() as u32,
                    found: parts.len() as u32,
                    parts,
                    missing_parts: Vec::new(),
                })
            },
        }
    }

    fn empty_config(models: Vec<ModelAsset>) -> AppConfig {
        AppConfig {
            server_path: String::new(),
            active_engine_id: None,
            engines: Vec::new(),
            models,
            profiles: Vec::new(),
            theme: None,
            custom_tags: Vec::new(),
            language: None,
            perf_monitor_enabled: None,
            gpu_monitor_enabled: None,
            monitor_cpu_enabled: None,
            monitor_memory_enabled: None,
            gpu_temp_enabled: None,
            vram_monitor_enabled: None,
            power_monitor_enabled: None,
            perf_item_order: None,
            perf_item_styles: None,
            perf_presets: Vec::new(),
            explore_sidebar_collapsed: None,
            hf_token: None,
            hf_token_user: None,
            preferred_model_id: None,
            preferred_profile_id: None,
            network: None,
            llamacpp_dir: None,
            models_dir: None,
            download_threads: None,
            auto_update_enabled: None,
            minimize_to_tray_on_close: None,
            llama_backend: None,
            llama_cuda_version: None,
            llama_release_channel: None,
            shortcuts: None,
            ninfer_converter_repo: None,
            ninfer_converter_dir: None,
            lab_enabled: Some(true),
            sidebar_nav_order: None,
            sidebar_hidden_pages: None,
            ninfer_convert_history: Vec::new(),
            dynamic_load_enabled: false,
            dynamic_load_port: default_dynamic_load_port(),
            dynamic_load_host: default_dynamic_load_host(),
            dynamic_load_mode: default_dynamic_load_mode(),
            dynamic_load_api_key: None,
            dynamic_load_list_presets: default_dynamic_load_list_presets(),
        }
    }

    #[test]
    fn collect_delete_targets_includes_splits_and_ninfer_companions_and_guards_shared() {
        let dir = std::env::temp_dir().join(format!("cookllm-del-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let part1 = dir.join("m-00001-of-00002.gguf");
        let part2 = dir.join("m-00002-of-00002.gguf");
        let shared = dir.join("shared.gguf");
        let ninfer = dir.join("out.ninfer");
        let ninfer_part = dir.join("out.ninfer.part-0001");
        let ninfer_meta = dir.join("out.ninfer.conversion.json");
        let other = dir.join("readme.txt");
        for f in [&part1, &part2, &shared, &ninfer, &ninfer_part, &ninfer_meta, &other] {
            fs::write(f, b"x").unwrap();
        }

        let m_split = sample_model(
            "m1",
            &part1.to_string_lossy(),
            vec![part1.to_string_lossy().into(), part2.to_string_lossy().into()],
        );
        let m_ninfer = sample_model("m2", &ninfer.to_string_lossy(), Vec::new());
        let m_dup_shared = sample_model("m3", &shared.to_string_lossy(), Vec::new());
        let m_keep_shared = sample_model("m4", &shared.to_string_lossy(), Vec::new());
        let m_non_model = sample_model("m5", &other.to_string_lossy(), Vec::new());

        let cfg = empty_config(vec![m_split, m_ninfer, m_dup_shared, m_keep_shared, m_non_model]);
        let targets = collect_registered_model_delete_targets(
            &cfg,
            &["m1".into(), "m2".into(), "m3".into(), "m5".into()],
        );
        let keys: HashSet<String> = targets.iter().map(|p| normalize_model_path_key(p)).collect();

        assert!(keys.contains(&normalize_model_path_key(&part1)));
        assert!(keys.contains(&normalize_model_path_key(&part2)));
        assert!(keys.contains(&normalize_model_path_key(&ninfer)));
        assert!(keys.contains(&normalize_model_path_key(&ninfer_part)));
        assert!(keys.contains(&normalize_model_path_key(&ninfer_meta)));
        assert!(!keys.contains(&normalize_model_path_key(&shared)), "kept model path must be protected");
        assert!(!keys.contains(&normalize_model_path_key(&other)), "non-model extension must be rejected");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn build_split_part_filename_preserves_format_and_bounds() {
        assert_eq!(
            build_split_part_filename("Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf", 2),
            Some(("Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00002-of-00002.gguf".into(), 2))
        );
        assert_eq!(
            build_split_part_filename("model_01_of_03.GGUF", 3),
            Some(("model_03_of_03.GGUF".into(), 3))
        );
        assert_eq!(build_split_part_filename("model-00001-of-00002.gguf", 0), None);
        assert_eq!(build_split_part_filename("model-00001-of-00002.gguf", 3), None);
        assert_eq!(build_split_part_filename("plain-model.gguf", 2), None);
    }

    #[test]
    fn is_ngram_aux_filename_distinguishes_ngram_and_regular_models() {
        assert!(is_ngram_aux_filename("Qwen4-35B-A3B-ngram-BF16.gguf"));
        assert!(is_ngram_aux_filename("Qwen4-35B-A3B-engram-Q8_0.gguf"));
        assert!(is_ngram_aux_filename("ngram.gguf"));
        assert!(!is_ngram_aux_filename("Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf"));
        assert!(!is_ngram_aux_filename("Qwen4-35B-A3B-ngram-00002-of-00002.gguf"));
        assert!(!is_ngram_aux_filename("mmproj-Qwen4-35B-A3B-BF16.gguf"));
    }

    fn minimal_valid_gguf_bytes() -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes()); // version 3
        buf.extend_from_slice(&0u64.to_le_bytes()); // tensor_count = 0
        buf.extend_from_slice(&0u64.to_le_bytes()); // kv_count = 0
        // GGUF 默认按 32 字节对齐数据区起点，最小完整文件至少 32 字节
        buf.resize(32, 0);
        buf
    }

    #[test]
    fn link_split_shard_creates_hardlink_and_discovers_candidates() {
        let root = std::env::temp_dir().join(format!("cookllm-link-shard-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let dir_a = root.join("ISTA-DASLab");
        let dir_b = root.join("Unsloth");
        fs::create_dir_all(&dir_a).unwrap();
        fs::create_dir_all(&dir_b).unwrap();

        let valid = minimal_valid_gguf_bytes();
        let part1 = dir_a.join("Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf");
        let ngram = dir_a.join("Qwen4-35B-A3B-ngram-BF16.gguf");
        let other_part2 = dir_b.join("Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf");
        let mmproj = dir_a.join("mmproj-Qwen4-35B-A3B-BF16.gguf");
        for p in [&part1, &ngram, &other_part2, &mmproj] {
            fs::write(p, &valid).unwrap();
        }

        // 候选扫描应识别 ngram 与另一模型的 00002，排除 mmproj 与主分卷自身
        let cands = find_split_shard_candidates_impl(&part1, Some(&root), 2);
        assert_eq!(cands.len(), 2);
        assert_eq!(cands[0].kind, "ngram");
        assert_eq!(cands[1].kind, "shard");

        // 关联 ngram 为第 2 卷（硬链接）
        let res = link_split_shard_impl(&part1, 2, &ngram, false, false).unwrap();
        assert_eq!(res.mode, "hardlink");
        let group = res.group.expect("split group expected");
        assert_eq!(group.found, 2);
        assert!(group.missing_parts.is_empty());

        // 未允许覆盖时二次替换应报错；允许覆盖时替换为 other_part2
        assert!(link_split_shard_impl(&part1, 2, &other_part2, false, false).is_err());
        let replaced = link_split_shard_impl(&part1, 2, &other_part2, true, false).unwrap();
        assert_eq!(replaced.mode, "hardlink");

        // 删除目标硬链接后，原始共享文件必须完好无损
        fs::remove_file(&replaced.target_path).unwrap();
        assert!(other_part2.is_file());
        assert!(ngram.is_file());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn prepare_ple_mount_unlinks_hardlinked_trailing_shard_and_keeps_standalone() {
        let root = std::env::temp_dir().join(format!("cookllm-ple-excl-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let model_dir = root.join("Qwen4");
        let ngram_dir = model_dir.join("ngram");
        fs::create_dir_all(&ngram_dir).unwrap();

        let valid = minimal_valid_gguf_bytes();
        let part1 = model_dir.join("Qwen4-IQ3_S-00001-of-00002.gguf");
        let ngram_bf16 = ngram_dir.join("Qwen4-ngram-BF16.gguf");
        let ngram_q8 = ngram_dir.join("Qwen4-ngram-Q8_0.gguf");
        fs::write(&part1, &valid).unwrap();
        fs::write(&ngram_bf16, &valid).unwrap();
        fs::write(&ngram_q8, &valid).unwrap();

        // 先通过硬链接关联第 2 卷
        let linked = link_split_shard_impl(&part1, 2, &ngram_bf16, false, false).unwrap();
        assert_eq!(linked.mode, "hardlink");
        let part2 = model_dir.join("Qwen4-IQ3_S-00002-of-00002.gguf");
        assert!(part2.is_file());

        // 切换为参数挂载 PLE：应自动解链硬链接第 2 卷，且原 ngram 文件保持完好，总体积应计入外置 PLE
        let prep = prepare_ple_mount_impl(&part1, &ngram_q8).unwrap();
        assert_eq!(prep.removed_hardlink.as_deref(), Some("Qwen4-IQ3_S-00002-of-00002.gguf"));
        assert!(!prep.has_standalone_trailing_shard);
        assert_eq!(prep.ple_size_bytes, valid.len() as u64);
        assert_eq!(prep.group.as_ref().map(|g| g.total_bytes), Some(valid.len() as u64 * 2));
        assert!(!part2.exists());
        assert!(ngram_bf16.is_file());
        assert!(ngram_q8.is_file());

        // 若第 2 卷为独立文件（非硬链接），不应自动删除
        fs::write(&part2, &valid).unwrap();
        let prep_standalone = prepare_ple_mount_impl(&part1, &ngram_q8).unwrap();
        assert!(prep_standalone.removed_hardlink.is_none());
        assert!(prep_standalone.has_standalone_trailing_shard);
        assert!(part2.is_file());

        // 手动清除硬链接接口：独立文件应被安全拦截；第 1 卷应被拦截；真正硬链接应成功清除且保留原文件
        assert!(unlink_split_shard_impl(&part1, 1).is_err());
        assert!(unlink_split_shard_impl(&part1, 2).is_err());
        assert!(part2.is_file());

        let relinked = link_split_shard_impl(&part1, 2, &ngram_bf16, true, false).unwrap();
        assert_eq!(relinked.mode, "hardlink");
        let unlinked = unlink_split_shard_impl(&part1, 2).unwrap();
        assert_eq!(unlinked.removed_file, "Qwen4-IQ3_S-00002-of-00002.gguf");
        assert!(!part2.exists());
        assert!(ngram_bf16.is_file());

        let _ = fs::remove_dir_all(&root);
    }
}
