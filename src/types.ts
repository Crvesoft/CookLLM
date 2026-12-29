export type Page = "models" | "explore" | "playground" | "profiles" | "lab" | "settings" | "logs";

/** 界面主题 */
export type Theme = "dark" | "light";

/** 引擎架构类型：llamacpp | ninfer | ninfer_kvmem | polystrata | polystrata_kvmem | basalt */
export type EngineType = "llamacpp" | "ninfer" | "ninfer_kvmem" | "polystrata" | "polystrata_kvmem" | "basalt";

/** 引擎计算后端 */
export type LlamaBackend = "cuda" | "hip" | "vulkan" | "cpu";

/** llama.cpp 更新通道：nightly（最新构建版 bXXXX）| stable（官方正式版 vX.Y.Z） */
export type LlamaReleaseChannel = "nightly" | "stable";

/** 网络代理模式 */
export type ProxyMode = "system" | "manual" | "direct";

/** 各页面的日志显示方式：dock=参与页面布局的底部 Dock（除日志页外所有页面），page=整页视图 */
export type LogMode = "dock" | "page";

export const PAGE_LOG_MODE: Record<Page, LogMode> = {
  models: "dock", // 模型仓库：Dock 日志（与会话页统一）
  profiles: "dock", // 运行预设：Dock 日志（与会话页统一）
  explore: "dock", // 社区探索：Dock 日志（与会话页统一）

  playground: "dock", // 会话：Dock 日志（收起为底部状态栏，展开后 WebUI 自适应缩小）
  logs: "page", // 左菜单"日志"页：整页全屏视图，保持默认全屏显示
  lab: "dock", // 实验室：Dock 日志（与会话页统一）
  settings: "dock", // 设置：Dock 日志（与会话页统一）
};

export interface ModelAsset {
  id: string;
  name: string;
  /** 自定义显示名；为空则回退到 name */
  displayName?: string;
  path: string;
  sizeBytes: number;
  architecture: string;
  quantization: string;
  parameters: string;
  /** 该模型专属的运行预设，互不共享 */
  profiles: Profile[];
  /** 默认启动预设 id（该模型启动时自动选中） */
  defaultProfileId?: string;
  accent: "violet" | "cyan" | "amber" | "rose";
  /** 自定义标签（如角色扮演、代码、未知量化补录等） */
  tags?: string[];
  /** 架构/参数量/量化来自 GGUF / NINFER / BASALT 文件头，而非文件名猜测 */
  metadataSource?: "gguf" | "ninfer" | "basalt" | "filename";
  /** 分卷 GGUF 信息（单文件时为 undefined） */
  splitInfo?: ModelSplitInfo;
  /** 外置 PLE / N-gram 共享嵌入表路径（非空时启动 llama.cpp 传递 --ple，PolyStrata 传递 --ple-gguf；零硬链接可一键切换精度） */
  plePath?: string;
}

export interface ModelSplitInfo {
  /** 总分卷数，如 5 */
  total: number;
  /** 已发现分卷数，如 5 */
  found: number;
  /** 所有已识别分卷的文件路径（按分卷序号升序排列） */
  parts: string[];
  /** 缺失的分卷编号列表（1-based），如空表示分卷完整 */
  missingParts?: number[];
}

export interface Profile {
  id: string;
  name: string;
  description: string;
  host: string;
  port: number;
  gpuLayers: number;
  contextSize: number;
  threads: number;
  parallel: number;
  batchSize: number;
  ubatchSize: number;
  flashAttention: boolean;
  ncmoeLayers: number;
  mtp: boolean;
  mtpDraftPath?: string;
  specDraftNMax: number;
  /** 投机采样模式（none 关闭，mtp 内置 MTP，dmtp Qwen4 DMTP，dflash DFlash/DFlash2 并行草稿，draft 传统外置草稿/外部 MTP 模型） */
  specType?: "none" | "mtp" | "dmtp" | "dflash" | "draft";
  cacheTypeK: string;
  cacheTypeV: string;
  jinja: boolean;
  reasoning: string;
  reasoningEffort: string;
  /** 思考 Token 预算（-1 为不限制，0 立即结束，>0 具体上限，对应 --reasoning-budget） */
  reasoningBudget?: number;
  loadMode: string;
  temperature: number;
  topP: number;
  minP: number;
  extraArgs: string;
  /** 访问 API Key（留空则不开启鉴权，传递给 --api-key） */
  apiKey?: string;
  /** 该预设挂载的图像识别视觉模型（mmproj）路径；非空时以 --mmproj 附加启动 */
  mmprojPath?: string;
  /** 是否禁止将视觉多模态模型卸载到显存，强制纯系统内存运行（--no-mmproj-offload） */
  noMmprojOffload?: boolean;
  /** 该预设关联的 llama.cpp / ninfer 引擎分支 ID；未指定或为空则跟随全局默认引擎 */
  engineId?: string;

  /** ninfer / ninfer-kvmem 专属：KV 缓存量化格式（bf16 / int8 / fp8 / rk8v4 / rk4v4 / rk4v4-e8 / rk2v4-e8 / nvfp4 / k8v4） */
  kvDtype?: string;
  /** ninfer 专属：预填充分块 Token 数（128 的倍数，如 256 / 512） */
  prefillChunk?: number;
  /** ninfer 专属：快速预热内核开关（--fast-prefill-kernel） */
  fastPrefillKernel?: boolean;
  /** ninfer 专属：显存分配策略（strict / mixed / default） */
  cudaMemoryPolicy?: string;
  /** ninfer 专属：CUDA 显卡序号（--device N） */
  deviceIndex?: number;
  /** ninfer 专属：硬件调优 Profile（off / auto / calibrate） */
  deviceProfile?: string;
  /** ninfer 专属：自定义 Jinja 对话模板路径（--chat-template FILE） */
  chatTemplatePath?: string;
  /** ninfer 专属：硬件路线 profile 配置文件路径（--device-profile-path FILE） */
  deviceProfilePath?: string;
  /** ninfer 专属：自适应 MTP 投机采样开关 */
  specMtp?: boolean;
  /** ninfer 专属：投机加速算法（mtp 原生 MTP，dflash2 DFlash 2，dflash DFlash） */
  ninferSpecType?: "mtp" | "dflash" | "dflash2";
  /** ninfer 专属：MTP 草稿 Token 步数（--draft-tokens N） */
  draftTokens?: number;
  /** ninfer 专属：自适应草稿衰减（--adaptive-mtp） */
  adaptiveMtp?: boolean;
  /** ninfer 专属：N-gram 匹配步数（--ngram-draft-tokens N） */
  ngramDraftTokens?: number;
  /** 单 ninfer 专属：系统内存借用大小（--host-cache-mib MiB） */
  hostCacheMib?: number;
  /** 单 ninfer 专属：KV 缓存总上限（--kv-capacity tokens） */
  kvCapacity?: number;
  /** ninfer-kvmem 专属：GPU 历史 KV 预算（--kvmem-budget tokens） */
  kvmemBudget?: number;
  /** ninfer-kvmem 专属：GPU 生成预留显存（--kvmem-gen-reserve tokens） */
  kvmemGenReserve?: number;
  /** ninfer-kvmem 专属：主机内存预算配额（--kvmem-host-mib MiB） */
  kvmemHostMib?: number;
  /** ninfer-kvmem / polystrata-kvmem 专属：历史会话保持数量（--kvmem-sessions / --retained-sessions 1..16） */
  kvmemSessions?: number;
  /** KVMem 专属：固定保留开头前缀 Token 数（--sink；留空或 0 为自动对称保留，PolyStrata 质量档推荐 8192） */
  kvmemSinkTokens?: number;
  /** KVMem PolyStrata v0.20.poly2+ 专属：固定保留尾部最近 Token 数（--recent；留空或 0 为自动，质量档推荐 8192） */
  kvmemRecentTokens?: number;
  /** KVMem PolyStrata v0.20.poly2+ 专属：保留历史会话的最小完整 Token 门槛（--cache-min-tokens；0 关闭，质量档推荐 2048） */
  kvmemCacheMinTokens?: number;
  /** KVMem PolyStrata v0.20.poly2+ 专属：Qwen4 DMTP 权重目录路径，或 "auto" 同级目录自动发现并回退 MTP-3（--dmtp-dir） */
  dmtpDir?: string;
  /** KVMem PolyStrata v0.20.poly2+ 专属：DMTP 权重格式（--dmtp-weights：auto | nvfp4 | q8 | bf16） */
  dmtpWeights?: "auto" | "nvfp4" | "q8" | "bf16";
  /** KVMem PolyStrata v0.20.poly2+ 专属：DMTP 第 4 层全注意力窗口上限（--dmtp-full-window：auto 或非负整数） */
  dmtpFullWindow?: string;
  /** KVMem PolyStrata v0.20.poly2+ 专属：共享 2-bit 短表草稿筛选（--draft-screen，+160 MiB 显存） */
  draftScreen?: boolean;
  /** KVMem PolyStrata v0.20.poly2+ 专属：非贪婪采样精确 Leviathan 拒绝采样（--leviathan） */
  leviathan?: boolean;
  /** KVMem PolyStrata v0.20.poly2+ 专属：回复停在 <think> 内未输出正文时自动闭合思考并续写（--reasoning-close-retry，默认开启） */
  reasoningCloseRetry?: boolean;
  /** KVMem PolyStrata v0.20.poly2+ 专属：GPU Overlay / CPU 视觉编码器空闲自动卸载秒数（--vision-idle-s，默认 120） */
  visionIdleSeconds?: number;
  /** ninfer 专属：默认输出 Token 上限（--default-max-tokens；0 = 不限制生成到上下文耗尽，未设置按引擎默认 8192） */
  defaultMaxTokens?: number;
  /** top-k 采样（--top-k；NInfer 0..20，llama.cpp 0 = 关闭） */
  topK?: number;
  /** 采样随机种子（--seed；-1 表示每次随机） */
  seed?: number;
  /** ninfer 专属：CUDA Graph 驱动状态预留显存（--cuda-graph-allowance-mib MiB） */
  cudaGraphAllowanceMib?: number;
  /** ninfer 专属：启用图片与视频输入（--vision） */
  vision?: boolean;
  /** ninfer 专属：快捷开启 CPU 视觉（--vision-cpu） */
  visionCpu?: boolean;
  /** ninfer 专属：视觉组件放置位置（--vision-residency，如 resident / overlay） */
  visionResidency?: string;
  /** ninfer 专属：每项媒体的视觉 token 上限（--vision-max-merged N，默认 16384；CPU 视觉建议 256） */
  visionMaxMerged?: number;
  /** ninfer 专属：已处理媒体缓存 MiB（--media-cache-mib MiB，默认 1024） */
  mediaCacheMib?: number;
  /** ninfer 专属：活跃媒体总预算 MiB（--media-live-mib MiB，默认 2048） */
  mediaLiveMib?: number;
  /** ninfer 专属：媒体预处理线程数（--media-preprocess-threads N，默认 0 自动） */
  mediaPreprocessThreads?: number;
  /** ninfer 专属：GDN 循环状态采用 FP16（--gdn-state-fp16），减半宿主状态镜像显存并减少 Decode 内存带宽 */
  gdnStateFp16?: boolean;
  /** ninfer 专属：混合前缀缓存优化（--use-alt-prefix-caching） */
  useAltPrefixCaching?: boolean;
  /** ninfer 专属：GPU 状态快照槽位（--device-snapshot-slots N，未填写时按并发数与缓存情况自动分配） */
  deviceSnapshotSlots?: number;
  /** ninfer 专属：保留历史思考（--preserve-thinking），在后续多轮对话中保留助手的思考过程 */
  preserveThinking?: boolean;
  /** PolyStrata 专属：显存安全预留 MiB（--vram-reserve-mib；原版默认 768，KVMem 版默认 256） */
  vramReserveMib?: number;
  /** PolyStrata 专属：内存专家池上限 MiB（--ram-experts-mib；-1 关闭以保速度，-2 自动，>0 指定 MiB） */
  ramExpertsMib?: number;
  /** 原版 PolyStrata 专属：专家热度剖析文件路径（--expert-profile FILE，可选） */
  expertProfilePath?: string;
  /** 原版 PolyStrata 专属：显存专家路由偏置（--cache-bias F，默认 0 关闭） */
  polyCacheBias?: number;
  /** 原版 PolyStrata 专属：CPU 尾部专家跳过阈值（--tail-skip N，默认 0 关闭） */
  polyTailSkip?: number;
  /** 原版 PolyStrata 专属：异步延迟计算秩（--defer-rank N，-1 关闭，>=0 开启） */
  polyDeferRank?: number;
  /** 原版 PolyStrata 专属：长历史 KV 卸载模式（off 全放显存 | resident 流式 --kv-resident | basinkv 稀疏 --basinkv） */
  polyKvOffload?: "off" | "resident" | "basinkv";
  /** 原版 PolyStrata 专属：显存常驻 KV Token 数（resident 对应 --kv-resident；basinkv 对应 --basinkv-resident） */
  polyKvResident?: number;
  /** 原版 PolyStrata v0.2.20-poly.12+ 专属：精选草稿词表预设或文件路径（--draft-vocab-file：auto / cjk / en / latin / fr / cyrillic / arabic / 自定义路径） */
  polyDraftVocab?: string;
  /** 原版 PolyStrata v0.2.20-poly.12+ 专属：4-bit Q4_0 草稿 LM Head（--draft-head-q4，CUDA/HIP，省 31%~47% 草稿头显存） */
  polyDraftHeadQ4?: boolean;
  /** Basalt 专属：草稿器选择（auto 自动 | dflash2 | mtp | dmtp | off 关闭） */
  basaltDrafter?: "auto" | "dflash2" | "mtp" | "dmtp" | "off";
  /** Basalt 专属：投机验证窗口大小（--spec N；缺省跟随模型默认） */
  basaltSpec?: number;
  /** Basalt 专属：视觉模式（dynamic 动态按需加载 | off 关闭 | cpu CPU 驻留；旧版 gpu 选项已下线） */
  basaltVision?: "dynamic" | "off" | "cpu";
  /** Basalt 专属：多轮视觉对话缓存图像嵌入（--media-cache，配合 --vision dynamic；默认 true） */
  basaltMediaCache?: boolean;
  /** Basalt 专属：思考块最大围栏代码块数（--thinking-max-codeblocks N；0/缺省关闭） */
  basaltThinkingMaxCodeblocks?: number;
  /** Basalt 专属：PLE n-gram 表读取模式（auto 引擎默认 | direct SSD 按需 | ram 整表常驻内存） */
  basaltPleIo?: "auto" | "direct" | "ram";
  /** Basalt 专属：内存专家池上限 GiB（--resident-budget-gib N；留空或 0 由引擎自动规划） */
  basaltResidentBudgetGib?: number;
  /** Basalt 专属：CPU 专家计算工作线程数（--pool-workers N；留空或 0 由引擎按物理核自动决定） */
  basaltPoolWorkers?: number;
  /** Basalt 专属：PLE n-gram 内存行缓存条数（--ple-row-cache N；留空或 0 不传参，交给引擎默认 1048576） */
  basaltPleRowCache?: number;
  /** Basalt 专属：显存常驻 KV Token 数（--kv-resident N；0 = 弹性池，推荐 >= 20480 如 49152 静态锁死长上下文防 WDDM 断流） */
  basaltKvResident?: number;
  /** Basalt 专属：自动收缩超出剩余上下文的 max_tokens 防止报 400（--fit-max-tokens；默认 true） */
  basaltFitMaxTokens?: boolean;
  /** Basalt 专属：显式开启锁页内存专家池（--resident-experts；关闭/缺省时不传参，交给引擎默认策略） */
  basaltResidentExperts?: boolean;
}

/** 托管的 llama.cpp / ninfer 引擎分支版本 */
export interface LlamaEngine {
  id: string;
  name: string;
  path: string;
  backend?: LlamaBackend | string;
  cudaVersion?: string;
  version?: string;
  createdAt?: number;
  /** 引擎架构类型：llamacpp | ninfer | ninfer_kvmem */
  engineType?: EngineType;
}

/** 引擎更新检测结果快照（按引擎分支 ID 缓存，关闭重开引擎管理中心后仍保留） */
export interface EngineUpdateInfo {
  tag: string;
  displayTag?: string;
  buildTag?: string | null;
  channel?: LlamaReleaseChannel;
  localVersion?: string;
  sizeBytes?: number;
  hasUpdate: boolean;
  upToDate: boolean;
  matchBackend?: string;
  matchHipFamily?: string;
  hipFamilies?: string[];
  error?: string;
}

export interface AppConfig {
  serverPath: string;
  /** 当前激活的默认 llama.cpp / ninfer 引擎分支 ID */
  activeEngineId?: string;
  /** 已登记的 llama.cpp / ninfer 引擎分支列表 */
  engines?: LlamaEngine[];
  models: ModelAsset[];
  /** 旧版全局预设池，仅兼容旧配置读取；新配置预设已归入每个模型的 ModelAsset.profiles */
  profiles?: Profile[];
  theme?: Theme;
  /** 全局标签库池（用户自定义维护的标签列表） */
  customTags?: string[];
  /** 界面语言：zh（默认）/ en，设置页可切换并持久化 */
  language?: "zh" | "en";
  /** 性能监测总开关（默认开启） */
  perfMonitorEnabled?: boolean;
  /** GPU 负载监测（默认开启） */
  gpuMonitorEnabled?: boolean;
  /** 显存占用监测（默认开启；旧配置缺省时跟随 GPU 开关） */
  vramMonitorEnabled?: boolean;
  /** 显卡功耗监测（默认开启；旧配置缺省时跟随 GPU 开关） */
  powerMonitorEnabled?: boolean;
  /** CPU 使用率监测（默认开启） */
  monitorCpuEnabled?: boolean;
  /** 系统内存监测（默认开启） */
  monitorMemoryEnabled?: boolean;
  /** 显卡温度实时读数（默认开启） */
  gpuTempEnabled?: boolean;
  /** 性能卡片的指标顺序（用户自定义） */
  perfItemOrder?: PerfItemId[];
  /** 性能卡片每项的展示样式（用户自定义） */
  perfItemStyles?: Partial<Record<PerfItemId, PerfItemStyle>>;
  /** 性能卡片自定义预设（名称、顺序与每项展示样式） */
  perfPresets?: PerfPreset[];
  /** 社区探索「筛选」侧边栏是否折叠（默认展开） */
  exploreSidebarCollapsed?: boolean;
  /** Hugging Face 授权 Token（门禁模型下载必需；明文保存在本地配置文件中） */
  hfToken?: string;
  /** 最近一次 whoami 验证通过的用户名（设置页展示「已绑定」状态用） */
  hfTokenUser?: string;
  preferredModelId?: string;
  preferredProfileId?: string;
  /** 网络与代理配置（跟随系统 / 手动 HTTP/SOCKS5 代理 / GitHub 反代镜像） */
  network?: {
    proxyMode: ProxyMode;
    proxyUrl?: string;
  };
  /** 自定义 llama.cpp 安装目录（缺省为应用数据目录下的 llamacpp） */
  llamacppDir?: string;
  /** 模型存储根目录（社区下载 / 自动扫描，缺省为应用数据目录下的 models） */
  modelsDir?: string;
  /** 社区下载分段并行线程数：缺省自动（按文件大小分 2~8 段）；1 = 单流不分段；n≥2 = 固定段数 */
  downloadThreads?: number;
  /** 自动检测应用更新（启动后每 30 分钟，默认开启） */
  autoUpdateEnabled?: boolean;
  /** 关闭主窗口时是否最小化到托盘（默认开启） */
  minimizeToTrayOnClose?: boolean;
  /** llama.cpp 选定的硬件加速后端（cuda / vulkan / cpu） */
  llamaBackend?: LlamaBackend;
  /** llama.cpp 选定的 CUDA 版本偏好（如 "13"、"13.4"、"12" 等） */
  llamaCudaVersion?: string;
  /** llama.cpp 更新通道（nightly 最新构建版 / stable 官方正式版，缺省 nightly） */
  llamaReleaseChannel?: LlamaReleaseChannel;
  /** 全局快捷键自定义配置 */
  shortcuts?: ShortcutsConfig;
  /** NInfer 转换器独立整合包 GitHub 仓库（owner/repo） */
  ninferConverterRepo?: string;
  /** 自定义本地 NInfer 转换器目录；缺省为应用数据目录下的 ninfer_converter */
  ninferConverterDir?: string;
  /** 是否开启实验室功能与左侧「实验室」菜单（默认开启） */
  labEnabled?: boolean;
  /** 左侧菜单栏自定义顺序（支持含 settings 在内的全部菜单项拖动排序） */
  sidebarNavOrder?: Page[];
  /** 左侧菜单栏已隐藏项（仅 explore / playground / logs / lab 允许隐藏；lab 仍以 labEnabled 为准） */
  sidebarHiddenPages?: Page[];
  /** NInfer 模型转换历史记录（按时间倒序保留最近记录） */
  ninferConvertHistory?: NinferConvertHistoryItem[];
  /** 动态换载：按 API 请求中的 model 自动切换模型与引擎（默认关闭，独立端口） */
  dynamicLoadEnabled?: boolean;
  /** 动态换载常驻监听端口（默认 9930，预设端口保持不变） */
  dynamicLoadPort?: number;
  /** 动态换载监听地址：127.0.0.1（默认）或 0.0.0.0（局域网） */
  dynamicLoadHost?: "127.0.0.1" | "0.0.0.0";
  /** 动态换载切换策略：wait（等待就绪后转发）/ reject（立即返回 503） */
  dynamicLoadMode?: "wait" | "reject";
  /** 动态换载统一 API Key（可选；留空则路由不要求客户端鉴权） */
  dynamicLoadApiKey?: string;
  /** 动态换载：模型列表是否列出各预设别名（模型@预设名），默认开启 */
  dynamicLoadListPresets?: boolean;
}

export interface DynamicLoadStatus {
  enabled: boolean;
  port: number;
  host: string;
  running: boolean;
}

export type ShortcutActionKey = "toggleWindow" | "startServer" | "stopServer" | "switchEngine";

export interface ShortcutsConfig {
  /** 全局快捷键总开关（默认关闭） */
  enabled?: boolean;
  /** 后台打开主界面快捷键，如 "Alt+Shift+C" */
  toggleWindow?: string;
  /** 开启服务快捷键，如 "Alt+Shift+S" */
  startServer?: string;
  /** 关闭服务快捷键，如 "Alt+Shift+X" */
  stopServer?: string;
  /** 切换引擎快捷键，如 "Alt+Shift+E" */
  switchEngine?: string;
}

export interface ServerStatus {
  running: boolean;
  pid?: number;
  port?: number;
  modelId?: string;
  modelName?: string;
  profileId?: string;
  profileName?: string;
  startedAt?: number;
  /** 启动当前服务所用的引擎分支名称 */
  engineName?: string;
  /** 启动当前服务所用的引擎计算后端 */
  engineBackend?: string;
  /** 启动当前服务所用的引擎架构类型 */
  engineType?: EngineType;
  /** 启用 API Key 时的本机 WebUI 代理端口（内置 WebUI / 指标请求经由该端口自动鉴权） */
  webuiPort?: number;
}

/** GPU 实时指标（nvidia-smi 轮询，单位 MiB / % / W）；无 NVIDIA 驱动或字段不支持时为 null/缺省 */
export interface GpuStats {
  memoryUsedMb?: number;
  memoryTotalMb?: number;
  utilPercent?: number;
  powerWatts?: number;
  /** 显卡温度（°C）；驱动不支持时为空 */
  temperatureC?: number;
  /** 功耗上限（W），用于功耗进度条 / 曲线归一化 */
  powerLimitWatts?: number;
}

/** 性能监测快照：未启用的指标为 null，前端据此不渲染对应磁贴 */
export interface PerformanceStats {
  gpu: GpuStats | null;
  cpuPercent: number | null;
  memoryUsedMb: number | null;
  memoryTotalMb: number | null;
}

/* ------------------------------------------------------------------ */
/* 性能卡片 DIY：指标、样式与布局                                       */
/* ------------------------------------------------------------------ */

export type PerfItemId = "gpu" | "cpu" | "vram" | "memory";

/** large=整行大图 · medium=左字右图 · small=并排小图 · text=单行文字 */
export type PerfItemStyle = "large" | "medium" | "small" | "text";

/** 解析后的性能卡片配置：开关、顺序、每项样式与底栏信息 */
export interface PerfMonitorConfig {
  enabled: boolean;
  items: Record<PerfItemId, boolean>;
  order: PerfItemId[];
  styles: Record<PerfItemId, PerfItemStyle>;
  /** 底栏固定读数：功耗 / 温度是否展示 */
  env: { power: boolean; temp: boolean };
  /** 用户保存的自定义布局预设 */
  presets: PerfPreset[];
}

/** 用户保存的性能卡片布局预设（顺序 + 每项展示尺寸） */
export interface PerfPreset {
  id: string;
  name: string;
  order: PerfItemId[];
  styles: Record<PerfItemId, PerfItemStyle>;
}

/** Token 速率采样：at 供微型状态卡做"新鲜度"判定，过期即回退 Idle */
export interface TokSample {
  rate: number;
  at: number;
}

/** 单次推理的结构化性能分析指标 */
export interface InferenceMetrics {
  id: string;
  timestamp: number;
  /** 最近一次指标刷新时间 (ms)：timestamp 是轮次开始时间，活跃判定必须看这个字段 */
  updatedAt?: number | null;
  /** 实际逐字生成速率 (Decode, tokens/sec) */
  decodeTps?: number | null;
  /** 生成 Token 数量 */
  decodeTokens?: number | null;
  /** Decode 阶段开始时间 (ms)，用于生成中计算本轮累计均值 */
  decodeStartAt?: number | null;
  /** 生成阶段耗时 (ms) */
  decodeTimeMs?: number | null;
  /** 预热/首字提示词处理速率 (Prefill, tokens/sec) */
  prefillTps?: number | null;
  /** 提示词处理计算 Token 数量（实际参与 prefill 计算的 tokens） */
  prefillTokens?: number | null;
  /** 预热阶段耗时 (ms) */
  prefillTimeMs?: number | null;
  /** KV Cache 命中 Token 数量 */
  cachedTokens?: number | null;
  /** 总提示词 Token 数量（含已缓存） */
  promptTokens?: number | null;
  /** 缓存命中率 (0 ~ 100) */
  cacheHitRatio?: number | null;
  /** 首字延迟估算 (TTFT, ms) —— NInfer 口径：含排队等待 */
  ttftMs?: number | null;
  /** 排队等待耗时 (ms)，来自 NInfer done 行 queue 段或 JSONL engine_timing.queue_wait_seconds */
  queueMs?: number | null;
  /** 模型思考 tokens（NInfer JSONL result.model_thinking_tokens，含在产出内） */
  thinkingTokens?: number | null;
  /** 引擎实例 id（NInfer JSONL server_instance_id，用于引擎重启后的轮次隔离） */
  instanceId?: string | null;
  /** 请求任务 id（NInfer req#N / llama.cpp task id） */
  taskId?: string;
  /** 总耗时 (ms) */
  totalTimeMs?: number | null;
  /** MTP 草稿被接受的 token 数（NInfer mtp accepted / llama.cpp draft acceptance） */
  mtpAcceptedTokens?: number | null;
  /** MTP 草稿生成的 token 数 */
  mtpDraftTokens?: number | null;
  /** MTP 草稿接受率 (0 ~ 100) */
  mtpAcceptRatio?: number | null;
  /** 本轮投机采样后端（mtp / dflash / dflash2 / mixed），用于接受率卡片自识别算法名 */
  specBackend?: string | null;
}

/** 每秒实时吞吐采样点（分析页实时 Decode / Prefill 曲线） */
export interface RealtimeTpsSample {
  /** 采样时刻（毫秒时间戳） */
  t: number;
  /** 该秒内的 Decode 速率，空闲为 0 */
  decodeTps: number;
  /** 该秒内的 Prefill 速率，无预热为 0 */
  prefillTps: number;
}

export interface LlamaLogPayload {
  stream: "stdout" | "stderr" | "system";
  line: string;
  timestamp: number;
}

/* ---------------- 社区探索（HuggingFace） ---------------- */

export interface DiskUsage {
  path: string;
  totalBytes: number;
  freeBytes: number;
}

export type CommunitySource = "hf" | "ms";

export interface HfModel {
  id: string;
  author: string;
  name: string;
  downloads: number;
  likes: number;
  updatedAt: string;
  tags: string[];
  /** 已有 .gguf 文件总数（-1 表示未查询） */
  ggufCount: number;
  sampleQuant?: string | null;
  /** 从模型名 / 标签解析出的参数量（十亿）；无法识别时为 null */
  parametersB?: number | null;
  /** 从量化标签解析出的比特位（如 Q4_K_M → 4、IQ3_M → 3）；无法识别时为 null */
  quantBits?: number | null;
  /** 模型所属社区源（hf: HuggingFace，ms: ModelScope） */
  source?: CommunitySource;
}

export interface HfFile {
  name: string;
  sizeBytes: number;
  /** 文件最后一次提交更新的 ISO-8601 UTC 时间戳；API 未返回时为空 */
  updatedAt?: string | null;
}

export interface HfDownloadResult {
  path: string;
  sizeBytes: number;
}

export interface ModelDownloadProgress {
  /** 任务唯一标识（前端生成，取消 / 暂停按它精确命中单个任务） */
  taskId: string;
  repo: string;
  file: string;
  phase: "download" | "extract" | "install" | "done" | "paused" | "error" | string;
  percent: number;
  downloaded: number;
  total: number;
  speedBps: number;
  message: string;
}

/** 模型下载命令的结构化错误码 */
export type DownloadErrorCode =
  | "download_taken_over"
  | "download_cancelled"
  | "download_paused"
  | "hf_gated_need_token"
  | "hf_gated_no_permission"
  | "download_failed";

export interface DownloadErrorPayload {
  code: DownloadErrorCode;
  message: string;
}

/** 前端本地持久化的下载任务状态 */
export interface ActiveDownload {
  /** 任务唯一标识（新建任务即生成，取消 / 暂停 / 删除 / 恢复都按它精确命中单个任务） */
  taskId: string;
  /** 关联仓库（直链下载为 "direct-url"） */
  repo: string;
  file: string;
  sizeBytes: number;
  startedAt: number;
  status: "active" | "done" | "error" | "cancelled";
  percent?: number;
  downloaded?: number;
  total?: number;
  speedBps?: number;
  /** 完成 / 失败时的本地完整路径 */
  path?: string;
  /** 失败时的错误信息 */
  error?: string;
  /** 失败时的错误类型（用于任务卡片的闭环引导：needs-token / no-permission） */
  errorKind?: "needs-token" | "no-permission";
  /** 完成时间戳 */
  finishedAt?: number;
  /** 直链任务保留原始 URL（恢复 / 重试时重新发起） */
  url?: string;
  /** 任务所属社区源（hf: HuggingFace，ms: ModelScope） */
  source?: CommunitySource;
}

/* ---------------- GGUF → NInfer 转换 ---------------- */

export type LabFeatureId = "convert";
export type ConvertSubView = "models" | "history";
export type AuxMode = "fetch" | "auto" | "local";
export type ConvertTargetFormat = "ninfer" | "basalt";

export interface NinferConverterStatus {
  installed: boolean;
  ready: boolean;
  installDir: string;
  repo: string;
  localVersion?: string | null;
  upstreamCommit?: string | null;
  basaltCommit?: string | null;
  pythonPath?: string | null;
  supportsQwen4?: boolean;
  supportsBasalt?: boolean;
  issues: string[];
}

export interface NinferConverterRelease {
  tag: string;
  repo: string;
  releaseUrl: string;
  releaseNotes?: string | null;
  assetName?: string | null;
  assetUrl?: string | null;
  assetSize?: number | null;
  assetSha256?: string | null;
  upToDate: boolean;
}

export interface NinferConverterDownloadProgress {
  phase: "download" | "extract" | "install" | "done" | string;
  percent: number;
  downloaded: number;
  total: number;
  speedBps: number;
  message: string;
}

export interface NinferConvertInspection {
  compatible: boolean;
  blockReason?: string | null;
  warnings: string[];
  basaltCompatible?: boolean;
  basaltBlockReason?: string | null;
  basaltWarnings?: string[];
  basaltNeedsHfDir?: boolean;
  basaltBf16ProjTensors?: string[];
  architecture: string;
  parameters: string;
  hiddenSize: number;
  intermediateSize: number;
  blockCount: number;
  attentionHeads: number;
  kvHeads: number;
  headDim: number;
  keyHeads: number;
  valueHeads: number;
  vocabSize: number;
  hasMtp: boolean;
  hasChatTemplate: boolean;
  hasTokenizerKv: boolean;
  isMoe?: boolean;
  expertCount?: number;
  requiresNgram?: boolean;
  detectedNgramPath?: string | null;
  recommendedRecipe?: string | null;
  recommendedHfRepo?: string | null;
  recommendedDflash2Repo?: string | null;
  detectedDflash2Path?: string | null;
  splitInfo?: {
    prefix: string;
    total: number;
    found: number;
    primaryPath: string;
    parts: string[];
    missingParts: number[];
    totalBytes: number;
  } | null;
  unsupportedTensors: string[];
  tensorCount: number;
}

export interface NinferAuxConfigFetchResult {
  dir: string;
  repo: string;
  source: "hf" | "ms" | string;
  files: string[];
  missingRequired: string[];
}

export interface NinferConvertOptions {
  ggufPath: string;
  outputPath: string;
  instanceName?: string;
  auxDir?: string;
  autoReconstruct: boolean;
  includeMtp: boolean;
  ngramPath?: string;
  mtpPath?: string;
  visionPath?: string;
  dflash2Path?: string;
  chatTemplatePath?: string;
  proposal: boolean;
  recipe?: string;
  targetFormat?: ConvertTargetFormat;
  sectionsFromPath?: string;
  compatBf16?: boolean;
  quantizeBf16ProjQ8?: boolean;
  dsparkPath?: string;
  dflyPath?: string;
}

export interface NinferConvertProgress {
  phase: "prepare" | "convert" | "finalize" | "done" | string;
  percent: number;
  current: number;
  total: number;
  message: string;
}

export interface NinferConvertLogEvent {
  stream: "stdout" | "stderr" | string;
  line: string;
}

export interface NinferConvertResult {
  outputPath: string;
  sizeBytes: number;
  parts: string[];
}

export interface NinferConvertHistoryItem {
  id: string;
  sourcePath: string;
  sourceName: string;
  outputPath: string;
  sizeBytes?: number;
  status: "success" | "failed";
  includeMtp?: boolean;
  visionPath?: string;
  recipe?: string;
  targetFormat?: ConvertTargetFormat;
  error?: string;
  durationSec?: number;
  createdAt: number;
}

/** 支持官方更新与初始化的外部引擎类型 */
export type OfficialManagedEngineType = "basalt" | "polystrata";

/** PolyStrata 官方 AMD HIP 预编译包家族 */
export type PolyStrataHipFamily = "rdna4" | "rdna3" | "rdna2" | "rdna1" | "igpu";

export interface OfficialEngineAsset {
  fileName: string;
  url: string;
  size: number;
  backend: string;
  hipFamily: string;
  srcHash: string;
}

export interface OfficialEngineRelease {
  engineType: OfficialManagedEngineType;
  repo: string;
  tag: string;
  releaseUrl: string;
  localVersion?: string | null;
  localSrcHash?: string | null;
  localReleaseTag?: string | null;
  matchBackend: string;
  matchHipFamily: string;
  matchAsset?: OfficialEngineAsset | null;
  assets: OfficialEngineAsset[];
  hipFamilies: string[];
  upToDate: boolean;
}

export interface EngineEnvStatus {
  engineType: OfficialManagedEngineType;
  rootDir: string;
  exePath?: string | null;
  exeExists: boolean;
  venvReady: boolean;
  venvPython?: string | null;
  pythonFound: boolean;
  pythonCmd?: string | null;
  pythonVersion?: string | null;
  cudaReady: boolean;
  cudaSource?: string | null;
  hasStartHereBat: boolean;
  hasUpdateBat: boolean;
  isGitRepo: boolean;
  requirementsPath?: string | null;
  asciiPathOk: boolean;
  issues: string[];
}

export interface OfficialEngineInstallResult {
  engineType: OfficialManagedEngineType;
  rootDir: string;
  exePath: string;
  version: string;
  backend: string;
  cudaVersion?: string | null;
  hipFamily?: string | null;
  tag: string;
  needsEnvInit: boolean;
  envReason?: "missing_venv" | "requirements_changed" | string | null;
  envStatus: EngineEnvStatus;
}

export type EngineEnvInitMode =
  | "basalt_venv"
  | "polystrata_start_here"
  | "polystrata_update_bat"
  | "polystrata_venv_only";

/** 应用静默热更新状态机 */
export type AppUpdatePhase = "idle" | "available" | "downloading" | "ready" | "launching" | "error";



