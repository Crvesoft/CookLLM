import type { Profile } from "./types";
import { type EstimateTier, type EstimatorHardware, type GgufCapacity } from "./profileEstimator";

const MIB = 1024 * 1024;
const MIN_CONTEXT = 8192;
const RUNTIME_OVERHEAD_MB = 950;

const BASALT_KV_ELEMENT_BYTES: Record<string, number> = {
  fp16: 2,
  int8: 1.03125,
  fp8: 1,
  k8v5: 0.88,
  k8v4: 0.78,
  q4_0: 0.5625,
  nvfp4: 0.5625,
};

export interface BasaltTierEstimate {
  tier: EstimateTier;
  contextSize: number;
  kvDtype: string;
  maxRunning: number;
  vramReserveMib: number;
  basaltDrafter: "auto" | "dflash2" | "mtp" | "dmtp" | "off";
  basaltVision: "dynamic" | "off" | "cpu";
  basaltMediaCache: boolean;
  basaltPleIo: "auto" | "direct" | "ram";
  basaltResidentBudgetGib?: number;
  basaltPoolWorkers?: number;
  basaltPleRowCache: number;
  basaltKvResident?: number;
  basaltFitMaxTokens: boolean;
  basaltResidentExperts: boolean;
  weightsMb: number;
  /** PLE / Engram n-gram 嵌入表实际体积（MiB，无表或未知时为 0） */
  pleTableMb: number;
  kvMb: number;
  totalMb: number;
  residentPct: number;
  fullyResident: boolean;
}

function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

function alignTokens(tokens: number, step = 4096): number {
  return Math.max(0, Math.floor(tokens / step) * step);
}

function kvBytesPerToken(capacity: GgufCapacity, kvType: string): number {
  const layers = capacity.attentionLayerCount > 0
    ? clamp(capacity.attentionLayerCount, 1, Math.max(capacity.blockCount, 1))
    : capacity.blockCount;
  const elemBytes = BASALT_KV_ELEMENT_BYTES[kvType] ?? 1.03125;
  return 2 * capacity.headCountKv * capacity.headDim * layers * elemBytes;
}

export function canEstimateBasalt(capacity: GgufCapacity): boolean {
  return capacity.weightsBytes > 0 && capacity.blockCount > 0 && capacity.headCountKv > 0 && capacity.headDim > 0;
}

function solveBasaltTier(
  tier: EstimateTier,
  capacity: GgufCapacity,
  hardware: EstimatorHardware,
): BasaltTierEstimate | null {
  const vramMb = hardware.vramMb;
  if (vramMb < 8192) return null;

  const nativeContext = capacity.contextLength > 0 ? capacity.contextLength : 262144;
  const weightsMb = capacity.weightsBytes / MIB;
  const largeCard = vramMb >= 24576;

  // 实测结论（RTX 5070 Ti 16GB + 48GB RAM + Windows WDDM，Basalt 0.7.1+）：
  // 1) 关闭静态 --kv-resident，使用原生弹性 KV（单槽位初始仅占 4K ≈ 0.06 GiB，按需借还专家槽位），
  //    可完整撑满 256K 上下文且零断流；
  // 2) Windows WDDM 下显存预留需留足安全余量（16GB 卡实测 900~1050 MiB 为甜点，512 MiB 易擦边触发隐式换页暴跌）；
  // 3) --resident-experts 与 --ple-row-cache 均默认关闭/置 0（不写入配置，交给引擎内置自适应策略）；
  // 4) --ple-io 按模型实际 PLE / Engram 表体积 + 溢出到内存的专家体积 + 系统/引擎预留动态决策：
  //    装得下（留足 Windows 常驻与 Basalt 主机预留）时自动开启 --ple-io ram 消除 SSD 随机读（Prefill +35%、对话 +46%~+57%）；
  //    大表（如 38 GiB BF16）或大专家溢出（如 MXFP8）超出安全内存预算时保持 auto（引擎按需 direct 直读），避免 OOM 与挤占专家缓存；
  // 5) 专家未全驻留显存且为 6~8 物理核桌面 CPU（12~16 逻辑线程）时，推荐 --pool-workers = 物理核-2（如 8C -> 6），
  //    留出 1 核给系统/GPU 调度并避免内存带宽争抢。
  const vramReserveMib = largeCard
    ? (tier === "fast" ? 700 : 900)
    : (tier === "fast" ? 900 : 1050);
  const usableVramMb = vramMb - vramReserveMib - RUNTIME_OVERHEAD_MB;
  const minSkeletonMb = Math.min(weightsMb, Math.max(1800, weightsMb * 0.22));
  const maxKvBudgetMb = usableVramMb - minSkeletonMb;
  if (maxKvBudgetMb <= 256) return null;

  const kvDtype = tier === "quality" && vramMb >= 14336 ? "fp16" : "int8";
  const maxRunning = largeCard && tier === "balanced" ? 2 : 1;

  // 默认启用原生弹性 KV（不传 --kv-resident）：所有档位均可直冲 256K 上限，短对话零额外显存开销
  const targetContext = Math.min(262144, nativeContext);
  const bytesPerTok = kvBytesPerToken(capacity, kvDtype);
  const maxAllowedKvTokens = bytesPerTok > 0
    ? alignTokens((maxKvBudgetMb * MIB) / (bytesPerTok * maxRunning), 4096)
    : targetContext;
  const contextSize = Math.max(MIN_CONTEXT, Math.min(targetContext, Math.max(MIN_CONTEXT, maxAllowedKvTokens)));

  // 弹性 KV 初始每槽仅预分配 4,096 tokens（约 0.06~0.12 GiB），其余显存全部供 MoE 专家常驻缓存
  const initialBackedTokens = Math.min(4096, contextSize);
  const kvMb = Math.max(64, Math.round((bytesPerTok * initialBackedTokens * maxRunning) / MIB));

  const remainingForWeightsMb = Math.max(0, usableVramMb - kvMb);
  const fullyResident = remainingForWeightsMb >= weightsMb;
  const residentPct = weightsMb > 0 ? clamp(Math.round((remainingForWeightsMb / weightsMb) * 100), 10, 100) : 100;
  const totalMb = Math.round(
    Math.min(vramMb - vramReserveMib, Math.min(weightsMb, remainingForWeightsMb) + kvMb + RUNTIME_OVERHEAD_MB),
  );

  // 根据实际 PLE / Engram 表大小 + 溢出到内存的 MoE 专家体积 + 系统与引擎预留动态决策 --ple-io：
  // - 无表（0）或未知表大小（undefined）时保持 auto，绝不盲开 ram 引发 OOM；
  // - 已知表大小与系统内存时，估算：
  //   * OS 与常驻应用预留：clamp(总内存 * 28%, 11 GiB, 18 GiB)
  //   * Basalt 主机运行预留：ram_reserve(2 GiB) + kPostPlanHostBytes(2 GiB) + 视觉/缓冲(1 GiB) = 5 GiB
  //   * 页锁跟踪开销（pin_tracking_bytes）：(pleTableMb + spilledWeightsMb) / 36
  //   若整张 PLE 表与全部溢出专家均能安全装入剩余预算，自动推荐 --ple-io ram；否则保持 auto（SSD direct 直读）。
  // - 内存专家池预算仍交由引擎按实测可用内存自动规划（Basalt 加载时会先落位 PLE 表，再按剩余空闲内存规划专家池）。
  const ramMb = hardware.systemRamMb ?? 0;
  const pleTableMb = capacity.pleTableBytes && capacity.pleTableBytes > 0 ? capacity.pleTableBytes / MIB : 0;
  const spilledWeightsMb = Math.max(0, weightsMb - remainingForWeightsMb);
  let basaltPleIo: "auto" | "direct" | "ram" = "auto";
  if (pleTableMb > 0 && ramMb > 0) {
    const osReserveMb = clamp(Math.round(ramMb * 0.28), 11264, 18432);
    const basaltHostReserveMb = 5120;
    const ramBudgetMb = ramMb - osReserveMb - basaltHostReserveMb;
    const pinTrackingMb = Math.round((pleTableMb + spilledWeightsMb) / 36);
    if (pleTableMb + spilledWeightsMb + pinTrackingMb <= ramBudgetMb) {
      basaltPleIo = "ram";
    }
  }
  const basaltResidentBudgetGib: number | undefined = undefined;
  // 专家溢出到 CPU 且为 6~8 物理核（12~16 逻辑线程）时，留出 1 物理核给系统/GPU 调度（8C/16T -> 6 workers + 1 host = 7）
  const cpuThreads = hardware.cpuThreads ?? 0;
  const basaltPoolWorkers =
    !fullyResident && cpuThreads >= 12 && cpuThreads <= 16
      ? Math.max(4, Math.floor(cpuThreads / 2) - 2)
      : undefined;

  return {
    tier,
    contextSize,
    kvDtype,
    maxRunning,
    vramReserveMib,
    basaltDrafter: "auto",
    basaltVision: "dynamic",
    basaltMediaCache: true,
    basaltPleIo,
    basaltResidentBudgetGib,
    basaltPoolWorkers,
    basaltPleRowCache: 0,
    basaltKvResident: undefined,
    basaltFitMaxTokens: true,
    basaltResidentExperts: false,
    weightsMb: Math.round(weightsMb),
    pleTableMb: Math.round(pleTableMb),
    kvMb,
    totalMb,
    residentPct,
    fullyResident,
  };
}

/** 识别 Basalt Muse Glimmer 1.5（稠密 30B：权重必须全部常驻显存，无专家卸载 / 弹性 KV / PLE 表） */
export function isMuseBasalt(capacity?: Pick<GgufCapacity, "architecture"> | null): boolean {
  const hint = `${capacity?.architecture ?? ""}`.toLowerCase().replace(/[\s_-]/g, "");
  return hint.includes("museglimmer") || hint.includes("muse");
}

// Muse Glimmer 1.5 官方架构（docs/models/museglimmer.md + docs/models/models.json）：
// - 52 层稠密：39 层 2048 滑动窗口（KV 用 4096 位 ring）+ 13 层全局注意力（KV 随上下文增长）；
// - 32 query heads / 2 KV heads × 128 维；全局层单格（一层 K 或 V）fp16 512B / fp8 256B / int8 272B / nvfp4 144B；
// - nvfp4 只量化 13 个全局层，39 个窗口层 ring 仍为 fp16；
// - 以下显存口径按 Basalt v0.11.0 实测启动日志校准：引擎实际按每 token 额外 1024B 的 KV 开销预留，
//   并按 --vision dynamic 在卡上预留约 106 MiB；系统/驱动已占用显存需从当前可用显存中扣除，不能只看总显存。
const MUSE_KV_CELL_BYTES: Record<string, number> = { fp16: 512, fp8: 256, int8: 272, nvfp4: 144 };
const MUSE_NVFP4_RING_CELL_BYTES = 512;
const MUSE_RING_TOKENS = 4096;
/** 引擎每位置额外计入的 KV 预留（字节/位置，v0.11.0 实测） */
const MUSE_KV_EXTRA_BYTES_PER_TOKEN = 1024;
/** 引擎固定开销（运行时 buffer / 草稿器状态等，不含 ring 与 KV，实测校准） */
const MUSE_ENGINE_BASE_MB: Record<"auto" | "off", number> = { auto: 842, off: 584 };
/** --vision dynamic 视觉塔 kernel 在卡上的固定预留 */
const MUSE_VISION_DYNAMIC_MB = 106;
/** nvidia-smi 可用显存与引擎判定可用显存之间的 WDDM/驱动差值安全垫 */
const MUSE_LAUNCH_MARGIN_MB = 450;
/** 取不到实时空闲显存时，按总显存的 85% 估算可用值（预留桌面/系统占用） */
const MUSE_DEFAULT_FREE_RATIO = 0.85;
const MUSE_CONTEXT_LADDER = [262144, 196608, 131072, 98304, 65536, 49152, 32768, 24576, 16384, 8192];

interface MuseTierCandidate {
  kv: string;
  drafter: "auto" | "off";
  /** 该候选希望达到的上下文上限 */
  targetContext: number;
  /** 该候选允许的最低上下文（达不到则换下一个候选，避免退化成极短上下文） */
  minContext: number;
  reserve: number;
}

const MUSE_TIER_CANDIDATES: Record<EstimateTier, MuseTierCandidate[]> = {
  // 快速：int8 KV + DFlash 2 自动投机，低预留；显存紧张时优先降上下文而不是关投机
  fast: [
    { kv: "int8", drafter: "auto", targetContext: 131072, minContext: 16384, reserve: 300 },
    { kv: "int8", drafter: "off", targetContext: 131072, minContext: 16384, reserve: 300 },
  ],
  // 均衡：显存充足时保留官方推荐的 int8 256K；16G 级显卡放不下草稿器 + 256K int8 时，
  // 优先用 Meta NVFP4 KV（窗口层仍保持 FP16 ring）保住 128K 上下文与 DFlash 2 投机
  balanced: [
    { kv: "int8", drafter: "auto", targetContext: 262144, minContext: 262144, reserve: 300 },
    { kv: "nvfp4", drafter: "auto", targetContext: 262144, minContext: 131072, reserve: 300 },
    { kv: "int8", drafter: "auto", targetContext: 131072, minContext: 32768, reserve: 300 },
    { kv: "int8", drafter: "off", targetContext: 262144, minContext: 32768, reserve: 512 },
  ],
  // 质量：优先 FP16 无损 KV；显存放不下草稿器时允许关闭投机换取更长上下文或更高 KV 精度
  quality: [
    { kv: "fp16", drafter: "auto", targetContext: 262144, minContext: 65536, reserve: 512 },
    { kv: "int8", drafter: "auto", targetContext: 262144, minContext: 131072, reserve: 512 },
    { kv: "fp16", drafter: "off", targetContext: 262144, minContext: 32768, reserve: 768 },
    { kv: "int8", drafter: "off", targetContext: 262144, minContext: 32768, reserve: 512 },
  ],
};

function museKvMb(kvType: string, fullLayers: number, slidingLayers: number, ringTokens: number, contextSize: number): number {
  const cell = MUSE_KV_CELL_BYTES[kvType] ?? MUSE_KV_CELL_BYTES.int8;
  const ringCell = kvType === "nvfp4" ? MUSE_NVFP4_RING_CELL_BYTES : cell;
  const bytes =
    (cell * 2 * fullLayers + MUSE_KV_EXTRA_BYTES_PER_TOKEN) * contextSize +
    ringCell * 2 * slidingLayers * ringTokens;
  return Math.ceil(bytes / MIB);
}

/** Muse Glimmer 1.5 专用档位：按当前可用显存与引擎实际口径选档，保证生成的档位能真实启动 */
function solveMuseTier(
  tier: EstimateTier,
  capacity: GgufCapacity,
  hardware: EstimatorHardware,
): BasaltTierEstimate | null {
  const vramMb = hardware.vramMb;
  if (vramMb < 8192 || capacity.weightsBytes <= 0) return null;

  const nativeContext = capacity.contextLength > 0 ? capacity.contextLength : 1_048_576;
  const blockCount = Math.max(1, capacity.blockCount);
  const fullLayers = capacity.attentionLayerCount > 0 && capacity.attentionLayerCount < blockCount
    ? capacity.attentionLayerCount
    : Math.max(1, Math.round(blockCount / 4));
  const slidingLayers = capacity.slidingLayerCount && capacity.slidingLayerCount > 0
    ? capacity.slidingLayerCount
    : Math.max(0, blockCount - fullLayers);
  const slidingWindowSize = capacity.slidingWindowSize && capacity.slidingWindowSize > 0 ? capacity.slidingWindowSize : 2048;
  const ringTokens = Math.max(MUSE_RING_TOKENS, slidingWindowSize * 2);
  const maxContext = Math.min(nativeContext, 262144);

  const drafterBytes = Math.max(0, capacity.drafterBytes ?? 0);
  const weightsWithDrafterMb = capacity.weightsBytes / MIB;
  const weightsNoDrafterMb = Math.max(0, capacity.weightsBytes - drafterBytes) / MIB;
  const freeReported =
    typeof hardware.vramFreeMb === "number" && hardware.vramFreeMb > 0
      ? hardware.vramFreeMb
      : vramMb * MUSE_DEFAULT_FREE_RATIO;
  const usableFreeMb = freeReported - MUSE_LAUNCH_MARGIN_MB;
  if (usableFreeMb <= 0) return null;

  for (const candidate of MUSE_TIER_CANDIDATES[tier]) {
    if (candidate.drafter === "off" && drafterBytes <= 0) continue;
    const weightsMb = candidate.drafter === "off" ? weightsNoDrafterMb : weightsWithDrafterMb;
    const baseMb = MUSE_ENGINE_BASE_MB[candidate.drafter];
    const targetContext = Math.min(maxContext, candidate.targetContext);
    const context = MUSE_CONTEXT_LADDER.find((ctx) => {
      if (ctx > targetContext || ctx < candidate.minContext) return false;
      const kvMb = museKvMb(candidate.kv, fullLayers, slidingLayers, ringTokens, ctx);
      const needMb = weightsMb + baseMb + MUSE_VISION_DYNAMIC_MB + kvMb + candidate.reserve;
      return needMb <= usableFreeMb;
    });
    if (!context) continue;
    const kvMb = museKvMb(candidate.kv, fullLayers, slidingLayers, ringTokens, context);
    const usedMb = weightsMb + baseMb + MUSE_VISION_DYNAMIC_MB + kvMb;
    const totalMb = Math.round(Math.min(vramMb - candidate.reserve, usedMb));
    return {
      tier,
      contextSize: context,
      kvDtype: candidate.kv,
      maxRunning: 1,
      vramReserveMib: candidate.reserve,
      basaltDrafter: candidate.drafter,
      basaltVision: "dynamic",
      basaltMediaCache: true,
      basaltPleIo: "auto",
      basaltResidentBudgetGib: undefined,
      basaltPoolWorkers: undefined,
      basaltPleRowCache: 0,
      basaltKvResident: undefined,
      basaltFitMaxTokens: true,
      basaltResidentExperts: false,
      weightsMb: Math.round(weightsMb),
      pleTableMb: 0,
      kvMb,
      totalMb,
      residentPct: 100,
      fullyResident: true,
    };
  }
  return null;
}

/** 一次计算快速 / 均衡 / 质量三档 Basalt 推荐配置 */
export function estimateBasaltTiers(
  capacity: GgufCapacity,
  hardware: EstimatorHardware,
): BasaltTierEstimate[] {
  if (!canEstimateBasalt(capacity) || hardware.vramMb <= 0) return [];
  const muse = isMuseBasalt(capacity);
  return (["fast", "balanced", "quality"] as const)
    .map((tier) => (muse ? solveMuseTier(tier, capacity, hardware) : solveBasaltTier(tier, capacity, hardware)))
    .filter((item): item is BasaltTierEstimate => item !== null);
}

/** 把 Basalt 估算结果写入预设模板，保留端口 / 推理习惯 */
export function applyBasaltEstimate(
  base: Profile,
  estimate: BasaltTierEstimate,
  id: string,
  name: string,
  description: string,
  engineId?: string,
): Profile {
  return {
    ...base,
    id,
    name,
    description,
    engineId: engineId ?? base.engineId,
    contextSize: estimate.contextSize,
    parallel: estimate.maxRunning,
    kvDtype: estimate.kvDtype,
    cacheTypeK: estimate.kvDtype,
    cacheTypeV: estimate.kvDtype,
    vramReserveMib: estimate.vramReserveMib,
    basaltDrafter: estimate.basaltDrafter,
    basaltVision: estimate.basaltVision,
    basaltMediaCache: estimate.basaltMediaCache,
    basaltPleIo: estimate.basaltPleIo,
    basaltResidentBudgetGib: estimate.basaltResidentBudgetGib,
    basaltPoolWorkers: estimate.basaltPoolWorkers,
    basaltPleRowCache: estimate.basaltPleRowCache,
    basaltKvResident: estimate.basaltKvResident,
    basaltFitMaxTokens: estimate.basaltFitMaxTokens,
    basaltResidentExperts: estimate.basaltResidentExperts,
  };
}
