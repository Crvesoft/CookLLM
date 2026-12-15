import type { Profile } from "./types";
import { type EstimateTier, type EstimatorHardware, type GgufCapacity } from "./profileEstimator";

export type PolystrataEngineKind = "polystrata" | "polystrata_kvmem";

export interface PolystrataExpertTuningOptions {
  /** 是否开启专家调度加速（仅在权重未全常驻显存时生效） */
  enabled: boolean;
  cacheBias?: number;
  tailSkip?: number;
  deferRank?: number;
}

/** 原版 PolyStrata 卸载场景默认专家调度加速参数（对齐实测最优吞吐档位） */
export const DEFAULT_POLY_EXPERT_TUNING = {
  cacheBias: 0.5,
  tailSkip: 4,
  deferRank: 4,
} as const;

const MIB = 1024 * 1024;
const MIN_CONTEXT = 8192;
const RUNTIME_OVERHEAD_MB = 900;

const POLY_KV_ELEMENT_BYTES: Record<string, number> = {
  f16: 2,
  q8_0: 1.0625,
  q4_0: 0.5625,
  nvfp4: 0.5625,
  fp8: 1,
  int8: 1,
  int8k: 1.5,
};

export interface PolystrataTierEstimate {
  tier: EstimateTier;
  engine: PolystrataEngineKind;
  contextSize: number;
  kvDtype: string;
  threads: number;
  prefillChunk: number;
  vramReserveMib: number;
  ramExpertsMib: number;
  polyCacheBias: number;
  polyTailSkip: number;
  polyDeferRank: number;
  /** 推测解码窗口（原版 --window）或草稿步数（KVMem --mtp-drafts） */
  draftTokens: number;
  ngramDraftTokens: number;
  /** KVMem 专属参数（原版为 0） */
  kvmemBudget: number;
  kvmemGenReserve: number;
  kvmemHostMib: number;
  kvmemSinkTokens: number;
  kvmemRecentTokens: number;
  kvmemCacheMinTokens: number;
  kvmemSessions: number;
  thinkingBudget: number;
  weightsMb: number;
  kvMb: number;
  /** 预估占用显存（MiB，按专家缓存动态填充至显存安全上限） */
  totalMb: number;
  /** 预估可常驻显存的模型权重占比（0..100） */
  residentPct: number;
  fullyResident: boolean;
}

function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

function alignTokens(tokens: number, step = 4096): number {
  return Math.max(0, Math.floor(tokens / step) * step);
}

/** 对齐原版 PolyStrata --threads 建议：约 70%–75% 逻辑线程，上限 24，下限 4 */
export function estimatePolystrataThreads(cpuThreads: number): number {
  if (!Number.isFinite(cpuThreads) || cpuThreads <= 0) return 8;
  return clamp(Math.round(cpuThreads * 0.75), 4, 24);
}

/** 对齐原版 PolyStrata --vram-reserve-mib 规则：16GB+ 留 768，10–15GB 留 512，小显存留 384；KVMem 默认 256 */
function recommendVramReserveMib(vramMb: number, engine: PolystrataEngineKind): number {
  if (engine === "polystrata_kvmem") return 256;
  if (vramMb >= 15360) return 768;
  if (vramMb >= 10240) return 512;
  return 384;
}

function kvBytesPerToken(capacity: GgufCapacity, kvType: string): number {
  const layers = capacity.attentionLayerCount > 0
    ? clamp(capacity.attentionLayerCount, 1, Math.max(capacity.blockCount, 1))
    : capacity.blockCount;
  const elemBytes = POLY_KV_ELEMENT_BYTES[kvType] ?? 1.0625;
  return 2 * capacity.headCountKv * capacity.headDim * layers * elemBytes;
}

export function canEstimatePolystrata(capacity: GgufCapacity): boolean {
  return capacity.weightsBytes > 0 && capacity.blockCount > 0 && capacity.headCountKv > 0 && capacity.headDim > 0;
}

function solveOriginalTier(
  tier: EstimateTier,
  capacity: GgufCapacity,
  hardware: EstimatorHardware,
  expertTuning?: PolystrataExpertTuningOptions,
): PolystrataTierEstimate | null {
  const vramMb = hardware.vramMb;
  if (vramMb < 4096) return null;

  const nativeContext = capacity.contextLength > 0 ? capacity.contextLength : 131072;
  const weightsMb = capacity.weightsBytes / MIB;
  const vramReserveMib = recommendVramReserveMib(vramMb, "polystrata");
  const usableVramMb = vramMb - vramReserveMib - RUNTIME_OVERHEAD_MB;
  // 至少要留出模型常驻骨架（注意力/嵌入/部分专家）的空间
  const minSkeletonMb = Math.min(weightsMb, Math.max(1536, weightsMb * 0.18));
  const maxKvBudgetMb = usableVramMb - minSkeletonMb;
  if (maxKvBudgetMb <= 256) return null;

  // 三档目标上下文：8GB 以下小卡适度保守，12GB+ 放开到 64K / 128K / 256K
  const smallCard = vramMb <= 9216;
  const rawTarget =
    tier === "fast"
      ? (smallCard ? 32768 : 65536)
      : tier === "balanced"
        ? (smallCard ? 65536 : 131072)
        : Math.min(262144, nativeContext);
  const targetContext = clamp(Math.min(rawTarget, nativeContext), MIN_CONTEXT, nativeContext);

  // quality 档在显存非常充裕（f16 KV + 全权重放得下或剩余 > 2GB 给专家）时用 f16，否则用 q8_0
  let kvDtype = "q8_0";
  if (tier === "quality") {
    const f16PerTokMb = kvBytesPerToken(capacity, "f16") / MIB;
    const f16KvMb = targetContext * f16PerTokMb;
    if (f16KvMb <= maxKvBudgetMb && (usableVramMb - f16KvMb) >= Math.min(weightsMb, weightsMb * 0.65)) {
      kvDtype = "f16";
    }
  }

  const perTokMb = kvBytesPerToken(capacity, kvDtype) / MIB;
  if (perTokMb <= 0) return null;
  const maxFitTokens = alignTokens(maxKvBudgetMb / perTokMb, 4096);
  const contextSize = clamp(Math.min(targetContext, maxFitTokens), MIN_CONTEXT, nativeContext);
  const kvMb = contextSize * perTokMb;
  if (kvMb > maxKvBudgetMb) return null;

  const forWeightsMb = Math.max(0, usableVramMb - kvMb);
  const residentRatio = weightsMb > 0 ? clamp(forWeightsMb / weightsMb, 0, 1) : 1;
  const residentPct = Math.round(residentRatio * 100);
  const fullyResident = residentRatio >= 0.995;

  // 实际显存占用：全常驻时 = 权重 + KV + 运行开销；需要专家卸载时，专家缓存会自动填满至安全上限
  const actualWeightsInVramMb = fullyResident ? weightsMb : forWeightsMb;
  const totalMb = Math.round(Math.min(vramMb - vramReserveMib, actualWeightsInVramMb + kvMb + RUNTIME_OVERHEAD_MB));

  // 专家调度加速微调：存在 CPU 专家卸载且用户未显式关闭时，三档默认统一开启（显著提升 35B MoE 等跨显存模型吐字速度）；全常驻显存时无需开启
  const tuningEnabled = expertTuning ? expertTuning.enabled : true;
  const useExpertTuning = !fullyResident && tuningEnabled;
  const cacheBias = clamp(expertTuning?.cacheBias ?? DEFAULT_POLY_EXPERT_TUNING.cacheBias, 0, 5);
  const tailSkip = Math.round(clamp(expertTuning?.tailSkip ?? DEFAULT_POLY_EXPERT_TUNING.tailSkip, 0, 16));
  const deferRank = Math.round(clamp(expertTuning?.deferRank ?? DEFAULT_POLY_EXPERT_TUNING.deferRank, -1, 16));

  return {
    tier,
    engine: "polystrata",
    contextSize,
    kvDtype,
    threads: estimatePolystrataThreads(hardware.cpuThreads),
    prefillChunk: 512,
    vramReserveMib,
    ramExpertsMib: -1,
    polyCacheBias: useExpertTuning ? cacheBias : 0,
    polyTailSkip: useExpertTuning ? tailSkip : 0,
    polyDeferRank: useExpertTuning ? deferRank : -1,
    draftTokens: 8,
    ngramDraftTokens: 3,
    kvmemBudget: 0,
    kvmemGenReserve: 0,
    kvmemHostMib: 0,
    kvmemSinkTokens: 0,
    kvmemRecentTokens: 0,
    kvmemCacheMinTokens: 0,
    kvmemSessions: 0,
    thinkingBudget: 0,
    weightsMb: Math.round(weightsMb),
    kvMb: Math.round(kvMb),
    totalMb,
    residentPct,
    fullyResident,
  };
}

function solveKvmemTier(
  tier: EstimateTier,
  capacity: GgufCapacity,
  hardware: EstimatorHardware,
  expertTuning?: PolystrataExpertTuningOptions,
): PolystrataTierEstimate | null {
  const vramMb = hardware.vramMb;
  // v0.20.poly1 6 GB+ 显存通用（兼容实机驱动上报 ~5900-6144 MiB 的 6 GB 显卡）
  if (vramMb < 5632) return null;

  const nativeContext = capacity.contextLength > 0 ? capacity.contextLength : 262144;
  const weightsMb = capacity.weightsBytes / MIB;
  const vramReserveMib = recommendVramReserveMib(vramMb, "polystrata_kvmem");
  const usableVramMb = vramMb - vramReserveMib - RUNTIME_OVERHEAD_MB;
  if (usableVramMb <= 2048) return null;

  const tightSixGb = vramMb <= 6656;
  // KVMem v0.20.poly2 历史分页驻留 Host 内存，256K 上下文不额外占显存：
  // 极速档：16K/2K + Prefill 1024 + MTP=3 + 8K 思考预算 + 2 会话；
  // 均衡/质量档：32K/4K + 8K 首尾保留(sink+recent) + CacheMin=2048 + 3 会话 + 16K 思考预算（质量档 Prefill 2048）
  const contextSize = clamp(Math.min(262144, nativeContext), MIN_CONTEXT, nativeContext);
  const kvmemBudget = tier === "fast" ? 16384 : 32768;
  const kvmemGenReserve = tier === "fast" ? 2048 : 4096;
  const kvmemSinkTokens = tier === "fast" ? 0 : 8192;
  const kvmemRecentTokens = tier === "fast" ? 0 : 8192;
  const kvmemCacheMinTokens = tier === "fast" ? 0 : 2048;
  const kvmemSessions = tier === "fast" ? 2 : 3;
  const thinkingBudget = tier === "fast" ? 8192 : 16384;

  // 质量档按真实 GGUF KV 体积评估：F16 仅占用 <= 25% 可用显存（16GB+ 放宽至 35%）且留足专家空间时直接上无损 F16
  let kvDtype = "q8_0";
  if (tier === "quality") {
    const f16KvMb = (kvmemBudget + kvmemGenReserve) * (kvBytesPerToken(capacity, "f16") / MIB);
    const maxShare = vramMb >= 15360 ? 0.35 : 0.25;
    if (f16KvMb <= usableVramMb * maxShare && (usableVramMb - f16KvMb) >= Math.min(weightsMb, 2048)) {
      kvDtype = "f16";
    }
  }

  const prefillChunk = tightSixGb
    ? (tier === "quality" ? 1024 : 512)
    : (tier === "quality" ? 2048 : 1024);
  const sysRamMb = hardware.systemRamMb && hardware.systemRamMb > 0 ? hardware.systemRamMb : 32768;
  const maxSafeHost = Math.max(8192, Math.floor((sysRamMb * 0.45) / 1024) * 1024);
  const rawHostMib = tier === "fast" ? (tightSixGb ? 8192 : 12288) : tier === "balanced" ? 16384 : 24576;
  const kvmemHostMib = Math.min(rawHostMib, maxSafeHost);

  const perTokMb = kvBytesPerToken(capacity, kvDtype) / MIB;
  const kvMb = (kvmemBudget + kvmemGenReserve) * perTokMb;
  const forWeightsMb = Math.max(0, usableVramMb - kvMb);
  const residentRatio = weightsMb > 0 ? clamp(forWeightsMb / weightsMb, 0, 1) : 1;
  const residentPct = Math.round(residentRatio * 100);
  const fullyResident = residentRatio >= 0.995;
  const actualWeightsInVramMb = fullyResident ? weightsMb : forWeightsMb;
  const totalMb = Math.round(Math.min(vramMb - vramReserveMib, actualWeightsInVramMb + kvMb + RUNTIME_OVERHEAD_MB));

  // 专家调度加速：跨显存卸载时快速/均衡档默认开启大幅提升 Decode TPS；质量档始终关闭保持严格无损
  const tuningEnabled = expertTuning ? expertTuning.enabled : true;
  const useExpertTuning = !fullyResident && tuningEnabled && tier !== "quality";
  const cacheBias = clamp(expertTuning?.cacheBias ?? DEFAULT_POLY_EXPERT_TUNING.cacheBias, 0, 5);
  const tailSkip = Math.round(clamp(expertTuning?.tailSkip ?? DEFAULT_POLY_EXPERT_TUNING.tailSkip, 0, 16));
  const deferRank = Math.round(clamp(expertTuning?.deferRank ?? DEFAULT_POLY_EXPERT_TUNING.deferRank, -1, 16));

  return {
    tier,
    engine: "polystrata_kvmem",
    contextSize,
    kvDtype,
    threads: estimatePolystrataThreads(hardware.cpuThreads),
    prefillChunk,
    vramReserveMib,
    ramExpertsMib: -1,
    polyCacheBias: useExpertTuning ? cacheBias : 0,
    polyTailSkip: useExpertTuning ? tailSkip : 0,
    polyDeferRank: useExpertTuning ? deferRank : -1,
    draftTokens: 3,
    ngramDraftTokens: 0,
    kvmemBudget,
    kvmemGenReserve,
    kvmemHostMib,
    kvmemSinkTokens,
    kvmemRecentTokens,
    kvmemCacheMinTokens,
    kvmemSessions,
    thinkingBudget,
    weightsMb: Math.round(weightsMb),
    kvMb: Math.round(kvMb),
    totalMb,
    residentPct,
    fullyResident,
  };
}

/** 一次计算快速 / 均衡 / 质量三档 PolyStrata 推荐配置 */
export function estimatePolystrataTiers(
  capacity: GgufCapacity,
  hardware: EstimatorHardware,
  engine: PolystrataEngineKind = "polystrata",
  expertTuning?: PolystrataExpertTuningOptions,
): PolystrataTierEstimate[] {
  if (!canEstimatePolystrata(capacity) || hardware.vramMb <= 0) return [];
  const tiers: EstimateTier[] = ["fast", "balanced", "quality"];
  if (engine === "polystrata_kvmem") {
    return tiers
      .map((tier) => solveKvmemTier(tier, capacity, hardware, expertTuning))
      .filter((item): item is PolystrataTierEstimate => item !== null);
  }
  return tiers
    .map((tier) => solveOriginalTier(tier, capacity, hardware, expertTuning))
    .filter((item): item is PolystrataTierEstimate => item !== null);
}

/** 把 PolyStrata 估算结果写入预设模板，保留端口 / 视觉 / 推理习惯 */
export function applyPolystrataEstimate(
  base: Profile,
  estimate: PolystrataTierEstimate,
  id: string,
  name: string,
  description: string,
  engineId?: string,
): Profile {
  const isKvmem = estimate.engine === "polystrata_kvmem";
  return {
    ...base,
    id,
    name,
    description,
    engineId: engineId ?? base.engineId,
    contextSize: estimate.contextSize,
    threads: estimate.threads,
    parallel: 1,
    prefillChunk: estimate.prefillChunk,
    kvDtype: estimate.kvDtype,
    cacheTypeK: estimate.kvDtype,
    cacheTypeV: estimate.kvDtype,
    deviceIndex: base.deviceIndex ?? 0,
    vramReserveMib: estimate.vramReserveMib,
    ramExpertsMib: estimate.ramExpertsMib,
    expertProfilePath: undefined,
    polyCacheBias: estimate.polyCacheBias,
    polyTailSkip: estimate.polyTailSkip,
    polyDeferRank: estimate.polyDeferRank,
    polyKvOffload: isKvmem ? undefined : "off",
    polyKvResident: undefined,
    specType: "mtp",
    mtp: true,
    specMtp: true,
    mtpDraftPath: undefined,
    draftTokens: estimate.draftTokens,
    ngramDraftTokens: isKvmem ? undefined : estimate.ngramDraftTokens,
    ...(isKvmem
      ? {
        // KVMem PolyStrata 监听非回环地址时要求 API Key；无 Key 时默认 127.0.0.1 保证开箱即启
        host: base.apiKey?.trim() ? base.host : "127.0.0.1",
        kvmemBudget: estimate.kvmemBudget,
        kvmemGenReserve: estimate.kvmemGenReserve,
        kvmemHostMib: estimate.kvmemHostMib,
        kvmemSinkTokens: estimate.kvmemSinkTokens > 0 ? estimate.kvmemSinkTokens : undefined,
        kvmemRecentTokens: estimate.kvmemRecentTokens > 0 ? estimate.kvmemRecentTokens : undefined,
        kvmemCacheMinTokens: estimate.kvmemCacheMinTokens > 0 ? estimate.kvmemCacheMinTokens : undefined,
        kvmemSessions: estimate.kvmemSessions > 0 ? estimate.kvmemSessions : 2,
        reasoningBudget: estimate.thinkingBudget > 0 ? estimate.thinkingBudget : base.reasoningBudget,
        reasoningCloseRetry: true,
        defaultMaxTokens: 0,
      }
      : {}),
    extraArgs: "",
  };
}
