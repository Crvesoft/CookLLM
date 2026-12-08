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
  basaltDrafter: "auto" | "dflash2" | "mtp" | "off";
  basaltVision: "dynamic" | "off" | "cpu";
  basaltPleIo: "auto" | "direct" | "ram";
  basaltResidentBudgetGib?: number;
  basaltPoolWorkers?: number;
  basaltPleRowCache: number;
  basaltKvResident?: number;
  basaltFitMaxTokens: boolean;
  basaltResidentExperts: boolean;
  weightsMb: number;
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
  // 4) 内存 >= 44 GiB（48GB+ 机器）时开启 --ple-io ram 整表常驻内存，彻底消除 SSD 随机读（Prefill +35%、对话 +46%~+57%）；
  //    在 48GB 区间且专家未全驻留显存时，搭配 --resident-budget-gib 12 为 n-gram 表与系统留足安全内存；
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

  // 大内存（>= 44 GiB，即 48GB+ 机器）自动推荐 --ple-io ram 整表常驻内存；32GB 及以下保持 auto（默认 direct）防爆内存
  const ramMb = hardware.systemRamMb ?? 32768;
  const basaltPleIo: "auto" | "direct" | "ram" = ramMb >= 44000 ? "ram" : "auto";
  // 48GB 区间（44~62 GiB）同时开 ple-io ram 且专家溢出到内存时，限制内存专家池 12 GiB 给 n-gram 表与系统留足空间
  const basaltResidentBudgetGib =
    basaltPleIo === "ram" && !fullyResident && ramMb < 62000 ? 12 : undefined;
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
    basaltPleIo,
    basaltResidentBudgetGib,
    basaltPoolWorkers,
    basaltPleRowCache: 0,
    basaltKvResident: undefined,
    basaltFitMaxTokens: true,
    basaltResidentExperts: false,
    weightsMb: Math.round(weightsMb),
    kvMb,
    totalMb,
    residentPct,
    fullyResident,
  };
}

/** 一次计算快速 / 均衡 / 质量三档 Basalt 推荐配置 */
export function estimateBasaltTiers(
  capacity: GgufCapacity,
  hardware: EstimatorHardware,
): BasaltTierEstimate[] {
  if (!canEstimateBasalt(capacity) || hardware.vramMb <= 0) return [];
  return (["fast", "balanced", "quality"] as const)
    .map((tier) => solveBasaltTier(tier, capacity, hardware))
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
    basaltPleIo: estimate.basaltPleIo,
    basaltResidentBudgetGib: estimate.basaltResidentBudgetGib,
    basaltPoolWorkers: estimate.basaltPoolWorkers,
    basaltPleRowCache: estimate.basaltPleRowCache,
    basaltKvResident: estimate.basaltKvResident,
    basaltFitMaxTokens: estimate.basaltFitMaxTokens,
    basaltResidentExperts: estimate.basaltResidentExperts,
  };
}
