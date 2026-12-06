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

  // 实测结论（RTX 5070 Ti 16GB Windows WDDM）：
  // 1) 关闭 --kv-resident、使用原生弹性 KV（单槽位初始仅占 4K ≈ 0.06 GiB，按需借还专家槽位）
  //    相比静态 kv-resident 提速 +49%~+58%，同时可完整撑满 256K 上下文且零断流；
  // 2) Windows WDDM 下显存预留需保持在 700~900 MiB（低于 512 MiB 会触发隐式换页导致吞吐暴跌）。
  // 三档不再人为阉割上下文，而是按「吞吐压榨 / 稳速兼顾 / 零 KV 量化」分档：
  // - fast：700 MiB 预留（大卡 512）+ int8 弹性 KV + 1 槽，把最大显存留给 MoE 专家缓存；
  // - balanced（推荐默认）：900 MiB 预留（大卡 700）+ int8 弹性 KV + 1 槽（大卡 2 槽），兼顾速度与 WDDM 稳定；
  // - quality：900 MiB 预留（大卡 700）+ fp16 无量化弹性 KV（14G 以下小卡回退 int8）+ 1 槽，零 KV 精度损失。
  const vramReserveMib = largeCard
    ? (tier === "fast" ? 512 : 700)
    : (tier === "fast" ? 700 : 900);
  const usableVramMb = vramMb - vramReserveMib - RUNTIME_OVERHEAD_MB;
  const minSkeletonMb = Math.min(weightsMb, Math.max(1800, weightsMb * 0.22));
  const maxKvBudgetMb = usableVramMb - minSkeletonMb;
  if (maxKvBudgetMb <= 256) return null;

  const kvDtype = tier === "quality" && vramMb >= 14336 ? "fp16" : "int8";
  const maxRunning = largeCard && tier === "balanced" ? 2 : 1;

  // 内存充裕（>= 32GB）用 4M 行缓存加速冷启动，小内存保守用 1M
  const ramMb = hardware.systemRamMb ?? 32768;
  const basaltPleRowCache = ramMb >= 30000 ? 4194304 : 1048576;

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

  return {
    tier,
    contextSize,
    kvDtype,
    maxRunning,
    vramReserveMib,
    basaltDrafter: "auto",
    basaltVision: "dynamic",
    basaltPleRowCache,
    basaltKvResident: undefined,
    basaltFitMaxTokens: true,
    basaltResidentExperts: true,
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
    basaltPleRowCache: estimate.basaltPleRowCache,
    basaltKvResident: estimate.basaltKvResident,
    basaltFitMaxTokens: estimate.basaltFitMaxTokens,
    basaltResidentExperts: estimate.basaltResidentExperts,
  };
}
