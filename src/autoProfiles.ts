import { DEFAULT_BASALT_PROFILES, DEFAULT_NINFER_PROFILES, DEFAULT_PROFILES, uid } from "./data";
import type { Translate } from "./hooks/types";
import { applyBasaltEstimate, estimateBasaltTiers, isMuseBasalt } from "./basaltEstimator";
import { applyNinferEstimate, estimateNinferTiers, type NinferEngineKind } from "./ninferEstimator";
import { type PolystrataEngineKind } from "./polystrataEstimator";
import { applyEstimate, canEstimate, estimateTiers, type EstimateTier, type GgufCapacity } from "./profileEstimator";
import type { LlamaEngine, Profile } from "./types";
import type { MessageKey } from "./i18n";

const tierKey = (tier: EstimateTier, field: "name" | "desc"): MessageKey => `autoProfile.tier.${tier}.${field}` as MessageKey;

export type AutoProfileEngineTag = "llamacpp" | "basalt" | NinferEngineKind | PolystrataEngineKind;

/** 智能推荐生成的预设命名：按引擎简称 + 档位名（如 Basalt 均衡 / Poly 质量 / Kvmem 质量 / Ninfer 质量 / llama 质量） */
export function autoProfileName(kind: AutoProfileEngineTag, tierName: string): string {
  const prefix =
    kind === "basalt"
      ? "Basalt"
      : kind === "polystrata"
        ? "Poly"
        : kind === "polystrata_kvmem"
          ? "Poly Kvmem"
          : kind === "ninfer_kvmem"
            ? "Kvmem"
            : kind === "ninfer"
              ? "Ninfer"
              : "llama";
  return `${prefix} ${tierName}`;
}

/** 判断引擎是否为 Basalt */
export function isBasaltEngine(engine?: LlamaEngine): boolean {
  if (!engine) return false;
  if (engine.engineType === "basalt") return true;
  const file = (engine.path ?? "").toLowerCase().split(/[\\/]/).pop() || "";
  return file === "basalt.exe" || file === "basalt";
}

/** 挑选已安装的 Basalt 引擎 */
export function pickBasaltEngine(engines: LlamaEngine[]): LlamaEngine | null {
  return engines.find((engine) => isBasaltEngine(engine)) ?? null;
}

/** 识别 PolyStrata 引擎架构类型（原版 polystrata | polystrata_kvmem） */
export function polystrataKindOf(engine?: LlamaEngine): PolystrataEngineKind | null {
  if (!engine) return null;
  if (engine.engineType === "polystrata" || engine.engineType === "polystrata_kvmem") {
    return engine.engineType;
  }
  const probe = `${engine.name ?? ""} ${engine.path ?? ""}`.toLowerCase();
  if (probe.includes("strata-poly") || probe.includes("polystrata")) {
    return probe.includes("kvmem") || probe.includes("workers\\polystrata") || probe.includes("workers/polystrata")
      ? "polystrata_kvmem"
      : "polystrata";
  }
  return null;
}

/** 旧配置里引擎可能没有 engineType，按名称 / 路径兜底识别（显式排除 PolyStrata，防止 polystrata_kvmem 被误判为 ninfer_kvmem） */
export function engineKindOf(engine?: LlamaEngine): NinferEngineKind | null {
  if (!engine) return null;
  if (isBasaltEngine(engine)) return null;
  if (polystrataKindOf(engine)) return null;
  if (engine.engineType === "ninfer" || engine.engineType === "ninfer_kvmem") return engine.engineType;
  const probe = `${engine.name ?? ""} ${engine.path ?? ""}`.toLowerCase();
  if (probe.includes("kvmem")) return "ninfer_kvmem";
  if (probe.includes("ninfer")) return "ninfer";
  return null;
}

/** nvfp4 KV 需要 Blackwell 及以上；读不到计算能力时按 RTX 50 系名称兜底，其余退回 rk4v4 */
export function nvfp4SupportedOf(hardware: { computeCapMajor?: number | null; gpuName?: string | null }): boolean {
  if (hardware.computeCapMajor != null) return hardware.computeCapMajor >= 10;
  return /rtx\s*50\d\d/i.test(hardware.gpuName ?? "");
}

/** NINFER 引擎选择：两个都装了优先 KVMem（256K 上下文），只装其一就用对应的 */
export function pickNinferEngine(engines: LlamaEngine[]): { kind: NinferEngineKind; engine: LlamaEngine } | null {
  const kvmem = engines.find((engine) => engineKindOf(engine) === "ninfer_kvmem");
  if (kvmem) return { kind: "ninfer_kvmem", engine: kvmem };
  const standard = engines.find((engine) => engineKindOf(engine) === "ninfer");
  if (standard) return { kind: "ninfer", engine: standard };
  return null;
}

export interface AutoProfileOutcome {
  profiles: Profile[];
  /** 默认预设指向均衡档；生成方写入模型资产时沿用 */
  defaultProfileId: string;
}

/** 模型入库时的智能预设生成：GGUF / NINFER / BASALT 共用，估算不出来时由调用方退回默认预设 */
export function buildAutoProfiles(
  capacity: GgufCapacity | null,
  hardware: { vramMb: number; vramFreeMb?: number; cpuThreads: number; systemRamMb?: number; nvfp4Supported?: boolean },
  t: Translate,
  options: { isNinfer?: boolean; isBasalt?: boolean; engines?: LlamaEngine[] },
): AutoProfileOutcome | null {
  if (!capacity || hardware.vramMb <= 0) return null;
  if (options.isBasalt) {
    const picked = pickBasaltEngine(options.engines ?? []);
    const tiers = estimateBasaltTiers(capacity, { ...hardware });
    if (!tiers.length) return null;
    const muse = isMuseBasalt(capacity);
    const profiles = tiers.map((estimate) => applyBasaltEstimate(
      DEFAULT_BASALT_PROFILES[0],
      estimate,
      uid("profile"),
      autoProfileName("basalt", t(tierKey(estimate.tier, "name"))),
      t(`autoProfile.${muse ? "basaltMuseTier" : "basaltTier"}.${estimate.tier}.desc` as Parameters<Translate>[0]),
      picked?.id,
    ));
    const preferred = profiles[tiers.findIndex((estimate) => estimate.tier === "balanced")] ?? profiles[0];
    return { profiles, defaultProfileId: preferred.id };
  }
  if (options.isNinfer) {
    const picked = pickNinferEngine(options.engines ?? []);
    if (!picked) return null;
    const tiers = estimateNinferTiers(capacity, { ...hardware }, picked.kind);
    if (!tiers.length) return null;
    const profiles = tiers.map((estimate) => applyNinferEstimate(
      DEFAULT_NINFER_PROFILES[0],
      estimate,
      uid("profile"),
      autoProfileName(picked.kind, t(tierKey(estimate.tier, "name"))),
      t(tierKey(estimate.tier, "desc")),
      picked.engine.id,
    ));
    const preferred = profiles[tiers.findIndex((estimate) => estimate.tier === "balanced")] ?? profiles[0];
    return { profiles, defaultProfileId: preferred.id };
  }
  if (!canEstimate(capacity)) return null;
  const tiers = estimateTiers(capacity, hardware);
  if (!tiers.length) return null;
  const profiles = tiers.map((estimate) => applyEstimate(
    DEFAULT_PROFILES[0],
    estimate,
    uid("profile"),
    autoProfileName("llamacpp", t(tierKey(estimate.tier, "name"))),
    t(tierKey(estimate.tier, "desc")),
  ));
  const preferred = profiles[tiers.findIndex((estimate) => estimate.tier === "balanced")] ?? profiles[0];
  return { profiles, defaultProfileId: preferred.id };
}
