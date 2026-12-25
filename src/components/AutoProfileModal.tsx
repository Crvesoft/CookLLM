import { AlertTriangle, Check, Sparkles, X } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { DEFAULT_BASALT_PROFILES, DEFAULT_NINFER_PROFILES, DEFAULT_PROFILES, uid } from "../data";
import { autoProfileName, engineKindOf, isBasaltEngine, nvfp4SupportedOf, pickBasaltEngine, polystrataKindOf } from "../autoProfiles";
import { applyBasaltEstimate, estimateBasaltTiers, isMuseBasalt } from "../basaltEstimator";
import { useI18n, type MessageKey } from "../i18n";
import { applyNinferEstimate, estimateNinferTiers, type NinferEngineKind } from "../ninferEstimator";
import {
  applyPolystrataEstimate,
  DEFAULT_POLY_EXPERT_TUNING,
  estimatePolystrataTiers,
  type PolystrataEngineKind,
} from "../polystrataEstimator";
import { applyEstimate, canEstimate, estimateTiers, type EstimateTier, type GgufCapacity } from "../profileEstimator";
import { getGpuVramStatus, getHardwareInfo, inspectGguf, type HardwareInfo } from "../tauri";
import type { LlamaEngine, ModelAsset, Profile } from "../types";
import { cn, modelTitle } from "../utils";

const TIER_ORDER: EstimateTier[] = ["fast", "balanced", "quality"];
const MIB = 1024 * 1024;
const NINFER_ENGINES: { kind: NinferEngineKind; label: string }[] = [
  { kind: "ninfer", label: "NInfer" },
  { kind: "ninfer_kvmem", label: "KVMem" },
];

type GgufEngineKind = "llamacpp" | PolystrataEngineKind;

const tierKey = (tier: EstimateTier, field: "name" | "desc"): MessageKey => `autoProfile.tier.${tier}.${field}` as MessageKey;

/** 以 GB 展示显存（保留一位小数） */
const gb = (mib: number) => (mib / 1024).toFixed(1);

const isNinferModel = (model: ModelAsset) =>
  Boolean(model.path?.toLowerCase().endsWith(".ninfer") || model.metadataSource === "ninfer");

const isBasaltModel = (model: ModelAsset) =>
  Boolean(model.path?.toLowerCase().endsWith(".basalt") || model.metadataSource === "basalt");

export default function AutoProfileModal({
  model,
  baseProfile,
  engines = [],
  hasDefaultProfile,
  onClose,
  onGenerate,
}: {
  model: ModelAsset;
  baseProfile?: Profile;
  engines?: LlamaEngine[];
  hasDefaultProfile: boolean;
  onClose: () => void;
  onGenerate: (profiles: Profile[], defaultProfileId?: string) => void;
}) {
  const { t } = useI18n();
  const isBasalt = isBasaltModel(model);
  const isNinfer = !isBasalt && isNinferModel(model);
  const [meta, setMeta] = useState<GgufCapacity | null>(null);
  const [hardware, setHardware] = useState<HardwareInfo | null>(null);
  const [vramFreeMb, setVramFreeMb] = useState<number | undefined>(undefined);
  const [loading, setLoading] = useState(true);
  const [vramInput, setVramInput] = useState("");
  const [selected, setSelected] = useState<Set<EstimateTier>>(() => new Set(TIER_ORDER));
  const [engineKind, setEngineKind] = useState<NinferEngineKind>(() => {
    const baseType = engineKindOf(engines.find((engine) => engine.id === baseProfile?.engineId));
    if (baseType) return baseType;
    return engines.some((engine) => engineKindOf(engine) === "ninfer_kvmem") ? "ninfer_kvmem" : "ninfer";
  });

  const basaltEngine = pickBasaltEngine(engines);
  const llamaEngine = engines.find((engine) => !engineKindOf(engine) && !polystrataKindOf(engine) && !isBasaltEngine(engine));
  const polyOriginalEngine = engines.find((engine) => polystrataKindOf(engine) === "polystrata");
  const polyKvmemEngine = engines.find((engine) => polystrataKindOf(engine) === "polystrata_kvmem");
  const hasAnyPolyEngine = Boolean(polyOriginalEngine || polyKvmemEngine);

  const ggufEngineOptions = useMemo(() => {
    const list: { kind: GgufEngineKind; label: string; engine?: LlamaEngine }[] = [
      { kind: "llamacpp", label: "llama.cpp", engine: llamaEngine },
    ];
    if (polyOriginalEngine) {
      list.push({ kind: "polystrata", label: "PolyStrata", engine: polyOriginalEngine });
    }
    if (polyKvmemEngine) {
      list.push({ kind: "polystrata_kvmem", label: "KVMem Poly", engine: polyKvmemEngine });
    }
    return list;
  }, [llamaEngine, polyOriginalEngine, polyKvmemEngine]);

  const [ggufEngineKind, setGgufEngineKind] = useState<GgufEngineKind>(() => {
    const basePoly = polystrataKindOf(engines.find((engine) => engine.id === baseProfile?.engineId));
    if (basePoly) return basePoly;
    return "llamacpp";
  });

  const isPolystrataMode = !isBasalt && !isNinfer && (ggufEngineKind === "polystrata" || ggufEngineKind === "polystrata_kvmem");
  const isOriginalPolystrata = !isBasalt && !isNinfer && ggufEngineKind === "polystrata";
  const isKvmemPolystrata = !isBasalt && !isNinfer && ggufEngineKind === "polystrata_kvmem";
  const activePolyEngine = isKvmemPolystrata ? polyKvmemEngine : polyOriginalEngine;

  // 原版 PolyStrata 专家调度加速选项（存在跨显存卸载时默认开启，支持用户在弹窗内开关或微调数值）
  const [polyTuningEnabled, setPolyTuningEnabled] = useState(true);
  const [polyCacheBias, setPolyCacheBias] = useState<number>(DEFAULT_POLY_EXPERT_TUNING.cacheBias);
  const [polyTailSkip, setPolyTailSkip] = useState<number>(DEFAULT_POLY_EXPERT_TUNING.tailSkip);
  const [polyDeferRank, setPolyDeferRank] = useState<number>(DEFAULT_POLY_EXPERT_TUNING.deferRank);

  const engineFor = (kind: NinferEngineKind) => engines.find((engine) => engineKindOf(engine) === kind);
  const activeEngine = engineFor(engineKind);
  const engineReady = isBasalt
    ? Boolean(basaltEngine)
    : isNinfer
      ? Boolean(activeEngine)
      : isPolystrataMode
        ? Boolean(activePolyEngine)
        : Boolean(llamaEngine);

  useEffect(() => {
    let alive = true;
    Promise.all([
      inspectGguf(model.path).catch(() => null),
      getHardwareInfo().catch(() => null),
      getGpuVramStatus().catch(() => null),
    ]).then(([nextMeta, nextHardware, nextVramStatus]) => {
      if (!alive) return;
      if (nextMeta) {
        setMeta({
          blockCount: nextMeta.blockCount,
          attentionLayerCount: nextMeta.attentionLayerCount,
          headCountKv: nextMeta.headCountKv,
          headDim: nextMeta.headDim,
          contextLength: nextMeta.contextLength,
          weightsBytes: nextMeta.weightsBytes,
          pleTableBytes: nextMeta.pleTableBytes,
          architecture: nextMeta.architecture,
          slidingLayerCount: nextMeta.slidingLayerCount,
          slidingWindowSize: nextMeta.slidingWindowSize,
          drafterBytes: nextMeta.drafterBytes,
        });
      }
      setHardware(nextHardware);
      setVramFreeMb(typeof nextVramStatus?.freeMb === "number" ? nextVramStatus.freeMb : undefined);
      const totalMb = nextHardware?.vramTotalMb ?? 0;
      if (totalMb > 0) setVramInput((totalMb / 1024).toFixed(0));
      setLoading(false);
    });
    return () => { alive = false; };
  }, [model.path]);

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => { if (event.key === "Escape") onClose(); };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  const vramMb = Math.max(0, Number.parseFloat(vramInput) || 0) * 1024;
  const freeForEstimate = vramFreeMb != null && hardware?.vramTotalMb
    ? Math.max(0, vramFreeMb + (vramMb - hardware.vramTotalMb))
    : undefined;
  const capacityReady = Boolean(meta && canEstimate(meta));
  const museBasalt = isMuseBasalt(meta);
  const cpuThreads = hardware?.cpuThreads ?? 0;
  const systemRamMb = hardware?.systemRamMb ?? 0;
  const nvfp4Supported = nvfp4SupportedOf(hardware ?? {});
  const ninferDtype = nvfp4Supported ? "nvfp4" : "rk4v4";

  const estimates = useMemo(
    () => (capacityReady && meta && vramMb > 0 && !isBasalt && !isNinfer && !isPolystrataMode ? estimateTiers(meta, { vramMb, cpuThreads }) : []),
    [capacityReady, meta, vramMb, cpuThreads, isBasalt, isNinfer, isPolystrataMode],
  );
  const basaltEstimates = useMemo(
    () => (capacityReady && meta && vramMb > 0 && isBasalt && engineReady
      ? estimateBasaltTiers(meta, { vramMb, vramFreeMb: freeForEstimate, cpuThreads, systemRamMb })
      : []),
    [capacityReady, meta, vramMb, freeForEstimate, cpuThreads, systemRamMb, isBasalt, engineReady],
  );
  const polystrataEstimates = useMemo(
    () => (capacityReady && meta && vramMb > 0 && isPolystrataMode && engineReady
      ? estimatePolystrataTiers(
        meta,
        { vramMb, cpuThreads, systemRamMb },
        ggufEngineKind as PolystrataEngineKind,
        {
          enabled: polyTuningEnabled,
          cacheBias: polyCacheBias,
          tailSkip: polyTailSkip,
          deferRank: polyDeferRank,
        },
      )
      : []),
    [
      capacityReady,
      meta,
      vramMb,
      cpuThreads,
      systemRamMb,
      isPolystrataMode,
      engineReady,
      ggufEngineKind,
      polyTuningEnabled,
      polyCacheBias,
      polyTailSkip,
      polyDeferRank,
    ],
  );
  const allPolyFullyResident = isPolystrataMode
    && polystrataEstimates.length > 0
    && polystrataEstimates.every((estimate) => estimate.fullyResident);
  const ninferEstimates = useMemo(
    () => (capacityReady && meta && vramMb > 0 && isNinfer && engineReady
      ? estimateNinferTiers(meta, { vramMb, cpuThreads, systemRamMb, nvfp4Supported }, engineKind)
      : []),
    [capacityReady, meta, vramMb, cpuThreads, systemRamMb, nvfp4Supported, isNinfer, engineReady, engineKind],
  );
  const chosenCount = (isBasalt ? basaltEstimates : isNinfer ? ninferEstimates : isPolystrataMode ? polystrataEstimates : estimates)
    .filter((estimate) => selected.has(estimate.tier)).length;

  const toggleTier = (tier: EstimateTier) => {
    setSelected((previous) => {
      const next = new Set(previous);
      if (next.has(tier)) next.delete(tier);
      else next.add(tier);
      return next;
    });
  };

  const generate = () => {
    if (isBasalt) {
      const chosen = basaltEstimates.filter((estimate) => selected.has(estimate.tier));
      if (!chosen.length || !basaltEngine) return;
      const base = baseProfile ?? DEFAULT_BASALT_PROFILES[0];
      const pairs = chosen.map((estimate) => ({
        tier: estimate.tier,
        profile: applyBasaltEstimate(
          base,
          estimate,
          uid("profile"),
          autoProfileName("basalt", t(tierKey(estimate.tier, "name"))),
          t(`autoProfile.${museBasalt ? "basaltMuseTier" : "basaltTier"}.${estimate.tier}.desc` as MessageKey),
          basaltEngine.id,
        ),
      }));
      const preferred = pairs.find((pair) => pair.tier === "balanced")?.profile ?? pairs[0].profile;
      onGenerate(pairs.map((pair) => pair.profile), hasDefaultProfile ? undefined : preferred.id);
      return;
    }
    if (isNinfer) {
      const chosen = ninferEstimates.filter((estimate) => selected.has(estimate.tier));
      if (!chosen.length || !activeEngine) return;
      /** 以模型已有的首套预设为模板，保留推理 / 设备标定等设置 */
      const base = baseProfile ?? DEFAULT_NINFER_PROFILES[0];
      const pairs = chosen.map((estimate) => ({
        tier: estimate.tier,
        profile: applyNinferEstimate(
          base,
          estimate,
          uid("profile"),
          autoProfileName(engineKind, t(tierKey(estimate.tier, "name"))),
          t(tierKey(estimate.tier, "desc")),
          activeEngine.id,
        ),
      }));
      const preferred = pairs.find((pair) => pair.tier === "balanced")?.profile ?? pairs[0].profile;
      onGenerate(pairs.map((pair) => pair.profile), hasDefaultProfile ? undefined : preferred.id);
      return;
    }
    if (isPolystrataMode) {
      const chosen = polystrataEstimates.filter((estimate) => selected.has(estimate.tier));
      if (!chosen.length || !activePolyEngine) return;
      const base = baseProfile ?? DEFAULT_PROFILES[0];
      const pairs = chosen.map((estimate) => ({
        tier: estimate.tier,
        profile: applyPolystrataEstimate(
          base,
          estimate,
          uid("profile"),
          autoProfileName(ggufEngineKind, t(tierKey(estimate.tier, "name"))),
          isKvmemPolystrata
            ? t(`autoProfile.polyKvmemTier.${estimate.tier}.desc` as MessageKey)
            : t(tierKey(estimate.tier, "desc")),
          activePolyEngine.id,
        ),
      }));
      const preferred = pairs.find((pair) => pair.tier === "balanced")?.profile ?? pairs[0].profile;
      onGenerate(pairs.map((pair) => pair.profile), hasDefaultProfile ? undefined : preferred.id);
      return;
    }
    const chosen = estimates.filter((estimate) => selected.has(estimate.tier));
    if (!chosen.length || !llamaEngine) return;
    /** 以模型已有的首套预设为模板，保留端口 / 多模态等设置；引擎显式绑定所选 llama.cpp，避免继承 Poly/Ninfer 的引擎 ID */
    const base = baseProfile ?? DEFAULT_PROFILES[0];
    const pairs = chosen.map((estimate) => ({
      tier: estimate.tier,
      profile: applyEstimate(
        base,
        estimate,
        uid("profile"),
        autoProfileName("llamacpp", t(tierKey(estimate.tier, "name"))),
        t(tierKey(estimate.tier, "desc")),
        llamaEngine.id,
      ),
    }));
    const preferred = pairs.find((pair) => pair.tier === "balanced")?.profile ?? pairs[0].profile;
    onGenerate(pairs.map((pair) => pair.profile), hasDefaultProfile ? undefined : preferred.id);
  };

  const weightsGb = meta ? gb(meta.weightsBytes / MIB) : null;
  const kvLayers = meta ? (meta.attentionLayerCount > 0 ? Math.min(meta.attentionLayerCount, meta.blockCount) : meta.blockCount) : 0;
  const kvPerTokenKib = meta ? (2 * meta.headCountKv * meta.headDim * kvLayers * 2) / 1024 : 0;
  const ninferDtypeText = (ninferEstimates.length
    ? [...new Set(ninferEstimates.map((estimate) => estimate.kvDtype))]
    : [ninferDtype, "rk8v4", "int8"]).join(" / ");
  const gpuName = hardware?.gpuName?.trim() || (hardware?.vendor === "nvidia" ? "NVIDIA GPU" : hardware?.vendor === "amd" ? "AMD GPU" : "");
  const vramGbText = vramMb > 0 ? gb(vramMb) : "—";
  const ramGbText = hardware?.systemRamMb ? String(Math.round(hardware.systemRamMb / 1024)) : "—";
  const threadText = cpuThreads > 0 ? String(cpuThreads) : "—";
  const activeLabel = NINFER_ENGINES.find((item) => item.kind === engineKind)?.label ?? "";
  const hasEstimates = isBasalt
    ? basaltEstimates.length > 0
    : isNinfer
      ? ninferEstimates.length > 0
      : isPolystrataMode
        ? polystrataEstimates.length > 0
        : estimates.length > 0;
  /** 加载中的骨架沿用真实档位卡的字段布局（标题 / 说明 / 显存 / 规格行），高度一致才不会在估算返回时跳变 */
  const skeletonSpecKeys = isBasalt
    ? ["specContext", "specKv", "specKvResident", "specReserve", "specResident"]
    : isNinfer
    ? engineKind === "ninfer_kvmem"
      ? ["specContext", "specKv", "specKvBudget", "specHost"]
      : ["specContext", "specKv", "specKvCapacity", "specThreads"]
    : isPolystrataMode
      ? isOriginalPolystrata
        ? ["specContext", "specKv", "specReserve", "specResident", "specExpertTuning"]
        : ["specContext", "specKv", "specKvBudget", "specHost", "specExpertTuning"]
      : ["specContext", "specKv", "specLayers", "specBatch"];

  return (
    <div className="modal-backdrop" onMouseDown={(event) => event.target === event.currentTarget && onClose()}>
      <section className="auto-modal">
        <header>
          <div className="auto-icon-tile"><Sparkles size={19} /></div>
          <div className="auto-head-text">
            <div className="auto-head-tagline">
              <span>{t("autoProfile.tag")}</span>
              <span className={cn("hf-format-pill", isBasalt ? "basalt" : isNinfer ? "ninfer" : "gguf")}>
                {isBasalt ? "BASALT" : isNinfer ? "NINFER" : "GGUF"}
              </span>
            </div>
            <h2 title={modelTitle(model)}>{t("autoProfile.heading", { model: modelTitle(model) })}</h2>
          </div>
          <div className="auto-head-spacer" />
          <button className="ghost-icon" aria-label={t("ariaClose")} onClick={onClose}><X size={18} /></button>
        </header>

        <div className="auto-body">
          <div className="auto-basis">
            <div>
              <div className="auto-cap">{t("autoProfile.modelCap")}</div>
              <div className="auto-main-line">{modelTitle(model)}</div>
              {meta && capacityReady ? (
                <>
                  <div className="auto-sub-line">
                    {t("autoProfile.modelMeta", {
                      params: model.parameters || "—",
                      quant: model.quantization || "—",
                      layers: meta.blockCount,
                      size: weightsGb ?? "—",
                    })}
                  </div>
                  <div className="auto-sub-line">
                    {isNinfer
                      ? t("autoProfile.kvPerTokenTiers", { dtypes: ninferDtypeText })
                      : t("autoProfile.kvPerToken", { kv: kvPerTokenKib.toFixed(0) })}
                  </div>
                </>
              ) : (
                <>
                  <div className="auto-sub-line">—</div>
                  <div className="auto-sub-line">—</div>
                </>
              )}
            </div>
            <div className="auto-hw">
              <div className="auto-cap">{t("autoProfile.hardwareCap")}</div>
              <div className="auto-main-line">
                {gpuName ? t("autoProfile.hardwareLine", { gpu: gpuName, vram: vramGbText }) : t("autoProfile.hardwareUnknown")}
              </div>
              <div className="auto-sub-line auto-vram-row">
                <span>{t("autoProfile.vramLabel")}</span>
                <input
                  type="number"
                  min={1}
                  max={512}
                  step={1}
                  value={vramInput}
                  onChange={(event) => setVramInput(event.target.value)}
                  aria-label={t("autoProfile.vramLabel")}
                />
                <em>GB</em>
              </div>
              <div className="auto-sub-line">{t("autoProfile.hardwareFoot", { ram: ramGbText, threads: threadText })}</div>
            </div>
          </div>

          {/* 引擎选择与硬件无关，先渲染出来，估算返回时不再顶高弹窗 */}
          {isNinfer && (
            <div className="auto-engine">
              <span className="auto-cap">{t("autoProfile.engine")}</span>
              <div className="auto-engine-tabs" role="tablist">
                {NINFER_ENGINES.map((option) => {
                  const engine = engineFor(option.kind);
                  return (
                    <button
                      key={option.kind}
                      type="button"
                      role="tab"
                      aria-selected={engineKind === option.kind}
                      className={cn("auto-engine-tab", engineKind === option.kind && "active", !engine && "disabled")}
                      disabled={!engine}
                      title={engine ? engine.name : t("autoProfile.engineMissing", { engine: option.label })}
                      onClick={() => setEngineKind(option.kind)}
                    >
                      <strong>{option.label}</strong>
                      <small>{engine ? engine.name : t("autoProfile.engineNotInstalled")}</small>
                    </button>
                  );
                })}
              </div>
            </div>
          )}

          {/* GGUF 模型且本机安装了 PolyStrata 引擎时，提供 llama.cpp / PolyStrata 推荐引擎切换 */}
          {!isBasalt && !isNinfer && hasAnyPolyEngine && (
            <div className="auto-engine">
              <span className="auto-cap">{t("autoProfile.engine")}</span>
              <div className="auto-engine-tabs" role="tablist">
                {ggufEngineOptions.map((option) => (
                  <button
                    key={option.kind}
                    type="button"
                    role="tab"
                    aria-selected={ggufEngineKind === option.kind}
                    className={cn("auto-engine-tab", ggufEngineKind === option.kind && "active", !option.engine && "disabled")}
                    disabled={!option.engine}
                    title={option.engine ? option.engine.name : t("autoProfile.engineMissing", { engine: option.label })}
                    onClick={() => setGgufEngineKind(option.kind)}
                  >
                    <strong>{option.label}</strong>
                    <small>{option.engine?.name ?? t("autoProfile.engineNotInstalled")}</small>
                  </button>
                ))}
              </div>
            </div>
          )}

          {/* PolyStrata / KVMem PolyStrata 专家调度加速开关与说明 */}
          {isPolystrataMode && (
            <div className={cn("auto-poly-tuning", (!polyTuningEnabled || allPolyFullyResident) && "off")}>
              <div className="auto-poly-tuning-head">
                <label className="auto-poly-tuning-toggle">
                  <input
                    type="checkbox"
                    checked={polyTuningEnabled && !allPolyFullyResident}
                    disabled={allPolyFullyResident}
                    onChange={(event) => setPolyTuningEnabled(event.target.checked)}
                  />
                  <strong>{t("autoProfile.polyTuningTitle")}</strong>
                  <span className={cn("auto-poly-tuning-badge", polyTuningEnabled && !allPolyFullyResident && "on")}>
                    {allPolyFullyResident
                      ? t("autoProfile.polyTuningBadgeFull")
                      : polyTuningEnabled
                        ? t("autoProfile.polyTuningBadgeOn")
                        : t("autoProfile.polyTuningBadgeOff")}
                  </span>
                </label>
                <div className="auto-poly-tuning-fields">
                  <label title={t("f.polyCacheBiasTooltip")}>
                    <span>{t("f.polyCacheBias")}</span>
                    <input
                      type="number"
                      min={0}
                      max={5}
                      step={0.1}
                      disabled={!polyTuningEnabled || allPolyFullyResident}
                      value={polyCacheBias}
                      onChange={(event) => {
                        const v = Number.parseFloat(event.target.value);
                        setPolyCacheBias(Number.isFinite(v) ? v : 0);
                      }}
                    />
                  </label>
                  <label title={t("f.polyTailSkipTooltip")}>
                    <span>{t("f.polyTailSkip")}</span>
                    <input
                      type="number"
                      min={0}
                      max={16}
                      step={1}
                      disabled={!polyTuningEnabled || allPolyFullyResident}
                      value={polyTailSkip}
                      onChange={(event) => {
                        const v = Number.parseInt(event.target.value, 10);
                        setPolyTailSkip(Number.isFinite(v) ? v : 0);
                      }}
                    />
                  </label>
                  <label title={t("f.polyDeferRankTooltip")}>
                    <span>{t("f.polyDeferRank")}</span>
                    <input
                      type="number"
                      min={-1}
                      max={16}
                      step={1}
                      disabled={!polyTuningEnabled || allPolyFullyResident}
                      value={polyDeferRank}
                      onChange={(event) => {
                        const v = Number.parseInt(event.target.value, 10);
                        setPolyDeferRank(Number.isFinite(v) ? v : -1);
                      }}
                    />
                  </label>
                </div>
              </div>
              <p className="auto-poly-tuning-desc">
                {allPolyFullyResident ? t("autoProfile.polyTuningExplainFull") : t("autoProfile.polyTuningExplain")}
              </p>
            </div>
          )}

          {isNinfer && !engineReady && (
            <div className="auto-hint warn"><AlertTriangle size={14} />{t("autoProfile.engineMissing", { engine: activeLabel })}</div>
          )}
          {isBasalt && !engineReady && (
            <div className="auto-hint warn"><AlertTriangle size={14} />{t("autoProfile.engineMissing", { engine: "Basalt" })}</div>
          )}
          {!isBasalt && !isNinfer && !isPolystrataMode && !engineReady && (
            <div className="auto-hint warn"><AlertTriangle size={14} />{t("autoProfile.engineMissing", { engine: "llama.cpp" })}</div>
          )}

          {loading ? (
            <>
              <div className="auto-section-line">
                <strong>{t("autoProfile.section")}</strong>
              </div>
              <div className="auto-tiers" aria-hidden="true">
                {TIER_ORDER.map((tier, index) => (
                  <div key={tier} className="auto-tier skeleton">
                    <div className="auto-tier-top">
                      <span className="auto-tier-num">{String(index + 1).padStart(2, "0")}</span>
                      <h4>{t(tierKey(tier, "name"))}</h4>
                    </div>
                    <p className="auto-tier-desc">{t(tierKey(tier, "desc"))}</p>
                    <div className="auto-vram-head">
                      <span>{t("autoProfile.vramEstimate")}</span>
                      <span className="auto-skel-line" />
                    </div>
                    <div className="auto-bar"><i style={{ width: "0%" }} /></div>
                    {skeletonSpecKeys.map((key) => (
                      <div className="auto-spec" key={key}>
                        <span>{t(`autoProfile.${key}` as MessageKey)}</span>
                        <span className="auto-skel-line short" />
                      </div>
                    ))}
                    <div className="auto-tier-foot"><span className="auto-skel-line" /></div>
                  </div>
                ))}
              </div>
            </>
          ) : !capacityReady ? (
            <div className="auto-hint warn"><AlertTriangle size={14} />{t("autoProfile.unavailable")}</div>
          ) : vramMb <= 0 ? (
            <div className="auto-hint warn"><AlertTriangle size={14} />{t("autoProfile.noVram")}</div>
          ) : (
            <>
              {hasEstimates ? (
                <>
                  <div className="auto-section-line">
                    <strong>{t("autoProfile.section")}</strong>
                    <em>{t("autoProfile.sectionHint", { selected: chosenCount, total: TIER_ORDER.length })}</em>
                  </div>
                  <div className="auto-tiers">
                    {isBasalt
                      ? basaltEstimates.map((estimate, index) => {
                        const on = selected.has(estimate.tier);
                        const ratio = Math.min(100, Math.round((estimate.totalMb / vramMb) * 100));
                        return (
                          <button type="button" key={estimate.tier} className={cn("auto-tier", on && "on")} onClick={() => toggleTier(estimate.tier)} aria-pressed={on}>
                            <div className="auto-tier-top">
                              <span className="auto-tier-num">{String(index + 1).padStart(2, "0")}</span>
                              <h4>{t(tierKey(estimate.tier, "name"))}</h4>
                              <span className="auto-tier-check">{on && <Check size={11} strokeWidth={3} />}</span>
                            </div>
                            <p className="auto-tier-desc">{t(`autoProfile.${museBasalt ? "basaltMuseTier" : "basaltTier"}.${estimate.tier}.desc` as MessageKey)}</p>
                            <div className="auto-vram-head">
                              <span>{t("autoProfile.vramEstimate")}</span>
                              <b>{`${gb(estimate.totalMb)} / ${gb(vramMb)} GB`}</b>
                            </div>
                            <div className="auto-bar"><i style={{ width: `${ratio}%` }} /></div>
                            <div className="auto-spec"><span>{t("autoProfile.specContext")}</span><b>{estimate.contextSize.toLocaleString()}</b></div>
                            <div className="auto-spec"><span>{t("autoProfile.specKv")}</span><b>{estimate.kvDtype}</b></div>
                            {museBasalt ? (
                              <>
                                <div className="auto-spec">
                                  <span>{t("autoProfile.specDrafter")}</span>
                                  <b>{estimate.basaltDrafter === "off" ? t("autoProfile.basaltDrafterOff") : t("autoProfile.basaltDrafterAuto")}</b>
                                </div>
                                <div className="auto-spec">
                                  <span>{t("autoProfile.specReserve")}</span>
                                  <b>{`${estimate.vramReserveMib} MiB · ${estimate.maxRunning} slot`}</b>
                                </div>
                                <div className="auto-spec">
                                  <span>{t("autoProfile.specMuseVision")}</span>
                                  <b>{t("autoProfile.basaltVisionDynamicShort")}</b>
                                </div>
                              </>
                            ) : (
                              <>
                                <div className="auto-spec">
                                  <span>{t("autoProfile.specKvResident")}</span>
                                  <b>{estimate.basaltKvResident ? estimate.basaltKvResident.toLocaleString() : t("autoProfile.basaltKvFullVram")}</b>
                                </div>
                                <div className="auto-spec">
                                  <span>{t("autoProfile.specPleIo")}</span>
                                  <b>
                                    {estimate.basaltPleIo === "ram"
                                      ? (estimate.pleTableMb > 0
                                        ? `${t("autoProfile.basaltPleRam")} · ${gb(estimate.pleTableMb)}G`
                                        : t("autoProfile.basaltPleRam"))
                                      : (estimate.pleTableMb > 0
                                        ? `${t("autoProfile.basaltPleAuto")} · ${gb(estimate.pleTableMb)}G`
                                        : t("autoProfile.basaltPleAuto"))}
                                  </b>
                                </div>
                                <div className="auto-spec">
                                  <span>{t("autoProfile.specReserve")}</span>
                                  <b>
                                    {estimate.basaltPoolWorkers
                                      ? `${estimate.vramReserveMib} MiB · ${estimate.basaltPoolWorkers}w`
                                      : `${estimate.vramReserveMib} MiB · ${estimate.maxRunning} slots`}
                                  </b>
                                </div>
                                <div className="auto-spec"><span>{t("autoProfile.specResident")}</span><b>{`${estimate.residentPct}%`}</b></div>
                              </>
                            )}
                            <div className={cn("auto-tier-foot", !estimate.fullyResident && estimate.residentPct < 45 && "tight")}>
                              {estimate.fullyResident
                                ? t("autoProfile.polyFullFoot", { reserve: estimate.vramReserveMib })
                                : t("autoProfile.polyResidentFoot", { pct: estimate.residentPct })}
                            </div>
                          </button>
                        );
                      })
                      : isNinfer
                      ? ninferEstimates.map((estimate, index) => {
                        const on = selected.has(estimate.tier);
                        const ratio = Math.min(100, Math.round((estimate.totalMb / vramMb) * 100));
                        const remainingMb = vramMb - estimate.totalMb;
                        return (
                          <button type="button" key={estimate.tier} className={cn("auto-tier", on && "on")} onClick={() => toggleTier(estimate.tier)} aria-pressed={on}>
                            <div className="auto-tier-top">
                              <span className="auto-tier-num">{String(index + 1).padStart(2, "0")}</span>
                              <h4>{t(tierKey(estimate.tier, "name"))}</h4>
                              <span className="auto-tier-check">{on && <Check size={11} strokeWidth={3} />}</span>
                            </div>
                            <p className="auto-tier-desc">{t(tierKey(estimate.tier, "desc"))}</p>
                            <div className="auto-vram-head">
                              <span>{t("autoProfile.vramEstimate")}</span>
                              <b>{`${gb(estimate.totalMb)} / ${gb(vramMb)} GB`}</b>
                            </div>
                            <div className="auto-bar"><i style={{ width: `${ratio}%` }} /></div>
                            <div className="auto-spec"><span>{t("autoProfile.specContext")}</span><b>{estimate.contextSize.toLocaleString()}</b></div>
                            <div className="auto-spec"><span>{t("autoProfile.specKv")}</span><b>{estimate.kvDtype}</b></div>
                            {estimate.engine === "ninfer_kvmem" ? (
                              <>
                                <div className="auto-spec">
                                  <span>{t("autoProfile.specKvBudget")}</span>
                                  <b>{`${estimate.kvmemBudget.toLocaleString()} + ${estimate.kvmemGenReserve.toLocaleString()}`}</b>
                                </div>
                                <div className="auto-spec">
                                  <span>{t("autoProfile.specHost")}</span>
                                  <b>{`${gb(estimate.hostKvMb)} / ${gb(estimate.kvmemHostMib)} GB`}</b>
                                </div>
                              </>
                            ) : (
                              <>
                                <div className="auto-spec"><span>{t("autoProfile.specKvCapacity")}</span><b>{estimate.kvCapacity.toLocaleString()}</b></div>
                                <div className="auto-spec"><span>{t("autoProfile.specThreads")}</span><b>{estimate.threads}</b></div>
                              </>
                            )}
                            <div className={cn("auto-tier-foot", remainingMb <= 1024 && "tight")}>
                              {remainingMb <= 1024
                                ? t("autoProfile.tight", { size: gb(remainingMb) })
                                : t("autoProfile.remaining", { size: gb(remainingMb) })}
                            </div>
                          </button>
                        );
                      })
                      : isPolystrataMode
                      ? polystrataEstimates.map((estimate, index) => {
                        const on = selected.has(estimate.tier);
                        const ratio = Math.min(100, Math.round((estimate.totalMb / vramMb) * 100));
                        return (
                          <button type="button" key={estimate.tier} className={cn("auto-tier", on && "on")} onClick={() => toggleTier(estimate.tier)} aria-pressed={on}>
                            <div className="auto-tier-top">
                              <span className="auto-tier-num">{String(index + 1).padStart(2, "0")}</span>
                              <h4>{t(tierKey(estimate.tier, "name"))}</h4>
                              <span className="auto-tier-check">{on && <Check size={11} strokeWidth={3} />}</span>
                            </div>
                            <p className="auto-tier-desc">
                              {estimate.engine === "polystrata_kvmem"
                                ? t(`autoProfile.polyKvmemTier.${estimate.tier}.desc` as MessageKey)
                                : t(tierKey(estimate.tier, "desc"))}
                            </p>
                            <div className="auto-vram-head">
                              <span>{t("autoProfile.vramEstimate")}</span>
                              <b>{`${gb(estimate.totalMb)} / ${gb(vramMb)} GB`}</b>
                            </div>
                            <div className="auto-bar"><i style={{ width: `${ratio}%` }} /></div>
                            <div className="auto-spec"><span>{t("autoProfile.specContext")}</span><b>{estimate.contextSize.toLocaleString()}</b></div>
                            <div className="auto-spec">
                              <span>{t("autoProfile.specKv")}</span>
                              <b>{estimate.engine === "polystrata_kvmem" ? `${estimate.kvDtype} · MTP ${estimate.draftTokens}` : estimate.kvDtype}</b>
                            </div>
                            {estimate.engine === "polystrata_kvmem" ? (
                              <>
                                <div className="auto-spec">
                                  <span>{t("autoProfile.specKvBudget")}</span>
                                  <b>
                                    {estimate.kvmemSinkTokens > 0
                                      ? `${estimate.kvmemBudget.toLocaleString()} + ${estimate.kvmemGenReserve.toLocaleString()} · ${Math.round(estimate.kvmemSinkTokens / 1024)}K`
                                      : `${estimate.kvmemBudget.toLocaleString()} + ${estimate.kvmemGenReserve.toLocaleString()}`}
                                  </b>
                                </div>
                                <div className="auto-spec">
                                  <span>{t("autoProfile.specHost")}</span>
                                  <b>{`${gb(estimate.kvmemHostMib)} GB`}</b>
                                </div>
                                <div
                                  className="auto-spec"
                                  title="--cache-bias / --tail-skip / --defer-rank"
                                >
                                  <span>{t("autoProfile.specExpertTuning")}</span>
                                  <b>
                                    {estimate.fullyResident
                                      ? t("autoProfile.polyExpertTuningFull")
                                      : (estimate.polyCacheBias > 0 || estimate.polyTailSkip > 0 || estimate.polyDeferRank >= 0)
                                        ? `${estimate.polyCacheBias} / ${estimate.polyTailSkip} / ${estimate.polyDeferRank}`
                                        : t("autoProfile.polyExpertTuningOff")}
                                  </b>
                                </div>
                              </>
                            ) : (
                              <>
                                <div className="auto-spec"><span>{t("autoProfile.specReserve")}</span><b>{`${estimate.vramReserveMib} MiB · ${estimate.threads}`}</b></div>
                                <div className="auto-spec"><span>{t("autoProfile.specResident")}</span><b>{`${estimate.residentPct}%`}</b></div>
                                <div
                                  className="auto-spec"
                                  title="--cache-bias / --tail-skip / --defer-rank"
                                >
                                  <span>{t("autoProfile.specExpertTuning")}</span>
                                  <b>
                                    {estimate.fullyResident
                                      ? t("autoProfile.polyExpertTuningFull")
                                      : (estimate.polyCacheBias > 0 || estimate.polyTailSkip > 0 || estimate.polyDeferRank >= 0)
                                        ? `${estimate.polyCacheBias} / ${estimate.polyTailSkip} / ${estimate.polyDeferRank}`
                                        : t("autoProfile.polyExpertTuningOff")}
                                  </b>
                                </div>
                              </>
                            )}
                            <div className={cn("auto-tier-foot", !estimate.fullyResident && estimate.residentPct < 45 && "tight")}>
                              {estimate.fullyResident
                                ? t("autoProfile.polyFullFoot", { reserve: estimate.vramReserveMib })
                                : t("autoProfile.polyResidentFoot", { pct: estimate.residentPct })}
                            </div>
                          </button>
                        );
                      })
                      : estimates.map((estimate, index) => {
                        const on = selected.has(estimate.tier);
                        const ratio = Math.min(100, Math.round((estimate.totalMb / vramMb) * 100));
                        const remainingGb = (vramMb - estimate.totalMb) / 1024;
                        return (
                          <button type="button" key={estimate.tier} className={cn("auto-tier", on && "on")} onClick={() => toggleTier(estimate.tier)} aria-pressed={on}>
                            <div className="auto-tier-top">
                              <span className="auto-tier-num">{String(index + 1).padStart(2, "0")}</span>
                              <h4>{t(tierKey(estimate.tier, "name"))}</h4>
                              <span className="auto-tier-check">{on && <Check size={11} strokeWidth={3} />}</span>
                            </div>
                            <p className="auto-tier-desc">{t(tierKey(estimate.tier, "desc"))}</p>
                            <div className="auto-vram-head">
                              <span>{t("autoProfile.vramEstimate")}</span>
                              <b>{`${gb(estimate.totalMb)} / ${gb(vramMb)} GB`}</b>
                            </div>
                            <div className="auto-bar"><i style={{ width: `${ratio}%` }} /></div>
                            <div className="auto-spec"><span>{t("autoProfile.specContext")}</span><b>{estimate.contextSize.toLocaleString()}</b></div>
                            <div className="auto-spec"><span>{t("autoProfile.specKv")}</span><b>{estimate.cacheTypeK}</b></div>
                            <div className="auto-spec"><span>{t("autoProfile.specLayers")}</span><b>{`${estimate.gpuLayers} / ${estimate.layerSlots}`}</b></div>
                            <div className="auto-spec"><span>{t("autoProfile.specBatch")}</span><b>{`${estimate.batchSize} / ${estimate.ubatchSize}`}</b></div>
                            <div className={cn("auto-tier-foot", !estimate.fullyOffloaded && "tight")}>
                              {!estimate.fullyOffloaded
                                ? estimate.gpuLayers > 0
                                  ? t("autoProfile.partial", { loaded: estimate.gpuLayers, total: estimate.layerSlots })
                                  : t("autoProfile.none")
                                : remainingGb <= 1
                                  ? t("autoProfile.tight", { size: gb(vramMb - estimate.totalMb) })
                                  : t("autoProfile.remaining", { size: gb(vramMb - estimate.totalMb) })}
                            </div>
                          </button>
                        );
                      })}
                  </div>
                </>
              ) : (isBasalt || isNinfer || isPolystrataMode) && engineReady ? (
                <div className="auto-hint warn"><AlertTriangle size={14} />{t("autoProfile.tooTight")}</div>
              ) : null}
            </>
          )}
        </div>

        <footer>
          <div className="auto-foot-note">
            {isBasalt
              ? t(museBasalt ? "autoProfile.footerNoteBasaltMuse" : "autoProfile.footerNoteBasalt")
              : isNinfer
                ? t("autoProfile.footerNoteNinfer")
                : isKvmemPolystrata
                  ? t("autoProfile.footerNotePolystrataKvmem")
                  : isPolystrataMode
                    ? t("autoProfile.footerNotePolystrata")
                    : t("autoProfile.footerNote")}
          </div>
          <button className="secondary-button" onClick={onClose}>{t("cancel")}</button>
          <button className="primary-button" onClick={generate} disabled={!chosenCount || !engineReady}>
            <Sparkles size={15} />{t("autoProfile.generate", { count: chosenCount })}
          </button>
        </footer>
      </section>
    </div>
  );
}
