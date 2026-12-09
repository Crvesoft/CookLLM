import {
  AlertTriangle,
  ArrowRightLeft,
  Check,
  ChevronDown,
  ChevronUp,
  Download,
  FolderOpen,
  Info,
  Loader2,
  Minimize2,
  Package,
  Search,
  X,
} from "lucide-react";
import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { useI18n } from "../i18n";
import {
  cancelDflash2Download,
  downloadDflash2Drafter,
  onDflash2DownloadProgress,
  pickDirectory,
  pickFiles,
  pickNinferOutputFile,
  revealInFolder,
} from "../tauri";
import type {
  AuxMode,
  ConvertTargetFormat,
  HfModel,
  ModelAsset,
  NinferAuxConfigFetchResult,
  NinferConvertInspection,
  NinferConvertLogEvent,
  NinferConvertOptions,
  NinferConvertProgress,
  NinferConvertResult,
  NinferConverterDownloadProgress,
  NinferConverterStatus,
} from "../types";
import { cn, fileName, formatBytes, modelTitle } from "../utils";

function formatCompactCount(n: number): string {
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(1)}M`;
  if (n >= 1_000) return `${(n / 1_000).toFixed(1)}k`;
  return String(n);
}

function looksLikeQuantRepo(id: string): boolean {
  return /[-_](gguf|ninfer|exl2|mlx|awq|gptq)$/i.test(id.trim());
}

function resolvePresetVisionSource(
  model: ModelAsset,
  selectedProfileId?: string,
): { path: string; profileName: string } | null {
  const defaultProfile =
    model.profiles.find((p) => p.id === model.defaultProfileId) || model.profiles[0];
  if (defaultProfile?.mmprojPath?.trim()) {
    return {
      path: defaultProfile.mmprojPath.trim(),
      profileName: defaultProfile.name,
    };
  }
  if (selectedProfileId) {
    const active = model.profiles.find((p) => p.id === selectedProfileId);
    if (active?.mmprojPath?.trim()) {
      return {
        path: active.mmprojPath.trim(),
        profileName: active.name,
      };
    }
  }
  return null;
}

interface Props {
  model: ModelAsset;
  selectedProfileId?: string;
  minimized: boolean;
  converterStatus: NinferConverterStatus | null;
  downloadingBundle: boolean;
  inspecting: boolean;
  inspection: NinferConvertInspection | null;
  inspectError: string | null;
  fetchingAux: boolean;
  auxFetchResult: NinferAuxConfigFetchResult | null;
  auxFetchError: string | null;
  searchingAux: boolean;
  auxSearchResults: HfModel[];
  auxSearchError: string | null;
  auxSearchQueried: boolean;
  converting: boolean;
  convertProgress: NinferConvertProgress | null;
  convertLogs: NinferConvertLogEvent[];
  convertError: string | null;
  convertResult: NinferConvertResult | null;
  onMinimize: () => void;
  onGoLabBundle?: () => void;
  onClose: () => void;
  onSearchAuxRepos: (query: string, source: "hf" | "ms") => Promise<HfModel[]>;
  onClearAuxSearch: () => void;
  onFetchAux: (repo: string, source: "hf" | "ms") => Promise<NinferAuxConfigFetchResult | null>;
  onStartConvert: (options: NinferConvertOptions, autoImport: boolean) => Promise<NinferConvertResult | null>;
  onCancelConvert: () => void;
}

function defaultOutputPath(ggufPath: string, format: ConvertTargetFormat = "ninfer"): string {
  const norm = ggufPath.trim();
  const slash = Math.max(norm.lastIndexOf("/"), norm.lastIndexOf("\\"));
  const dir = slash >= 0 ? norm.slice(0, slash + 1) : "";
  const file = slash >= 0 ? norm.slice(slash + 1) : norm;
  const stem = file
    .replace(/[-_]\d+[-_]of[-_]\d+\.gguf$/i, "")
    .replace(/\.gguf$/i, "");
  return `${dir}${stem || "model"}.${format === "basalt" ? "basalt" : "ninfer"}`;
}

function swapOutputExt(current: string, format: ConvertTargetFormat): string {
  const trimmed = current.trim();
  if (!trimmed) return "";
  const nextExt = format === "basalt" ? ".basalt" : ".ninfer";
  if (/\.(ninfer|basalt)$/i.test(trimmed)) {
    return trimmed.replace(/\.(ninfer|basalt)$/i, nextExt);
  }
  return `${trimmed}${nextExt}`;
}

export default function ConvertNinferModal({
  model,
  selectedProfileId,
  minimized,
  converterStatus,
  downloadingBundle,
  inspecting,
  inspection,
  inspectError,
  fetchingAux,
  auxFetchResult,
  auxFetchError,
  searchingAux,
  auxSearchResults,
  auxSearchError,
  auxSearchQueried,
  converting,
  convertProgress,
  convertLogs,
  convertError,
  convertResult,
  onMinimize,
  onGoLabBundle,
  onClose,
  onSearchAuxRepos,
  onClearAuxSearch,
  onFetchAux,
  onStartConvert,
  onCancelConvert,
}: Props) {
  const { t } = useI18n();
  const [targetFormat, setTargetFormat] = useState<ConvertTargetFormat>("ninfer");
  const userPickedFormatRef = useRef(false);
  const [auxMode, setAuxMode] = useState<AuxMode>("fetch");
  const [auxRepo, setAuxRepo] = useState("Qwen/Qwen3.8-27B");
  const [auxSource, setAuxSource] = useState<"hf" | "ms">("hf");
  const [localAuxDir, setLocalAuxDir] = useState("");
  const [autoFallback, setAutoFallback] = useState(true);

  const [outputPath, setOutputPath] = useState(() => defaultOutputPath(model.path, "ninfer"));
  const [instanceName, setInstanceName] = useState(() => modelTitle(model));
  const [includeMtp, setIncludeMtp] = useState(true);
  const [proposal, setProposal] = useState(true);
  const [compatBf16, setCompatBf16] = useState(true);
  const [quantizeBf16ProjQ8, setQuantizeBf16ProjQ8] = useState(false);
  const [autoImport, setAutoImport] = useState(true);

  const autoVisionSource = useMemo(
    () => resolvePresetVisionSource(model, selectedProfileId),
    [model, selectedProfileId],
  );
  const userEditedVisionRef = useRef(false);
  const userEditedNgramRef = useRef(false);
  const userEditedDflash2Ref = useRef(false);
  const progressCardRef = useRef<HTMLDivElement | null>(null);
  const advancedCardRef = useRef<HTMLDivElement | null>(null);

  const [showAdvanced, setShowAdvanced] = useState(false);
  const [ngramPath, setNgramPath] = useState(() => model.plePath?.trim() || "");
  const [mtpPath, setMtpPath] = useState("");
  const [visionPath, setVisionPath] = useState(() => autoVisionSource?.path ?? "");
  const [dflash2Path, setDflash2Path] = useState("");
  const [downloadingDflash2, setDownloadingDflash2] = useState(false);
  const [dflash2Progress, setDflash2Progress] = useState<NinferConverterDownloadProgress | null>(null);
  const [dflash2Error, setDflash2Error] = useState<string | null>(null);
  const [sectionsFromPath, setSectionsFromPath] = useState("");
  const [dsparkPath, setDsparkPath] = useState("");
  const [dflyPath, setDflyPath] = useState("");
  const [chatTemplatePath, setChatTemplatePath] = useState("");
  const [recipe, setRecipe] = useState("auto");
  const [showLogs, setShowLogs] = useState(false);
  const logsRef = useRef<HTMLPreElement | null>(null);
  const stickToBottomRef = useRef(true);

  useLayoutEffect(() => {
    if (!showLogs || minimized) return;
    const el = logsRef.current;
    if (!el || !stickToBottomRef.current) return;
    el.scrollTop = el.scrollHeight;
  }, [convertLogs, showLogs, minimized]);

  useEffect(() => {
    if (showAdvanced) {
      requestAnimationFrame(() => {
        advancedCardRef.current?.scrollIntoView({ behavior: "smooth", block: "nearest" });
      });
    }
  }, [showAdvanced]);

  useEffect(() => {
    if (converting) {
      progressCardRef.current?.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
  }, [converting]);

  useEffect(() => {
    let unlisten: (() => void) | undefined;
    void onDflash2DownloadProgress((p) => setDflash2Progress(p)).then((fn) => {
      unlisten = fn;
    });
    return () => {
      unlisten?.();
    };
  }, []);

  useEffect(() => {
    userPickedFormatRef.current = false;
    userEditedVisionRef.current = false;
    userEditedNgramRef.current = false;
    userEditedDflash2Ref.current = false;
    setTargetFormat("ninfer");
    setNgramPath(model.plePath?.trim() || "");
    setMtpPath("");
    setDflash2Path("");
    setDflash2Progress(null);
    setDflash2Error(null);
    setSectionsFromPath("");
    setDsparkPath("");
    setDflyPath("");
    setCompatBf16(true);
    setQuantizeBf16ProjQ8(false);
    setVisionPath(resolvePresetVisionSource(model, selectedProfileId)?.path ?? "");
    setOutputPath(defaultOutputPath(model.path, "ninfer"));
    setInstanceName(modelTitle(model));
  }, [model.id]);

  useEffect(() => {
    if (!userEditedVisionRef.current && autoVisionSource?.path && !visionPath) {
      setVisionPath(autoVisionSource.path);
    }
  }, [autoVisionSource?.path, visionPath]);

  useEffect(() => {
    if (inspection?.recommendedHfRepo) {
      setAuxRepo(inspection.recommendedHfRepo);
    }
    if (inspection && !inspection.hasMtp) {
      setIncludeMtp(false);
    } else if (inspection?.hasMtp) {
      setIncludeMtp(true);
    }
    if (!userEditedNgramRef.current) {
      setNgramPath(model.plePath?.trim() || inspection?.detectedNgramPath?.trim() || "");
    }
    if (!userEditedDflash2Ref.current && inspection?.detectedDflash2Path?.trim()) {
      setDflash2Path(inspection.detectedDflash2Path.trim());
    }
    if (inspection && !userPickedFormatRef.current) {
      const nextFmt: ConvertTargetFormat =
        !inspection.compatible && inspection.basaltCompatible ? "basalt" : "ninfer";
      setTargetFormat(nextFmt);
      setOutputPath((prev) => swapOutputExt(prev || defaultOutputPath(model.path, nextFmt), nextFmt));
    }
  }, [inspection, model.path, model.plePath]);

  useEffect(() => {
    if (minimized) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      if (converting || downloadingBundle || downloadingDflash2) {
        onMinimize();
      } else {
        onClose();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [converting, downloadingBundle, downloadingDflash2, minimized, onClose, onMinimize]);

  const isBasalt = targetFormat === "basalt";
  const activeCompatible = isBasalt
    ? Boolean(inspection?.basaltCompatible)
    : Boolean(inspection?.compatible);
  const activeBlockReason = isBasalt
    ? (inspection?.basaltBlockReason ?? null)
    : (inspection?.blockReason ?? null);
  const activeWarnings = isBasalt
    ? (inspection?.basaltWarnings ?? [])
    : (inspection?.warnings ?? []);
  const needsAuxConfig = !isBasalt || Boolean(inspection?.basaltNeedsHfDir);

  const effectiveAuxDir = useMemo(() => {
    if (auxMode === "fetch") return auxFetchResult?.dir || "";
    if (auxMode === "local") return localAuxDir.trim();
    return "";
  }, [auxMode, auxFetchResult, localAuxDir]);

  const auxReady = useMemo(() => {
    if (!needsAuxConfig) return true;
    if (isBasalt && inspection?.basaltNeedsHfDir) {
      if (auxMode === "fetch") {
        return Boolean(
          auxFetchResult &&
            auxFetchResult.files.includes("config.json") &&
            auxFetchResult.files.includes("LICENSE"),
        );
      }
      if (auxMode === "local") return Boolean(localAuxDir.trim());
      return false;
    }
    if (auxMode === "auto") return Boolean(inspection?.hasTokenizerKv);
    if (auxMode === "fetch") {
      if (!auxFetchResult) return false;
      if (auxFetchResult.missingRequired.length === 0) return true;
      return autoFallback && Boolean(inspection?.hasTokenizerKv);
    }
    return Boolean(localAuxDir.trim());
  }, [
    auxFetchResult,
    auxMode,
    autoFallback,
    inspection?.basaltNeedsHfDir,
    inspection?.hasTokenizerKv,
    isBasalt,
    localAuxDir,
    needsAuxConfig,
  ]);

  const archLower = inspection?.architecture?.toLowerCase() || "";
  const isQwen4Model = archLower === "qwen4exp";
  const isDeepSeek41Model = archLower === "deepseek41";
  const isHy4FlashModel = archLower === "hy_v4_flash";
  const dflash2Repo = inspection?.recommendedDflash2Repo || "RadixArk/Qwen4-35B-A3B-Dflash2";
  const needsQwen4BundleUpgrade = Boolean(
    !isBasalt && isQwen4Model && converterStatus?.ready && converterStatus.supportsQwen4 === false,
  );
  const needsBasaltBundleUpgrade = Boolean(
    isBasalt && converterStatus?.ready && converterStatus.supportsBasalt === false,
  );
  const ngramReady =
    !inspection?.requiresNgram ||
    Boolean(ngramPath.trim()) ||
    (isBasalt && Boolean(sectionsFromPath.trim()));
  const basaltBf16ProjTensors = isBasalt ? (inspection?.basaltBf16ProjTensors ?? []) : [];
  const needsBf16ProjQ8OptIn = basaltBf16ProjTensors.length > 0 && !quantizeBf16ProjQ8;

  const startBlockerReason = useMemo(() => {
    if (convertResult || converting) return null;
    if (inspecting) return t("convert.blockerInspecting");
    if (!activeCompatible) {
      return isBasalt ? t("convert.blockerIncompatibleBasalt") : t("convert.blockerIncompatible");
    }
    if (!converterStatus?.ready) return t("convert.blockerBundle");
    if (needsBasaltBundleUpgrade) return t("convert.blockerBundleBasaltUpgrade");
    if (needsQwen4BundleUpgrade) return t("convert.blockerBundleQwen4Upgrade");
    if (needsAuxConfig) {
      if (auxMode === "fetch" && !auxFetchResult) return t("convert.blockerAuxFetch");
      if (auxMode === "fetch" && !auxReady) return t("convert.blockerAuxIncomplete");
      if (auxMode === "local" && !localAuxDir.trim()) return t("convert.blockerAuxLocal");
      if (auxMode === "auto" && !inspection?.hasTokenizerKv) return t("convert.blockerAuxAuto");
    }
    if (!ngramReady) return t("convert.blockerNgram");
    if (needsBf16ProjQ8OptIn) return t("convert.blockerBf16ProjQ8");
    if (!outputPath.trim()) return t("convert.blockerOutput");
    return null;
  }, [
    activeCompatible,
    auxFetchResult,
    auxMode,
    auxReady,
    convertResult,
    converterStatus?.ready,
    converting,
    inspecting,
    inspection?.hasTokenizerKv,
    isBasalt,
    localAuxDir,
    needsAuxConfig,
    needsBasaltBundleUpgrade,
    needsBf16ProjQ8OptIn,
    needsQwen4BundleUpgrade,
    ngramReady,
    outputPath,
    t,
  ]);

  const canStart = Boolean(
    !inspecting &&
      activeCompatible &&
      converterStatus?.ready &&
      !needsBasaltBundleUpgrade &&
      !needsQwen4BundleUpgrade &&
      ngramReady &&
      !needsBf16ProjQ8OptIn &&
      outputPath.trim() &&
      auxReady &&
      !converting &&
      !downloadingBundle &&
      !downloadingDflash2 &&
      !convertResult,
  );

  const handleSelectFormat = (fmt: ConvertTargetFormat) => {
    if (converting || fmt === targetFormat) return;
    userPickedFormatRef.current = true;
    setTargetFormat(fmt);
    setOutputPath((prev) => swapOutputExt(prev || defaultOutputPath(model.path, fmt), fmt));
  };

  const handleBrowseOutput = async () => {
    const slash = Math.max(outputPath.lastIndexOf("/"), outputPath.lastIndexOf("\\"));
    const dir = slash >= 0 ? outputPath.slice(0, slash) : undefined;
    const name = slash >= 0 ? outputPath.slice(slash + 1) : outputPath;
    const fallbackName = isBasalt ? "model.basalt" : "model.ninfer";
    const chosen = await pickNinferOutputFile(name || fallbackName, dir, targetFormat);
    if (chosen) setOutputPath(chosen);
  };

  const handlePickLocalAux = async () => {
    const dir = await pickDirectory();
    if (dir) setLocalAuxDir(dir);
  };

  const handlePickNgram = async () => {
    const picked = await pickFiles(["gguf"]);
    if (picked[0]?.path) {
      userEditedNgramRef.current = true;
      setNgramPath(picked[0].path);
    }
  };

  const handlePickMtp = async () => {
    const picked = await pickFiles(["gguf"]);
    if (picked[0]?.path) setMtpPath(picked[0].path);
  };

  const handlePickVision = async () => {
    const picked = await pickFiles(["gguf"]);
    if (picked[0]?.path) {
      userEditedVisionRef.current = true;
      setVisionPath(picked[0].path);
    }
  };

  const handlePickDflash2 = async () => {
    const picked = await pickFiles(["gguf", "safetensors"]);
    if (picked[0]?.path) {
      userEditedDflash2Ref.current = true;
      setDflash2Path(picked[0].path);
    }
  };

  const handlePickDflash2Dir = async () => {
    const dir = await pickDirectory();
    if (dir) {
      userEditedDflash2Ref.current = true;
      setDflash2Error(null);
      setDflash2Path(dir);
    }
  };

  const handleFetchDflash2 = async () => {
    if (downloadingDflash2 || converting) return;
    setDownloadingDflash2(true);
    setDflash2Error(null);
    setDflash2Progress({ phase: "download", percent: 0, downloaded: 0, total: 0, speedBps: 0, message: "" });
    try {
      const res = await downloadDflash2Drafter(dflash2Repo, "hf");
      userEditedDflash2Ref.current = true;
      setDflash2Path(res.dir);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      if (!msg.startsWith("[COOKLLM_CANCELLED]") && !msg.includes("下载已取消")) {
        setDflash2Error(msg);
      }
      setDflash2Progress(null);
    } finally {
      setDownloadingDflash2(false);
    }
  };

  const handleCancelDflash2 = () => {
    setDflash2Progress(null);
    void cancelDflash2Download().catch(() => undefined);
  };

  const handlePickTemplate = async () => {
    const picked = await pickFiles(["jinja", "txt"]);
    if (picked[0]?.path) setChatTemplatePath(picked[0].path);
  };

  const handlePickSectionsFrom = async () => {
    const picked = await pickFiles(["basalt"]);
    if (picked[0]?.path) setSectionsFromPath(picked[0].path);
  };

  const handlePickDspark = async () => {
    const picked = await pickFiles(["gguf"]);
    if (picked[0]?.path) setDsparkPath(picked[0].path);
  };

  const handlePickDfly = async () => {
    const picked = await pickFiles(["safetensors"]);
    if (picked[0]?.path) setDflyPath(picked[0].path);
  };

  const handleStart = async () => {
    if (!canStart) return;
    stickToBottomRef.current = true;
    setShowLogs(true);
    await onStartConvert(
      {
        ggufPath: model.path,
        outputPath: outputPath.trim(),
        instanceName: instanceName.trim() || undefined,
        auxDir: needsAuxConfig ? effectiveAuxDir || undefined : undefined,
        autoReconstruct: !isBasalt && Boolean(inspection?.hasTokenizerKv) && (auxMode === "auto" || autoFallback),
        includeMtp: !isBasalt && includeMtp,
        ngramPath: ngramPath.trim() || undefined,
        mtpPath: !isBasalt ? mtpPath.trim() || undefined : undefined,
        visionPath: !(isBasalt && sectionsFromPath.trim()) ? visionPath.trim() || undefined : undefined,
        dflash2Path:
          (!isBasalt || (isQwen4Model && !sectionsFromPath.trim()))
            ? dflash2Path.trim() || undefined
            : undefined,
        chatTemplatePath: !isBasalt ? chatTemplatePath.trim() || undefined : undefined,
        proposal: !isBasalt && proposal,
        recipe: !isBasalt && recipe !== "auto" ? recipe : undefined,
        targetFormat,
        sectionsFromPath: isBasalt ? sectionsFromPath.trim() || undefined : undefined,
        compatBf16: isBasalt ? compatBf16 : false,
        quantizeBf16ProjQ8: isBasalt && quantizeBf16ProjQ8,
        dsparkPath: isBasalt && isDeepSeek41Model ? dsparkPath.trim() || undefined : undefined,
        dflyPath: isBasalt && isHy4FlashModel && !sectionsFromPath.trim() ? dflyPath.trim() || undefined : undefined,
      },
      autoImport,
    );
  };

  const fullMetaTooltip = inspection
    ? t("convert.metaSummary", {
        arch: inspection.architecture || "—",
        layers: inspection.blockCount,
        hidden: inspection.hiddenSize,
        heads: inspection.attentionHeads,
        kvHeads: inspection.kvHeads,
        tensors: inspection.tensorCount,
      })
    : undefined;

  const headerSubtitle = useMemo(() => {
    const parts: string[] = [modelTitle(model)];
    if (inspection) {
      if (inspection.architecture) parts.push(inspection.architecture);
      if (inspection.blockCount > 0) parts.push(`${inspection.blockCount}L`);
      if (inspection.isMoe && (inspection.expertCount ?? 0) > 0) {
        parts.push(t("convert.moeExpertsShort", { count: inspection.expertCount ?? 0 }));
      }
      if (inspection.splitInfo) {
        parts.push(
          t("convert.splitSummary", {
            found: inspection.splitInfo.found,
            total: inspection.splitInfo.total,
          }),
        );
      }
    }
    return parts.join(" · ");
  }, [inspection, model, t]);

  const sectionsFromActive = isBasalt && Boolean(sectionsFromPath.trim());
  const attachStats = useMemo(() => {
    if (!inspection) return { ready: 0, total: 0 };
    let total = 1; // vision
    let ready = visionPath.trim() || sectionsFromActive ? 1 : 0;
    if (inspection.requiresNgram) {
      total += 1;
      if (ngramPath.trim() || sectionsFromActive) ready += 1;
    }
    if (isBasalt && isQwen4Model) {
      total += 1;
      if (dflash2Path.trim() || sectionsFromActive) ready += 1;
    } else if (isBasalt && isDeepSeek41Model) {
      total += 1;
      if (dsparkPath.trim() || sectionsFromActive) ready += 1;
    } else if (isBasalt && isHy4FlashModel) {
      total += 1;
      if (dflyPath.trim() || sectionsFromActive) ready += 1;
    } else if (!isBasalt && inspection.hasMtp) {
      total += 1;
      if (includeMtp) ready += 1;
    }
    return { ready, total };
  }, [
    dflash2Path,
    dflyPath,
    dsparkPath,
    includeMtp,
    inspection,
    isBasalt,
    isDeepSeek41Model,
    isHy4FlashModel,
    isQwen4Model,
    ngramPath,
    sectionsFromActive,
    visionPath,
  ]);

  return (
    <div
      className={cn("modal-backdrop", minimized && "is-minimized")}
      onMouseDown={(e) => {
        if (e.target !== e.currentTarget) return;
        if (converting || downloadingBundle || downloadingDflash2) {
          onMinimize();
        } else {
          onClose();
        }
      }}
    >
      <section className="convert-modal convert-modal-a" role="dialog" aria-modal="true">
        <header>
          <div className="convert-icon-tile">
            <ArrowRightLeft size={18} />
          </div>
          <div className="auto-head-text">
            <div className="convert-head-title-row">
              <h2>{t("convert.modalTitle")}</h2>
              <span className="convert-format-tag">
                {isBasalt ? "GGUF → BASALT" : "GGUF → NINFER"}
              </span>
            </div>
            <span className="convert-head-sub" title={fullMetaTooltip || modelTitle(model)}>
              {headerSubtitle}
            </span>
          </div>
          <div className="auto-head-spacer" />
          <button
            type="button"
            className="secondary-button compact convert-collapse-btn"
            onClick={onMinimize}
            title={t("convert.minimizeHint")}
          >
            <Minimize2 size={13} />
            {t("convert.minimize")}
          </button>
          <button
            className="ghost-icon"
            aria-label={t("ariaClose")}
            disabled={converting || downloadingBundle || downloadingDflash2}
            onClick={onClose}
          >
            <X size={18} />
          </button>
        </header>

        <div className="convert-body">
          {/* 1. 目标格式双卡片 */}
          <div className="convert-format-cards" role="tablist" aria-label={t("convert.targetFormatLabel")}>
            <button
              type="button"
              role="tab"
              aria-selected={!isBasalt}
              className={cn("convert-format-card", !isBasalt && "active")}
              disabled={converting}
              onClick={() => handleSelectFormat("ninfer")}
            >
              <div className="convert-format-card-top">
                <span className="convert-format-card-name">
                  NInfer <code>.ninfer</code>
                </span>
                {inspecting ? (
                  <span className="convert-pill neutral">
                    <Loader2 size={10} className="spin" />
                  </span>
                ) : inspection?.compatible ? (
                  <span className="convert-pill ok">
                    <Check size={10} />
                    {t("convert.formatCompatOk")}
                  </span>
                ) : (
                  <span className="convert-pill err">
                    <AlertTriangle size={10} />
                    {t("convert.formatCompatNo")}
                  </span>
                )}
              </div>
              <span className="convert-format-card-desc">{t("convert.formatNinferDesc")}</span>
            </button>

            <button
              type="button"
              role="tab"
              aria-selected={isBasalt}
              className={cn("convert-format-card", isBasalt && "active")}
              disabled={converting}
              onClick={() => handleSelectFormat("basalt")}
            >
              <div className="convert-format-card-top">
                <span className="convert-format-card-name">
                  Basalt <code>.basalt</code>
                </span>
                {inspecting ? (
                  <span className="convert-pill neutral">
                    <Loader2 size={10} className="spin" />
                  </span>
                ) : inspection?.basaltCompatible ? (
                  <span className="convert-pill ok">
                    <Check size={10} />
                    {t("convert.formatCompatOk")}
                  </span>
                ) : (
                  <span className="convert-pill err">
                    <AlertTriangle size={10} />
                    {t("convert.formatCompatNo")}
                  </span>
                )}
              </div>
              <span className="convert-format-card-desc">{t("convert.formatBasaltDesc")}</span>
            </button>
          </div>

          {!converterStatus?.ready && (
            <div className="convert-alert warn convert-alert-inline">
              <Package size={14} />
              <span style={{ flex: 1 }}>{t("convert.bundleMissingModalHint")}</span>
              <button
                type="button"
                className="convert-inline-link"
                onClick={() => (onGoLabBundle ? onGoLabBundle() : onMinimize())}
              >
                {t("convert.bundleGoInstall")}
              </button>
            </div>
          )}

          {needsBasaltBundleUpgrade && (
            <div className="convert-alert warn convert-alert-inline">
              <Package size={14} />
              <span style={{ flex: 1 }}>{t("convert.bundleBasaltUpgradeHint")}</span>
              <button
                type="button"
                className="convert-inline-link"
                onClick={() => (onGoLabBundle ? onGoLabBundle() : onMinimize())}
              >
                {t("convert.bundleGoUpgrade")}
              </button>
            </div>
          )}

          {needsQwen4BundleUpgrade && (
            <div className="convert-alert warn convert-alert-inline">
              <Package size={14} />
              <span style={{ flex: 1 }}>{t("convert.bundleQwen4UpgradeHint")}</span>
              <button
                type="button"
                className="convert-inline-link"
                onClick={() => (onGoLabBundle ? onGoLabBundle() : onMinimize())}
              >
                {t("convert.bundleGoUpgrade")}
              </button>
            </div>
          )}

          {inspectError && <div className="convert-alert">{inspectError}</div>}
          {activeBlockReason && <div className="convert-alert">{activeBlockReason}</div>}
          {activeWarnings.map((w) => (
            <div key={w} className="convert-alert warn">
              {w}
            </div>
          ))}

          {/* 2. 关键待确认项：NInfer 配置文件来源 / Basalt BF16->Q8_0 兼容确认 */}
          {activeCompatible && inspection && needsAuxConfig && (
            <div className="convert-card">
              <div className="convert-card-head">
                <div className="convert-step-title">
                  <h3>{t("convert.auxTitle")}</h3>
                  {auxReady && (
                    <span className="convert-pill ok">
                      <Check size={11} />
                      {t("convert.auxReadyTag")}
                    </span>
                  )}
                </div>
                <div className="convert-seg" role="tablist">
                  <button
                    type="button"
                    role="tab"
                    aria-selected={auxMode === "fetch"}
                    className={cn(auxMode === "fetch" && "active")}
                    disabled={converting}
                    onClick={() => setAuxMode("fetch")}
                  >
                    {t("convert.auxModeFetch")}
                  </button>
                  {!(isBasalt && inspection.basaltNeedsHfDir) && (
                    <button
                      type="button"
                      role="tab"
                      aria-selected={auxMode === "auto"}
                      className={cn(auxMode === "auto" && "active")}
                      disabled={converting}
                      onClick={() => setAuxMode("auto")}
                    >
                      {t("convert.auxModeAuto")}
                    </button>
                  )}
                  <button
                    type="button"
                    role="tab"
                    aria-selected={auxMode === "local"}
                    className={cn(auxMode === "local" && "active")}
                    disabled={converting}
                    onClick={() => setAuxMode("local")}
                  >
                    {t("convert.auxModeLocal")}
                  </button>
                </div>
              </div>

              {auxMode === "fetch" && (
                <>
                  <div className="convert-row">
                    <div className="convert-seg">
                      <button
                        type="button"
                        className={cn(auxSource === "hf" && "active")}
                        disabled={searchingAux || fetchingAux || converting}
                        onClick={() => {
                          setAuxSource("hf");
                          onClearAuxSearch();
                        }}
                      >
                        HuggingFace
                      </button>
                      <button
                        type="button"
                        className={cn(auxSource === "ms" && "active")}
                        disabled={searchingAux || fetchingAux || converting}
                        onClick={() => {
                          setAuxSource("ms");
                          onClearAuxSearch();
                        }}
                      >
                        ModelScope
                      </button>
                    </div>
                    <input
                      className="convert-input"
                      value={auxRepo}
                      onChange={(e) => setAuxRepo(e.target.value)}
                      onKeyDown={(e) => {
                        if (e.key !== "Enter") return;
                        e.preventDefault();
                        const q = auxRepo.trim();
                        if (!q) return;
                        if (q.includes("/") && !q.includes(" ")) {
                          void onFetchAux(q, auxSource);
                        } else {
                          void onSearchAuxRepos(q, auxSource);
                        }
                      }}
                      placeholder={t("convert.auxRepoPlaceholder")}
                      disabled={fetchingAux || converting}
                    />
                    <button
                      type="button"
                      className="secondary-button compact"
                      disabled={searchingAux || fetchingAux || converting || !auxRepo.trim()}
                      onClick={() => void onSearchAuxRepos(auxRepo, auxSource)}
                    >
                      {searchingAux ? <Loader2 size={12} className="spin" /> : <Search size={12} />}
                      {searchingAux ? t("convert.auxSearching") : t("convert.auxSearchBtn")}
                    </button>
                    <button
                      type="button"
                      className={cn(auxFetchResult ? "secondary-button compact" : "primary-button compact")}
                      disabled={fetchingAux || converting || !auxRepo.trim()}
                      onClick={() => void onFetchAux(auxRepo, auxSource)}
                    >
                      {fetchingAux ? <Loader2 size={12} className="spin" /> : <Download size={12} />}
                      {fetchingAux ? t("convert.auxFetching") : t("convert.auxFetchBtn")}
                    </button>
                  </div>

                  {auxSearchError && <div className="convert-alert">{auxSearchError}</div>}

                  {(auxSearchResults.length > 0 || (auxSearchQueried && !searchingAux && !auxSearchError)) && (
                    <div className="convert-search-box">
                      <div className="convert-search-head">
                        <span>{t("convert.auxSearchResults", { count: auxSearchResults.length })}</span>
                        <button
                          type="button"
                          className="convert-inline-link"
                          onClick={onClearAuxSearch}
                        >
                          {t("convert.auxSearchCollapse")}
                        </button>
                      </div>
                      {auxSearchResults.length === 0 ? (
                        <div className="convert-search-empty">{t("convert.auxSearchEmpty")}</div>
                      ) : (
                        <div className="convert-search-list">
                          {auxSearchResults.map((item) => {
                            const selected = auxRepo.trim().toLowerCase() === item.id.toLowerCase();
                            const quantRepo = looksLikeQuantRepo(item.id);
                            return (
                              <button
                                key={item.id}
                                type="button"
                                className={cn("convert-search-item", selected && "active")}
                                disabled={fetchingAux || converting}
                                onClick={() => setAuxRepo(item.id)}
                              >
                                <span className="convert-search-id">
                                  <span title={item.id}>{item.id}</span>
                                  {quantRepo && (
                                    <span className="convert-pill neutral">{t("convert.auxRepoQuantTag")}</span>
                                  )}
                                </span>
                                <span className="convert-search-meta">
                                  {item.downloads > 0 && <span>↓{formatCompactCount(item.downloads)}</span>}
                                  {item.likes > 0 && <span>♥{formatCompactCount(item.likes)}</span>}
                                  {selected && <Check size={12} />}
                                </span>
                              </button>
                            );
                          })}
                        </div>
                      )}
                    </div>
                  )}

                  {auxFetchError && <div className="convert-alert">{auxFetchError}</div>}

                  {auxFetchResult && (
                    <div className="convert-aux-feedback">
                      <div
                        className="convert-alert ok convert-alert-inline"
                        title={auxFetchResult.files.join(", ")}
                      >
                        <Check size={14} />
                        <div className="convert-aux-summary-text">
                          <strong>
                            {auxFetchResult.repo
                              ? t("convert.auxFetchedFrom", {
                                  count: auxFetchResult.files.length,
                                  repo: auxFetchResult.repo,
                                })
                              : t("convert.auxFetched", { count: auxFetchResult.files.length })}
                          </strong>
                          <span className="convert-aux-files-inline">
                            {auxFetchResult.files.join(", ")}
                          </span>
                        </div>
                      </div>
                      {auxFetchResult.missingRequired.length > 0 && (
                        <div className="convert-alert warn convert-alert-inline">
                          <AlertTriangle size={14} />
                          <span>
                            {autoFallback && inspection.hasTokenizerKv
                              ? t("convert.auxMissing", {
                                  files: auxFetchResult.missingRequired.join(", "),
                                })
                              : inspection.hasTokenizerKv
                                ? t("convert.auxMissingNeedFallback", {
                                    files: auxFetchResult.missingRequired.join(", "),
                                  })
                                : t("convert.auxMissingFatal", {
                                    files: auxFetchResult.missingRequired.join(", "),
                                  })}
                          </span>
                        </div>
                      )}
                    </div>
                  )}
                </>
              )}

              {auxMode === "auto" && (
                <>
                  <p className="convert-hint">{t("convert.auxAutoHint")}</p>
                  {!inspection.hasTokenizerKv && (
                    <div className="convert-alert">{t("convert.auxAutoNoTok")}</div>
                  )}
                </>
              )}

              {auxMode === "local" && (
                <div className="convert-row">
                  <input
                    className="convert-input"
                    value={localAuxDir}
                    onChange={(e) => setLocalAuxDir(e.target.value)}
                    placeholder={t("convert.auxLocalHint")}
                    disabled={converting}
                  />
                  <button
                    type="button"
                    className="secondary-button compact"
                    disabled={converting}
                    onClick={() => void handlePickLocalAux()}
                  >
                    <FolderOpen size={12} />
                    {t("convert.auxPickLocal")}
                  </button>
                </div>
              )}

              {auxMode !== "auto" && !(isBasalt && inspection.basaltNeedsHfDir) && (
                <label
                  className="convert-check"
                  title={!inspection.hasTokenizerKv ? t("convert.auxAutoNoTok") : undefined}
                >
                  <input
                    type="checkbox"
                    checked={Boolean(inspection.hasTokenizerKv && autoFallback)}
                    disabled={converting || !inspection.hasTokenizerKv}
                    onChange={(e) => setAutoFallback(e.target.checked)}
                  />
                  {t("convert.auxAutoFallback")}
                </label>
              )}
            </div>
          )}

          {activeCompatible && inspection && isBasalt && basaltBf16ProjTensors.length > 0 && (
            <label className={cn("convert-q8-compat-box", quantizeBf16ProjQ8 && "checked")}>
              <div className="convert-q8-compat-head">
                <div className="convert-q8-compat-title">
                  <input
                    type="checkbox"
                    checked={quantizeBf16ProjQ8}
                    disabled={converting}
                    onChange={(e) => setQuantizeBf16ProjQ8(e.target.checked)}
                  />
                  <strong>
                    {t("convert.quantizeBf16ProjQ8", { count: basaltBf16ProjTensors.length })}
                  </strong>
                </div>
                <span className={cn("convert-pill", quantizeBf16ProjQ8 ? "ok" : "warn")}>
                  {quantizeBf16ProjQ8 ? t("convert.q8ConfirmedBadge") : t("convert.q8PendingBadge")}
                </span>
              </div>
              <p className="convert-q8-compat-note">
                {t("convert.quantizeBf16ProjQ8Drawbacks")}
              </p>
            </label>
          )}

          {/* 3. 附件自动装配清单（取代 5 根参差不齐的长路径输入框） */}
          {activeCompatible && inspection && (
            <div className="convert-attach-card">
              <div className="convert-attach-head">
                <h3>{t("convert.attachListTitle")}</h3>
                <span className="convert-attach-summary">
                  {t("convert.attachListSummary", { ready: attachStats.ready, total: attachStats.total })}
                </span>
              </div>

              <div className="convert-attach-list">
                {inspection.requiresNgram && (
                  <div className="convert-attach-row">
                    <div className="convert-attach-info">
                      <div className="convert-attach-title">
                        <span>{t("convert.attachNgramLabel")}</span>
                        {sectionsFromActive && !ngramPath.trim() ? (
                          <span className="convert-pill neutral">{t("convert.attachFromBase")}</span>
                        ) : ngramPath.trim() ? (
                          <span className="convert-pill ok">
                            <Check size={10} />
                            {inspection.detectedNgramPath && ngramPath.trim() === inspection.detectedNgramPath
                              ? t("convert.ngramAutoDetected")
                              : t("convert.attachSelected")}
                          </span>
                        ) : (
                          <span className="convert-pill warn">{t("convert.attachRequired")}</span>
                        )}
                      </div>
                      <span
                        className={cn("convert-attach-file", !ngramPath.trim() && "empty")}
                        title={ngramPath || undefined}
                      >
                        {ngramPath.trim()
                          ? fileName(ngramPath.trim())
                          : sectionsFromActive
                            ? t("convert.visionDisabledBySections")
                            : t("convert.ngramPlaceholder")}
                      </span>
                    </div>
                    <div className="convert-attach-actions">
                      <button
                        type="button"
                        className="secondary-button compact"
                        disabled={converting}
                        onClick={() => void handlePickNgram()}
                      >
                        {ngramPath.trim() ? t("convert.browse") : t("convert.attachPick")}
                      </button>
                      {ngramPath.trim() && (
                        <button
                          type="button"
                          className="convert-link-btn"
                          disabled={converting}
                          onClick={() => {
                            userEditedNgramRef.current = true;
                            setNgramPath("");
                          }}
                        >
                          {t("convert.clear")}
                        </button>
                      )}
                    </div>
                  </div>
                )}

                {/* 视觉投影模型 (mmproj) */}
                <div className="convert-attach-row">
                  <div className="convert-attach-info">
                    <div className="convert-attach-title">
                      <span>{t("convert.attachVisionLabel")}</span>
                      {sectionsFromActive ? (
                        <span className="convert-pill neutral">{t("convert.attachFromBase")}</span>
                      ) : visionPath.trim() ? (
                        <span className="convert-pill ok">
                          <Check size={10} />
                          {autoVisionSource && visionPath.trim() === autoVisionSource.path
                            ? t("convert.visionAutoLinked", { preset: autoVisionSource.profileName })
                            : t("convert.attachSelected")}
                        </span>
                      ) : (
                        <span className="convert-pill neutral">{t("convert.attachOptional")}</span>
                      )}
                    </div>
                    <span
                      className={cn("convert-attach-file", !visionPath.trim() && "empty")}
                      title={visionPath || undefined}
                    >
                      {sectionsFromActive
                        ? t("convert.visionDisabledBySections")
                        : visionPath.trim()
                          ? fileName(visionPath.trim())
                          : t("convert.attachVisionEmpty")}
                    </span>
                  </div>
                  <div className="convert-attach-actions">
                    <button
                      type="button"
                      className="secondary-button compact"
                      disabled={converting || sectionsFromActive}
                      onClick={() => void handlePickVision()}
                    >
                      {visionPath.trim() ? t("convert.browse") : t("convert.attachPick")}
                    </button>
                    {visionPath.trim() && !sectionsFromActive && (
                      <button
                        type="button"
                        className="convert-link-btn"
                        disabled={converting}
                        onClick={() => {
                          userEditedVisionRef.current = true;
                          setVisionPath("");
                        }}
                      >
                        {t("convert.clear")}
                      </button>
                    )}
                  </div>
                </div>

                {/* Basalt Qwen4 DFlash 2 投机草稿 */}
                {isBasalt && isQwen4Model && (
                  <div className="convert-attach-row-wrap">
                    <div className="convert-attach-row">
                      <div className="convert-attach-info">
                        <div className="convert-attach-title">
                          <span>{t("convert.attachDflash2Label")}</span>
                          {sectionsFromActive ? (
                            <span className="convert-pill neutral">{t("convert.attachFromBase")}</span>
                          ) : dflash2Path.trim() ? (
                            <span className="convert-pill ok">
                              <Check size={10} />
                              {t("convert.dflash2Cached")}
                            </span>
                          ) : (
                            <span className="convert-pill warn">{t("convert.attachRecommended")}</span>
                          )}
                        </div>
                        <span
                          className={cn("convert-attach-file", !dflash2Path.trim() && "empty")}
                          title={dflash2Path || dflash2Repo}
                        >
                          {sectionsFromActive
                            ? t("convert.visionDisabledBySections")
                            : dflash2Path.trim()
                              ? fileName(dflash2Path.trim())
                              : t("convert.attachDflash2Empty")}
                        </span>
                      </div>
                      <div className="convert-attach-actions">
                        <button
                          type="button"
                          className="secondary-button compact"
                          disabled={converting || downloadingDflash2 || sectionsFromActive}
                          onClick={() => void handlePickDflash2Dir()}
                        >
                          <FolderOpen size={12} />
                          {t("convert.dflash2PickDir")}
                        </button>
                        {downloadingDflash2 ? (
                          <button
                            type="button"
                            className="secondary-button compact"
                            onClick={handleCancelDflash2}
                          >
                            {t("convert.cancelDownload")}
                          </button>
                        ) : (
                          <button
                            type="button"
                            className={cn(dflash2Path.trim() ? "secondary-button compact" : "primary-button compact")}
                            disabled={converting || sectionsFromActive}
                            title={dflash2Repo}
                            onClick={() => void handleFetchDflash2()}
                          >
                            <Download size={12} />
                            {t("convert.dflash2FetchBtn")}
                          </button>
                        )}
                        {dflash2Path.trim() && !downloadingDflash2 && !sectionsFromActive && (
                          <button
                            type="button"
                            className="convert-link-btn"
                            disabled={converting}
                            onClick={() => {
                              userEditedDflash2Ref.current = true;
                              setDflash2Path("");
                            }}
                          >
                            {t("convert.clear")}
                          </button>
                        )}
                      </div>
                    </div>
                    {downloadingDflash2 && dflash2Progress && (
                      <div className="convert-attach-sub">
                        <div className="convert-progress-wrap">
                          <div className="convert-progress-bar">
                            <div style={{ width: `${Math.min(100, dflash2Progress.percent)}%` }} />
                          </div>
                          <div className="convert-progress-meta">
                            <span>{dflash2Progress.message || t("convert.dflash2Fetching")}</span>
                            <span>
                              {dflash2Progress.speedBps > 0
                                ? `${formatBytes(dflash2Progress.speedBps)}/s · ${dflash2Progress.percent}%`
                                : `${dflash2Progress.percent}%`}
                            </span>
                          </div>
                        </div>
                      </div>
                    )}
                    {dflash2Error && (
                      <div className="convert-attach-sub">
                        <div className="convert-alert">{dflash2Error}</div>
                      </div>
                    )}
                  </div>
                )}

                {/* Basalt DeepSeek-V4.1 DSpark 草稿 */}
                {isBasalt && isDeepSeek41Model && (
                  <div className="convert-attach-row">
                    <div className="convert-attach-info">
                      <div className="convert-attach-title">
                        <span>{t("convert.dsparkPath")}</span>
                        {sectionsFromActive ? (
                          <span className="convert-pill neutral">{t("convert.attachFromBase")}</span>
                        ) : dsparkPath.trim() ? (
                          <span className="convert-pill ok">
                            <Check size={10} />
                            {t("convert.attachSelected")}
                          </span>
                        ) : (
                          <span className="convert-pill neutral">{t("convert.attachOptional")}</span>
                        )}
                      </div>
                      <span
                        className={cn("convert-attach-file", !dsparkPath.trim() && "empty")}
                        title={dsparkPath || undefined}
                      >
                        {sectionsFromActive
                          ? t("convert.visionDisabledBySections")
                          : dsparkPath.trim()
                            ? fileName(dsparkPath.trim())
                            : t("convert.dsparkPlaceholder")}
                      </span>
                    </div>
                    <div className="convert-attach-actions">
                      <button
                        type="button"
                        className="secondary-button compact"
                        disabled={converting || sectionsFromActive}
                        onClick={() => void handlePickDspark()}
                      >
                        {dsparkPath.trim() ? t("convert.browse") : t("convert.attachPick")}
                      </button>
                      {dsparkPath.trim() && !sectionsFromActive && (
                        <button
                          type="button"
                          className="convert-link-btn"
                          disabled={converting}
                          onClick={() => setDsparkPath("")}
                        >
                          {t("convert.clear")}
                        </button>
                      )}
                    </div>
                  </div>
                )}

                {/* Basalt Hy4-flash DFly 2 草稿 */}
                {isBasalt && isHy4FlashModel && (
                  <div className="convert-attach-row">
                    <div className="convert-attach-info">
                      <div className="convert-attach-title">
                        <span>{t("convert.dflyPath")}</span>
                        {sectionsFromActive ? (
                          <span className="convert-pill neutral">{t("convert.attachFromBase")}</span>
                        ) : dflyPath.trim() ? (
                          <span className="convert-pill ok">
                            <Check size={10} />
                            {t("convert.attachSelected")}
                          </span>
                        ) : (
                          <span className="convert-pill neutral">{t("convert.attachOptional")}</span>
                        )}
                      </div>
                      <span
                        className={cn("convert-attach-file", !dflyPath.trim() && "empty")}
                        title={dflyPath || undefined}
                      >
                        {sectionsFromActive
                          ? t("convert.visionDisabledBySections")
                          : dflyPath.trim()
                            ? fileName(dflyPath.trim())
                            : t("convert.dflyPlaceholder")}
                      </span>
                    </div>
                    <div className="convert-attach-actions">
                      <button
                        type="button"
                        className="secondary-button compact"
                        disabled={converting || sectionsFromActive}
                        onClick={() => void handlePickDfly()}
                      >
                        {dflyPath.trim() ? t("convert.browse") : t("convert.attachPick")}
                      </button>
                      {dflyPath.trim() && !sectionsFromActive && (
                        <button
                          type="button"
                          className="convert-link-btn"
                          disabled={converting}
                          onClick={() => setDflyPath("")}
                        >
                          {t("convert.clear")}
                        </button>
                      )}
                    </div>
                  </div>
                )}

                {/* NInfer 原生 MTP 投机层行 */}
                {!isBasalt && inspection.hasMtp && (
                  <div className="convert-attach-row">
                    <div className="convert-attach-info">
                      <div className="convert-attach-title">
                        <span>{t("convert.attachMtpLabel")}</span>
                        <span className={cn("convert-pill", includeMtp ? "ok" : "neutral")}>
                          {includeMtp ? t("convert.mtpShort") : t("convert.attachOff")}
                        </span>
                      </div>
                      <span className="convert-attach-file">
                        {t("convert.attachMtpDesc")}
                      </span>
                    </div>
                    <div className="convert-attach-actions convert-attach-checks">
                      <label className="convert-check">
                        <input
                          type="checkbox"
                          checked={includeMtp}
                          disabled={converting}
                          onChange={(e) => setIncludeMtp(e.target.checked)}
                        />
                        MTP
                      </label>
                      <label className="convert-check">
                        <input
                          type="checkbox"
                          checked={proposal}
                          disabled={converting}
                          onChange={(e) => setProposal(e.target.checked)}
                        />
                        Proposal
                      </label>
                    </div>
                  </div>
                )}
              </div>
            </div>
          )}

          {/* 4. 输出与高级选项（默认折叠条，保持一屏清爽） */}
          {activeCompatible && inspection && (
            <div className="convert-collapse-card" ref={advancedCardRef}>
              <button
                type="button"
                className="convert-collapse-head"
                onClick={() => setShowAdvanced((v) => !v)}
              >
                <div className="convert-collapse-title">
                  <h3>{t("convert.outputAdvancedTitle")}</h3>
                  <span className="convert-collapse-preview" title={outputPath}>
                    {fileName(outputPath)}
                  </span>
                </div>
                <span className="convert-collapse-toggle">
                  {showAdvanced ? t("convert.collapseLess") : t("convert.collapseMore")}
                  {showAdvanced ? <ChevronUp size={14} /> : <ChevronDown size={14} />}
                </span>
              </button>

              {showAdvanced && (
                <div className="convert-collapse-body">
                  <div className="convert-grid">
                    <div className="convert-field">
                      <label>{isBasalt ? t("convert.outputPathBasalt") : t("convert.outputPath")}</label>
                      <div className="convert-row">
                        <input
                          className="convert-input"
                          value={outputPath}
                          title={outputPath}
                          onChange={(e) => setOutputPath(e.target.value)}
                          disabled={converting}
                        />
                        <button
                          type="button"
                          className="secondary-button compact"
                          disabled={converting}
                          onClick={() => void handleBrowseOutput()}
                        >
                          {t("convert.browse")}
                        </button>
                      </div>
                    </div>

                    <div className="convert-field">
                      <label>{t("convert.instanceName")}</label>
                      <input
                        className="convert-input"
                        value={instanceName}
                        onChange={(e) => setInstanceName(e.target.value)}
                        disabled={converting}
                      />
                    </div>

                    {isBasalt ? (
                      <div className="convert-field full">
                        <label>{t("convert.sectionsFromPath")}</label>
                        <div className="convert-row">
                          <input
                            className="convert-input"
                            value={sectionsFromPath}
                            placeholder={t("convert.sectionsFromPlaceholder")}
                            onChange={(e) => setSectionsFromPath(e.target.value)}
                            disabled={converting}
                          />
                          <button
                            type="button"
                            className="secondary-button compact"
                            disabled={converting}
                            onClick={() => void handlePickSectionsFrom()}
                          >
                            {t("convert.browse")}
                          </button>
                          {sectionsFromPath && (
                            <button
                              type="button"
                              className="convert-link-btn"
                              disabled={converting}
                              onClick={() => setSectionsFromPath("")}
                            >
                              {t("convert.clear")}
                            </button>
                          )}
                        </div>
                      </div>
                    ) : (
                      <>
                        <div className="convert-field">
                          <label>{t("convert.mtpPath")}</label>
                          <div className="convert-row">
                            <input
                              className="convert-input"
                              value={mtpPath}
                              placeholder={t("convert.mtpPlaceholder")}
                              onChange={(e) => setMtpPath(e.target.value)}
                              disabled={converting}
                            />
                            <button
                              type="button"
                              className="secondary-button compact"
                              disabled={converting}
                              onClick={() => void handlePickMtp()}
                            >
                              {t("convert.browse")}
                            </button>
                            {mtpPath && (
                              <button
                                type="button"
                                className="convert-link-btn"
                                disabled={converting}
                                onClick={() => setMtpPath("")}
                              >
                                {t("convert.clear")}
                              </button>
                            )}
                          </div>
                        </div>

                        <div className="convert-field">
                          <label>{t("convert.dflash2Path")}</label>
                          <div className="convert-row">
                            <input
                              className="convert-input"
                              value={dflash2Path}
                              onChange={(e) => setDflash2Path(e.target.value)}
                              disabled={converting}
                            />
                            <button
                              type="button"
                              className="secondary-button compact"
                              disabled={converting}
                              onClick={() => void handlePickDflash2()}
                            >
                              {t("convert.browse")}
                            </button>
                            {dflash2Path && (
                              <button
                                type="button"
                                className="convert-link-btn"
                                disabled={converting}
                                onClick={() => setDflash2Path("")}
                              >
                                {t("convert.clear")}
                              </button>
                            )}
                          </div>
                        </div>

                        <div className="convert-field">
                          <label>{t("convert.recipeLabel")}</label>
                          <select
                            className="convert-input"
                            value={recipe}
                            disabled={converting}
                            onChange={(e) => setRecipe(e.target.value)}
                          >
                            <option value="auto">{t("convert.recipeAuto")}</option>
                            <option value="qwen4_gguf">qwen4_gguf (Qwen4 MoE · 35B-A3B / Flash-Next)</option>
                            <option value="qwen3_5_dense_gguf">qwen3_5_dense_gguf (Qwen3.5/3.8 Dense · 0.8B~27B)</option>
                            <option value="qwen3_8_27b_gguf">qwen3_8_27b_gguf (Qwen3.8-27B Dense)</option>
                          </select>
                        </div>

                        <div className="convert-field">
                          <label>{t("convert.chatTemplatePath")}</label>
                          <div className="convert-row">
                            <input
                              className="convert-input"
                              value={chatTemplatePath}
                              onChange={(e) => setChatTemplatePath(e.target.value)}
                              disabled={converting}
                            />
                            <button
                              type="button"
                              className="secondary-button compact"
                              disabled={converting}
                              onClick={() => void handlePickTemplate()}
                            >
                              {t("convert.browse")}
                            </button>
                            {chatTemplatePath && (
                              <button
                                type="button"
                                className="convert-link-btn"
                                disabled={converting}
                                onClick={() => setChatTemplatePath("")}
                              >
                                {t("convert.clear")}
                              </button>
                            )}
                          </div>
                        </div>
                      </>
                    )}
                  </div>

                  <div className="convert-checks-inline">
                    {!isBasalt && !inspection.hasMtp && (
                      <label className="convert-check">
                        <input
                          type="checkbox"
                          checked={proposal}
                          disabled={converting}
                          onChange={(e) => setProposal(e.target.checked)}
                        />
                        {t("convert.includeProposal")}
                      </label>
                    )}

                    {isBasalt && !["inkling2_loop", "inkling2"].includes(archLower) && (
                      <label className="convert-check">
                        <input
                          type="checkbox"
                          checked={compatBf16}
                          disabled={converting}
                          onChange={(e) => setCompatBf16(e.target.checked)}
                        />
                        {t("convert.compatBf16")}
                      </label>
                    )}

                    <label className="convert-check">
                      <input
                        type="checkbox"
                        checked={autoImport}
                        disabled={converting}
                        onChange={(e) => setAutoImport(e.target.checked)}
                      />
                      {t("convert.autoImport")}
                    </label>
                  </div>
                </div>
              )}
            </div>
          )}

          {/* 步骤 3. 转换进度与日志 */}
          {(converting || convertProgress || convertError || convertResult) && (
            <div className="convert-card" ref={progressCardRef}>
              {convertProgress && (
                <div className="convert-progress-wrap">
                  <div className="convert-progress-bar">
                    <div style={{ width: `${Math.min(100, convertProgress.percent)}%` }} />
                  </div>
                  <div className="convert-progress-meta">
                    <span>{convertProgress.message || convertProgress.phase}</span>
                    <span>
                      {convertProgress.total > 0
                        ? `${convertProgress.current}/${convertProgress.total} (${convertProgress.percent}%)`
                        : `${convertProgress.percent}%`}
                    </span>
                  </div>
                </div>
              )}

              {convertError && <div className="convert-alert">{convertError}</div>}

              {convertResult && (
                <div className="convert-alert ok">
                  <strong>{t("convert.successTitle")}</strong>：{convertResult.outputPath} (
                  {formatBytes(convertResult.sizeBytes)})
                </div>
              )}

              {convertLogs.length > 0 && (
                <>
                  <button
                    type="button"
                    className="convert-link-btn"
                    onClick={() =>
                      setShowLogs((v) => {
                        const next = !v;
                        if (next) stickToBottomRef.current = true;
                        return next;
                      })
                    }
                  >
                    {t("convert.logsToggle", { count: convertLogs.length })}
                    {showLogs ? <ChevronUp size={13} /> : <ChevronDown size={13} />}
                  </button>
                  {showLogs && (
                    <pre
                      ref={logsRef}
                      className="convert-logs"
                      onScroll={(e) => {
                        if (minimized) return;
                        const el = e.currentTarget;
                        if (el.clientHeight <= 0) return;
                        stickToBottomRef.current =
                          el.scrollHeight - el.scrollTop - el.clientHeight <= 28;
                      }}
                    >
                      {convertLogs.map((l) => l.line).join("\n")}
                    </pre>
                  )}
                </>
              )}
            </div>
          )}
        </div>

        <footer>
          <div className="convert-footer-actions">
            {convertResult ? (
              <button
                type="button"
                className="secondary-button"
                onClick={() => void revealInFolder(convertResult.outputPath)}
              >
                <FolderOpen size={14} />
                {t("convert.revealOutput")}
              </button>
            ) : converting ? (
              <div className="convert-footer-blocker converting">
                <Loader2 size={13} className="spin" />
                {convertProgress && (
                  <strong className="convert-progress-pct">{convertProgress.percent}%</strong>
                )}
                <span className="convert-footer-msg">
                  {convertProgress?.message || t("convert.converting")}
                </span>
              </div>
            ) : (
              startBlockerReason && (
                <div className="convert-footer-blocker">
                  <Info size={13} />
                  <span>{startBlockerReason}</span>
                </div>
              )
            )}
          </div>
          <div className="convert-footer-actions">
            {converting ? (
              <>
                <button type="button" className="secondary-button" onClick={onMinimize}>
                  <Minimize2 size={14} />
                  {t("convert.minimizeBg")}
                </button>
                <button type="button" className="secondary-button" onClick={onCancelConvert}>
                  {t("convert.cancelConvert")}
                </button>
              </>
            ) : (
              <>
                <button
                  type="button"
                  className="secondary-button"
                  disabled={downloadingBundle || downloadingDflash2}
                  onClick={onClose}
                >
                  {convertResult ? t("convert.doneClose") : t("convert.close")}
                </button>
                {!convertResult && (
                  <button
                    type="button"
                    className="primary-button"
                    disabled={!canStart}
                    title={startBlockerReason ?? undefined}
                    onClick={() => void handleStart()}
                  >
                    <ArrowRightLeft size={14} />
                    {t("convert.start")}
                  </button>
                )}
              </>
            )}
          </div>
        </footer>
      </section>
    </div>
  );
}
