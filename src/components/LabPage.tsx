import {
  ArrowRightLeft,
  Check,
  FlaskConical,
  FolderOpen,
  HardDrive,
  History,
  Layers3,
  Loader2,
  RotateCw,
  Search,
  X,
} from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import { useI18n } from "../i18n";
import {
  findSplitGroup,
  inspectGguf,
  pathsExist,
  pickFiles,
  splitInfoFromGroup,
} from "../tauri";
import type {
  AppConfig,
  ConvertSubView,
  LabFeatureId,
  ModelAsset,
  NinferConvertHistoryItem,
  NinferConverterDownloadProgress,
  NinferConverterRelease,
  NinferConverterStatus,
} from "../types";
import { cn, fileName, formatBytes, modelTitle, parseQuantization } from "../utils";
import { ModelFormatBadge } from "./ModelFormatBadge";
import LabBundleCard from "./lab/LabBundleCard";
import LabHistoryPanel from "./lab/LabHistoryPanel";
import { compactFilePath, normalizePathKey } from "./lab/labUtils";

interface Props {
  config: AppConfig;
  betaNoticeVisible: boolean;
  onDismissBetaNotice: () => void;
  converterStatus: NinferConverterStatus | null;
  remoteRelease: NinferConverterRelease | null;
  checkingRelease: boolean;
  downloadingBundle: boolean;
  downloadProgress: NinferConverterDownloadProgress | null;
  bundleError: string | null;
  activeTargetModel: ModelAsset | null;
  minimized: boolean;
  converting: boolean;
  onRefreshConverterStatus: () => Promise<NinferConverterStatus | null>;
  onCheckRelease: (repo?: string, silent?: boolean) => Promise<NinferConverterRelease | null>;
  onDownloadBundle: (repo?: string) => Promise<NinferConverterStatus | null>;
  onCancelDownload: () => void;
  onImportBundleZip: () => Promise<NinferConverterStatus | null>;
  onPickBundleDir: () => Promise<NinferConverterStatus | null>;
  onUninstallBundle: () => Promise<NinferConverterStatus | null>;
  onSaveRepo: (repo: string) => Promise<string | null>;
  onResetRepo: () => Promise<string | null>;
  onOpenConvert: (model: ModelAsset) => void;
  onExpandConvert: () => void;
  onDeleteHistory: (id: string) => Promise<void>;
  onClearHistory: () => Promise<void>;
}

/** 实验室主视图：转换整合包状态与 GGUF 模型转换工作区 */
export default function LabPage({
  config,
  betaNoticeVisible,
  onDismissBetaNotice,
  converterStatus,
  remoteRelease,
  checkingRelease,
  downloadingBundle,
  downloadProgress,
  bundleError,
  activeTargetModel,
  minimized,
  converting,
  onRefreshConverterStatus,
  onCheckRelease,
  onDownloadBundle,
  onCancelDownload,
  onImportBundleZip,
  onPickBundleDir,
  onUninstallBundle,
  onSaveRepo,
  onResetRepo,
  onOpenConvert,
  onExpandConvert,
  onDeleteHistory,
  onClearHistory,
}: Props) {
  const { t } = useI18n();
  const [activeFeature, setActiveFeature] = useState<LabFeatureId>("convert");
  const [convertSubView, setConvertSubView] = useState<ConvertSubView>("models");
  const [query, setQuery] = useState("");
  const [pickingFile, setPickingFile] = useState(false);
  const [existingOutputs, setExistingOutputs] = useState<Set<string>>(new Set());
  const checkedOnOpenRef = useRef(false);

  const history = config.ninferConvertHistory ?? [];

  useEffect(() => {
    void onRefreshConverterStatus();
    if (!checkedOnOpenRef.current) {
      checkedOnOpenRef.current = true;
      void onCheckRelease(undefined, true);
    }
  }, [onRefreshConverterStatus, onCheckRelease]);

  useEffect(() => {
    const targets = Array.from(
      new Set(
        history
          .filter((item) => item.status === "success" && item.outputPath.trim())
          .map((item) => item.outputPath.trim()),
      ),
    );
    if (!targets.length) {
      setExistingOutputs(new Set());
      return;
    }
    let active = true;
    void pathsExist(targets)
      .then((found) => {
        if (active) {
          setExistingOutputs(new Set(found.map(normalizePathKey)));
        }
      })
      .catch(() => undefined);
    return () => {
      active = false;
    };
  }, [history, convertSubView]);

  const latestSuccessBySource = useMemo(() => {
    const map = new Map<string, NinferConvertHistoryItem>();
    for (const item of history) {
      if (item.status !== "success" || !item.sourcePath.trim()) continue;
      const key = normalizePathKey(item.sourcePath);
      if (!map.has(key)) {
        map.set(key, item);
      }
    }
    return map;
  }, [history]);

  const ggufModels = useMemo(() => {
    const q = query.trim().toLowerCase();
    return config.models.filter((model) => {
      const lowerPath = model.path.toLowerCase();
      if (!lowerPath.endsWith(".gguf")) return false;
      if (fileName(lowerPath).startsWith("mmproj")) return false;
      if (!q) return true;
      return [modelTitle(model), model.architecture, model.quantization, model.path]
        .join(" ")
        .toLowerCase()
        .includes(q);
    });
  }, [config.models, query]);

  const totalGgufCount = useMemo(
    () =>
      config.models.filter(
        (m) => m.path.toLowerCase().endsWith(".gguf") && !fileName(m.path).toLowerCase().startsWith("mmproj"),
      ).length,
    [config.models],
  );

  const buildTransientModel = async (path: string, sizeBytes?: number): Promise<ModelAsset> => {
    const [group, meta] = await Promise.all([
      findSplitGroup(path).catch(() => null),
      inspectGguf(path).catch(() => null),
    ]);
    const targetPath = group?.primaryPath ?? path;
    const finalBytes = group && group.totalBytes > 0 ? group.totalBytes : (sizeBytes ?? 0);
    const stem = (group?.prefix ?? fileName(targetPath).replace(/\.gguf$/i, "")).replace(/[-_]/g, " ");
    return {
      id: `lab-disk:${targetPath}`,
      name: stem || fileName(targetPath),
      path: targetPath,
      sizeBytes: finalBytes,
      architecture: meta?.architecture || "GGUF",
      quantization: parseQuantization(targetPath, "") || meta?.quantization || t("model.unknownQuant"),
      parameters: meta?.parameters || targetPath.match(/\d+(?:\.\d+)?B/i)?.[0]?.toUpperCase() || "—",
      profiles: [],
      accent: "amber",
      splitInfo: group ? splitInfoFromGroup(group) : undefined,
    };
  };

  const handlePickDiskGguf = async () => {
    if (pickingFile || converting) return;
    setPickingFile(true);
    try {
      const picked = await pickFiles(["gguf"]);
      const item = picked[0];
      if (!item?.path) return;
      const transientModel = await buildTransientModel(item.path, item.sizeBytes);
      onOpenConvert(transientModel);
    } finally {
      setPickingFile(false);
    }
  };

  const handleReconvertHistory = async (item: NinferConvertHistoryItem) => {
    if (converting) {
      onExpandConvert();
      return;
    }
    const existing = config.models.find(
      (m) => normalizePathKey(m.path) === normalizePathKey(item.sourcePath),
    );
    if (existing) {
      onOpenConvert(existing);
      return;
    }
    const transient = await buildTransientModel(item.sourcePath);
    onOpenConvert(transient);
  };

  return (
    <div className="lab-shell">
      <div className="lab-topbar">
        <div className="lab-topbar-left">
          <div className="explore-view-tabs" role="tablist">
            <button
              type="button"
              role="tab"
              aria-selected={activeFeature === "convert"}
              className={cn("explore-view-tab", activeFeature === "convert" && "active")}
              onClick={() => setActiveFeature("convert")}
            >
              <ArrowRightLeft size={14} />
              <span>{t("lab.toolConvertTitle")}</span>
            </button>
          </div>
        </div>
      </div>

      {betaNoticeVisible && (
        <div className="lab-beta-banner" role="note">
          <FlaskConical size={14} />
          <p>{t("lab.betaNotice")}</p>
          <button
            type="button"
            className="lab-beta-close"
            aria-label={t("ariaClose")}
            title={t("lab.dismissNotice")}
            onClick={onDismissBetaNotice}
          >
            <X size={13} />
          </button>
        </div>
      )}

      {activeFeature === "convert" && (
        <div className="lab-workspace">
          <LabBundleCard
            config={config}
            converterStatus={converterStatus}
            remoteRelease={remoteRelease}
            checkingRelease={checkingRelease}
            downloadingBundle={downloadingBundle}
            downloadProgress={downloadProgress}
            bundleError={bundleError}
            converting={converting}
            onCheckRelease={onCheckRelease}
            onDownloadBundle={onDownloadBundle}
            onCancelDownload={onCancelDownload}
            onImportBundleZip={onImportBundleZip}
            onPickBundleDir={onPickBundleDir}
            onUninstallBundle={onUninstallBundle}
            onSaveRepo={onSaveRepo}
            onResetRepo={onResetRepo}
          />

          <div className="lab-card">
            {convertSubView === "models" ? (
              <>
                <div className="lab-toolbar">
                  <div className="lab-card-title">
                    <div className="lab-title-line">
                      <h3>{t("lab.libraryGgufTitle")}</h3>
                      <span className="lab-title-count">
                        {t("lab.libraryGgufCount", { count: totalGgufCount })}
                      </span>
                    </div>
                  </div>
                  <div className="lab-card-actions">
                    {totalGgufCount > 3 && (
                      <label className="search-box">
                        <Search size={14} />
                        <input
                          value={query}
                          onChange={(e) => setQuery(e.target.value)}
                          placeholder={t("lab.searchPlaceholder")}
                        />
                      </label>
                    )}
                    <button
                      type="button"
                      className="secondary-button compact"
                      disabled={pickingFile || converting}
                      title={converting ? t("lab.convertingBusyHint") : t("lab.pickDiskGgufTitle")}
                      onClick={() => void handlePickDiskGguf()}
                    >
                      <FolderOpen size={13} />
                      <span>{t("lab.pickDiskGguf")}</span>
                    </button>
                    <button
                      type="button"
                      className="secondary-button compact lab-history-entry-btn"
                      title={t("lab.historyTitle")}
                      onClick={() => setConvertSubView("history")}
                    >
                      <History size={13} />
                      <span>{t("lab.tabHistory")}</span>
                    </button>
                  </div>
                </div>

                <div className="lab-compat-banner">
                  <span>{t("lab.compatNotice")}</span>
                </div>

                {ggufModels.length > 0 ? (
                  <div className="lab-model-list">
                    {ggufModels.map((model) => {
                      const defaultProfile =
                        model.profiles.find((p) => p.id === model.defaultProfileId) || model.profiles[0];
                      const hasBoundVision = Boolean(defaultProfile?.mmprojPath?.trim());
                      const prevSuccess = latestSuccessBySource.get(normalizePathKey(model.path));
                      const prevExists = Boolean(
                        prevSuccess && existingOutputs.has(normalizePathKey(prevSuccess.outputPath)),
                      );
                      const isThisActive = activeTargetModel?.id === model.id;
                      const busyOther = converting && !isThisActive;
                      return (
                        <div key={model.id} className="lab-model-row">
                          <div className="lab-model-main">
                            <ModelFormatBadge isNinfer={false} compact />
                            <div className="lab-model-info">
                              <div className="lab-model-title">
                                <strong>{modelTitle(model)}</strong>
                                {prevSuccess && (
                                  <button
                                    type="button"
                                    className={cn("lab-converted-chip", !prevExists && "past")}
                                    title={
                                      prevExists
                                        ? t("lab.convertedChipTitle", { path: prevSuccess.outputPath })
                                        : t("lab.convertedPastTitle", { path: prevSuccess.outputPath })
                                    }
                                    onClick={() => setConvertSubView("history")}
                                  >
                                    <Check size={11} />
                                    {prevExists
                                      ? (prevSuccess.targetFormat === "basalt" ||
                                          prevSuccess.outputPath.trim().toLowerCase().endsWith(".basalt"))
                                        ? t("lab.convertedBasaltChip")
                                        : t("lab.convertedChip")
                                      : t("lab.convertedPastChip")}
                                  </button>
                                )}
                                {hasBoundVision && (
                                  <span
                                    className="lab-vision-chip"
                                    title={defaultProfile?.mmprojPath}
                                  >
                                    {t("lab.visionLinkedChip")}
                                  </span>
                                )}
                              </div>
                              <div className="lab-model-meta">
                                {model.parameters && model.parameters !== "—" && (
                                  <>
                                    <span>{model.parameters}</span>
                                    <span>·</span>
                                  </>
                                )}
                                <span>{model.quantization}</span>
                                <span>·</span>
                                <span>
                                  <HardDrive size={11} />
                                  {formatBytes(model.sizeBytes)}
                                </span>
                                {model.splitInfo && (
                                  <>
                                    <span>·</span>
                                    <span>
                                      <Layers3 size={11} />
                                      {t("convert.splitSummary", {
                                        found: model.splitInfo.found,
                                        total: model.splitInfo.total,
                                      })}
                                    </span>
                                  </>
                                )}
                                <span>·</span>
                                <span className="lab-model-short-path" title={model.path}>
                                  {compactFilePath(model.path)}
                                </span>
                              </div>
                            </div>
                          </div>
                          <button
                            type="button"
                            className={cn("lab-convert-btn", isThisActive && "active")}
                            disabled={busyOther}
                            title={busyOther ? t("lab.convertingBusyHint") : undefined}
                            onClick={() => (isThisActive ? onExpandConvert() : onOpenConvert(model))}
                          >
                            {isThisActive && converting ? (
                              <Loader2 size={13} className="spin" />
                            ) : prevSuccess && !isThisActive ? (
                              <RotateCw size={13} />
                            ) : (
                              <ArrowRightLeft size={13} />
                            )}
                            <span>
                              {isThisActive && converting
                                ? t("lab.viewProgressBtn")
                                : isThisActive && minimized
                                  ? t("convert.expand")
                                  : prevSuccess
                                    ? t("lab.reconvertBtn")
                                    : t("lab.convertBtn")}
                            </span>
                          </button>
                        </div>
                      );
                    })}
                  </div>
                ) : (
                  <div className="lab-empty">
                    <ArrowRightLeft size={22} />
                    <p>{totalGgufCount === 0 ? t("lab.emptyGguf") : t("lab.emptySearch")}</p>
                  </div>
                )}
              </>
            ) : (
              <LabHistoryPanel
                history={history}
                existingOutputs={existingOutputs}
                converting={converting}
                onClearHistory={onClearHistory}
                onDeleteHistory={onDeleteHistory}
                onBackToModels={() => setConvertSubView("models")}
                onReconvertHistory={handleReconvertHistory}
              />
            )}
          </div>
        </div>
      )}
    </div>
  );
}
