import { AlertTriangle, Check, Copy, FolderOpen, HardDrive, Layers3, Link2, Loader2, PlugZap, Unplug, X } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { useI18n } from "../i18n";
import { findSplitShardCandidates, pickFiles, type LinkSplitShardResult, type SplitShardCandidate, type UnlinkSplitShardResult } from "../tauri";
import type { ModelAsset } from "../types";
import { cn, fileName, formatBytes, modelTitle } from "../utils";
import { parseSplitShardName } from "./explore/vramFit";

interface Props {
  model: ModelAsset;
  modelsDir?: string;
  isRunning: boolean;
  onSetPlePath: (modelId: string, plePath: string | null) => Promise<void>;
  onLinkShard: (
    modelId: string,
    partIndex: number,
    sourcePath: string,
    options?: { overwrite?: boolean; allowCopyFallback?: boolean },
  ) => Promise<LinkSplitShardResult>;
  onUnlinkShard: (modelId: string, partIndex: number) => Promise<UnlinkSplitShardResult>;
  onClose: () => void;
}

type ModalMode = "ple" | "hardlink";

/** 按参考分卷文件名拼出目标卷号对应的标准文件名（如 -00001-of-00002.gguf → -00002-of-00002.gguf） */
function buildTargetShardName(refName: string, targetPart: number): string {
  const match = refName.match(/^(.*[-_.])(\d+)([-_]of[-_])(\d+)(\.gguf)$/i);
  if (!match) return refName;
  const [, prefixWithSep, partStr, ofSep, totalStr, ext] = match;
  const padded = String(targetPart).padStart(partStr.length, "0");
  return `${prefixWithSep}${padded}${ofSep}${totalStr}${ext}`;
}

function normPath(p?: string | null): string {
  return (p ?? "").trim().replace(/[\\/]+/g, "/").toLowerCase();
}

export default function SplitShardModal({ model, modelsDir, isRunning, onSetPlePath, onLinkShard, onUnlinkShard, onClose }: Props) {
  const { t } = useI18n();
  const refFile = fileName(model.path);
  const parsedPrimary = useMemo(() => parseSplitShardName(refFile), [refFile]);
  const isSplitModel = Boolean(model.splitInfo || parsedPrimary);
  const totalParts = model.splitInfo?.total ?? parsedPrimary?.total ?? 2;

  const partMap = useMemo(() => {
    const map = new Map<number, string>();
    const paths = model.splitInfo?.parts?.length ? model.splitInfo.parts : [model.path];
    for (const p of paths) {
      const parsed = parseSplitShardName(fileName(p));
      if (parsed) map.set(parsed.part, p);
    }
    return map;
  }, [model.path, model.splitInfo]);

  const defaultPart = useMemo(() => {
    const missing = model.splitInfo?.missingParts;
    if (missing && missing.length > 0) return missing[0];
    for (let i = 1; i <= totalParts; i += 1) {
      if (!partMap.has(i)) return i;
    }
    return totalParts >= 2 ? 2 : 1;
  }, [model.splitInfo, partMap, totalParts]);

  const hasNonTrailingMissing = useMemo(
    () => Boolean(model.splitInfo?.missingParts?.some((part) => part !== totalParts)),
    [model.splitInfo, totalParts],
  );
  const hasAllShardsOnDisk = isSplitModel && !model.splitInfo?.missingParts?.length;
  const currentPlePath = model.plePath?.trim() || "";
  const currentPleNorm = normPath(currentPlePath);

  const [mode, setMode] = useState<ModalMode>(() => {
    if (!isSplitModel) return "ple";
    if (currentPlePath) return "ple";
    if (hasNonTrailingMissing || hasAllShardsOnDisk) return "hardlink";
    return "ple";
  });
  const [selectedPart, setSelectedPart] = useState<number>(defaultPart);
  const [candidates, setCandidates] = useState<SplitShardCandidate[]>([]);
  const [scanning, setScanning] = useState(false);
  const [busyMode, setBusyMode] = useState<"ple" | "link" | "copy" | "unlink" | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [pendingOverwrite, setPendingOverwrite] = useState<{
    partIndex: number;
    sourcePath: string;
    sourceName: string;
  } | null>(null);
  const [pendingCrossDrive, setPendingCrossDrive] = useState<{
    partIndex: number;
    sourcePath: string;
    sourceName: string;
    sourceBytes: number;
    overwrite: boolean;
  } | null>(null);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape" && !busyMode) onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [busyMode, onClose]);

  useEffect(() => {
    let alive = true;
    setScanning(true);
    void findSplitShardCandidates(model.path, modelsDir, selectedPart)
      .then((list) => {
        if (alive) setCandidates(list);
      })
      .catch(() => {
        if (alive) setCandidates([]);
      })
      .finally(() => {
        if (alive) setScanning(false);
      });
    return () => {
      alive = false;
    };
  }, [isSplitModel, model.path, model.splitInfo, modelsDir, selectedPart]);

  const targetFileName = useMemo(
    () => buildTargetShardName(refFile, selectedPart),
    [refFile, selectedPart],
  );
  const slotExists = partMap.has(selectedPart);

  const runSetPle = async (nextPath: string | null) => {
    if (isRunning || busyMode) return;
    setError(null);
    setBusyMode("ple");
    try {
      await onSetPlePath(model.id, nextPath);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusyMode(null);
    }
  };

  const handleBrowsePle = async () => {
    if (isRunning || busyMode) return;
    setError(null);
    try {
      const picked = await pickFiles(["gguf"]);
      if (!picked.length) return;
      await runSetPle(picked[0].path);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const runLink = async (
    partIndex: number,
    sourcePath: string,
    overwrite: boolean,
    allowCopyFallback: boolean,
  ) => {
    setError(null);
    setPendingOverwrite(null);
    setPendingCrossDrive(null);
    setBusyMode(allowCopyFallback ? "copy" : "link");
    try {
      const result = await onLinkShard(model.id, partIndex, sourcePath, {
        overwrite,
        allowCopyFallback,
      });
      if (result.mode === "cross_device") {
        setPendingCrossDrive({
          partIndex,
          sourcePath,
          sourceName: fileName(sourcePath),
          sourceBytes: result.sourceBytes,
          overwrite,
        });
        return;
      }
      const remainingMissing = result.group?.missingParts ?? [];
      if (remainingMissing.length > 0) {
        setSelectedPart(remainingMissing[0]);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusyMode(null);
    }
  };

  const runUnlink = async (partIndex: number) => {
    if (isRunning || busyMode) return;
    setError(null);
    setPendingOverwrite(null);
    setPendingCrossDrive(null);
    setBusyMode("unlink");
    try {
      await onUnlinkShard(model.id, partIndex);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusyMode(null);
    }
  };

  const requestLink = (sourcePath: string) => {
    if (isRunning || busyMode) return;
    setError(null);
    setPendingCrossDrive(null);
    if (slotExists) {
      setPendingOverwrite({
        partIndex: selectedPart,
        sourcePath,
        sourceName: fileName(sourcePath),
      });
      return;
    }
    void runLink(selectedPart, sourcePath, false, false);
  };

  const handleBrowseHardlink = async () => {
    if (isRunning || busyMode) return;
    try {
      const picked = await pickFiles(["gguf"]);
      if (!picked.length) return;
      requestLink(picked[0].path);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const slots = Array.from({ length: totalParts }, (_, idx) => idx + 1);
  const pleCandidates = useMemo(() => {
    const ngramFirst = candidates.filter((item) => item.kind === "ngram");
    const others = candidates.filter((item) => item.kind !== "ngram");
    return [...ngramFirst, ...others];
  }, [candidates]);

  const activeModeBadge = currentPlePath
    ? { tone: "ok" as const, text: t("splitModal.activeStatusPle") }
    : hasAllShardsOnDisk
      ? { tone: "ok" as const, text: t("splitModal.activeStatusHardlink") }
      : isSplitModel
        ? { tone: "warn" as const, text: t("splitModal.activeStatusIncomplete") }
        : { tone: "muted" as const, text: t("splitModal.activeStatusNone") };

  const visibleCandidates = mode === "ple" ? pleCandidates : candidates;

  return (
    <div
      className="modal-backdrop"
      style={{ zIndex: 1100 }}
      onMouseDown={(e) => {
        if (e.target === e.currentTarget && !busyMode) onClose();
      }}
    >
      <div className="confirm-modal split-shard-modal">
        <header>
          <div className="split-modal-head-left">
            <div className="split-icon-tile">
              {mode === "ple" ? <PlugZap size={17} /> : <Link2 size={17} />}
            </div>
            <div className="split-head-titles">
              <h2>{t("splitModal.title")}</h2>
              <span className="split-head-subtitle" title={modelTitle(model)}>{modelTitle(model)}</span>
            </div>
          </div>
          <button
            className="ghost-icon"
            aria-label={t("ariaClose")}
            disabled={Boolean(busyMode)}
            onClick={onClose}
          >
            <X size={18} />
          </button>
        </header>

        <div className="split-modal-body">
          {/* 顶部模式切换条（与实验室转换弹窗分段控件统一） */}
          <div className="split-mode-strip">
            {isSplitModel ? (
              <div className="split-seg" role="tablist">
                <button
                  type="button"
                  role="tab"
                  aria-selected={mode === "ple"}
                  className={cn(mode === "ple" && "active")}
                  disabled={Boolean(busyMode)}
                  onClick={() => {
                    setMode("ple");
                    setError(null);
                    setPendingOverwrite(null);
                    setPendingCrossDrive(null);
                  }}
                >
                  <PlugZap size={13} />
                  <span>{t("splitModal.modePle")}</span>
                  {Boolean(currentPlePath) && <span className="split-mode-dot" />}
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={mode === "hardlink"}
                  className={cn(mode === "hardlink" && "active")}
                  disabled={Boolean(busyMode)}
                  onClick={() => {
                    setMode("hardlink");
                    setError(null);
                  }}
                >
                  <Link2 size={13} />
                  <span>{t("splitModal.modeHardlink")}</span>
                  {!currentPlePath && hasAllShardsOnDisk && <span className="split-mode-dot" />}
                </button>
              </div>
            ) : (
              <span className="split-strip-solo">
                <PlugZap size={13} />
                {t("splitModal.modePle")}
              </span>
            )}
            <span className={cn("split-status-chip", activeModeBadge.tone)}>
              {activeModeBadge.tone === "ok" && <Check size={11} />}
              {activeModeBadge.tone === "warn" && <AlertTriangle size={11} />}
              {activeModeBadge.text}
            </span>
          </div>

          {isRunning && (
            <div className="split-modal-banner warn">
              <AlertTriangle size={14} />
              <span>{t("splitModal.runningWarn")}</span>
            </div>
          )}

          {mode === "ple" ? (
            <>
              {/* 卡片 1：当前外置 PLE / N-gram 挂载配置 */}
              <section className="split-card">
                <div className="split-card-head">
                  <h3>{t("splitModal.pleCurrentLabel")}</h3>
                  <span className={cn("split-slot-status", currentPlePath ? "ready" : "muted")}>
                    {currentPlePath && <Check size={11} />}
                    {currentPlePath ? t("splitModal.pleMountedBadge") : t("splitModal.pleUnmountedBadge")}
                  </span>
                </div>
                <div className="split-path-row">
                  <div
                    className={cn("split-path-field", currentPlePath && "has-value")}
                    title={currentPlePath || undefined}
                  >
                    {currentPlePath ? fileName(currentPlePath) : t("splitModal.pleNone")}
                  </div>
                  <button
                    type="button"
                    className="secondary-button compact"
                    disabled={isRunning || Boolean(busyMode)}
                    onClick={() => void handleBrowsePle()}
                  >
                    {busyMode === "ple" ? <Loader2 size={13} className="spin" /> : <FolderOpen size={13} />}
                    <span>{t("splitModal.browseShort")}</span>
                  </button>
                  {currentPlePath && (
                    <button
                      type="button"
                      className="secondary-button compact"
                      disabled={isRunning || Boolean(busyMode)}
                      onClick={() => void runSetPle(null)}
                      title={t("splitModal.pleClearBtn")}
                    >
                      <Unplug size={13} />
                      <span>{t("splitModal.pleClearShort")}</span>
                    </button>
                  )}
                </div>
                {currentPlePath && (
                  <div className="split-ple-fullpath" title={currentPlePath}>
                    {currentPlePath}
                  </div>
                )}
                <p className="split-card-hint">{t("splitModal.pleDesc")}</p>
              </section>
            </>
          ) : (
            <>
              {/* 卡片 1：分卷槽位与目标文件名 */}
              <section className="split-card">
                <div className="split-card-head">
                  <h3>{t("splitModal.slotsLabel")}</h3>
                  <span className="split-card-sub">{t("splitModal.slotsSub", { count: totalParts })}</span>
                </div>
                <div className="split-slots-grid">
                  {slots.map((partNum) => {
                    const existingPath = partMap.get(partNum);
                    const isSelected = selectedPart === partNum;
                    return (
                      <button
                        key={partNum}
                        type="button"
                        disabled={Boolean(busyMode)}
                        className={cn(
                          "split-slot-card",
                          existingPath ? "ready" : "missing",
                          isSelected && "active",
                        )}
                        onClick={() => {
                          setSelectedPart(partNum);
                          setPendingOverwrite(null);
                          setPendingCrossDrive(null);
                          setError(null);
                        }}
                      >
                        <div className="split-slot-top">
                          <strong>{t("splitModal.partLabel", { part: partNum })}</strong>
                          <span className={cn("split-slot-status", existingPath ? "ready" : "missing")}>
                            {existingPath ? <Check size={11} /> : <AlertTriangle size={11} />}
                            {existingPath ? t("splitModal.statusReady") : t("splitModal.statusMissing")}
                          </span>
                        </div>
                        <span className="split-slot-file" title={existingPath || buildTargetShardName(refFile, partNum)}>
                          {existingPath ? fileName(existingPath) : buildTargetShardName(refFile, partNum)}
                        </span>
                      </button>
                    );
                  })}
                </div>
                <div className="split-target-inline">
                  <span className="split-target-label">{t("splitModal.targetFileLabel")}</span>
                  <div className="split-path-row">
                    <div className="split-path-field has-value" title={targetFileName}>
                      {targetFileName}
                    </div>
                    <button
                      type="button"
                      className="secondary-button compact"
                      disabled={isRunning || Boolean(busyMode)}
                      onClick={() => void handleBrowseHardlink()}
                    >
                      {busyMode === "link" || busyMode === "copy" ? (
                        <Loader2 size={13} className="spin" />
                      ) : (
                        <FolderOpen size={13} />
                      )}
                      <span>
                        {busyMode === "copy"
                          ? t("splitModal.copying")
                          : busyMode === "link"
                            ? t("splitModal.linking")
                            : t("splitModal.browseShort")}
                      </span>
                    </button>
                    {slotExists && selectedPart > 1 && (
                      <button
                        type="button"
                        className="secondary-button compact"
                        disabled={isRunning || Boolean(busyMode)}
                        onClick={() => void runUnlink(selectedPart)}
                        title={t("splitModal.unlinkBtnTitle")}
                      >
                        {busyMode === "unlink" ? <Loader2 size={13} className="spin" /> : <Unplug size={13} />}
                        <span>{t("splitModal.pleClearShort")}</span>
                      </button>
                    )}
                  </div>
                </div>
                <p className="split-card-hint">{t("splitModal.desc")}</p>
              </section>

              {/* 覆盖确认提示 */}
              {pendingOverwrite && (
                <div className="split-modal-confirm">
                  <div className="split-modal-confirm-text">
                    <AlertTriangle size={15} />
                    <span>
                      {t("splitModal.overwritePrompt", {
                        part: pendingOverwrite.partIndex,
                        source: pendingOverwrite.sourceName,
                      })}
                    </span>
                  </div>
                  <div className="split-modal-confirm-actions">
                    <button
                      type="button"
                      className="secondary-button compact"
                      disabled={Boolean(busyMode)}
                      onClick={() => setPendingOverwrite(null)}
                    >
                      {t("cancel")}
                    </button>
                    <button
                      type="button"
                      className="primary-button compact"
                      disabled={Boolean(busyMode)}
                      onClick={() =>
                        void runLink(pendingOverwrite.partIndex, pendingOverwrite.sourcePath, true, false)
                      }
                    >
                      {t("splitModal.confirmReplace")}
                    </button>
                  </div>
                </div>
              )}

              {/* 跨盘复制确认提示 */}
              {pendingCrossDrive && (
                <div className="split-modal-confirm">
                  <div className="split-modal-confirm-text">
                    <Copy size={15} />
                    <span>
                      {t("splitModal.crossDrivePrompt", {
                        source: pendingCrossDrive.sourceName,
                        size: formatBytes(pendingCrossDrive.sourceBytes),
                      })}
                    </span>
                  </div>
                  <div className="split-modal-confirm-actions">
                    <button
                      type="button"
                      className="secondary-button compact"
                      disabled={Boolean(busyMode)}
                      onClick={() => setPendingCrossDrive(null)}
                    >
                      {t("cancel")}
                    </button>
                    <button
                      type="button"
                      className="primary-button compact"
                      disabled={Boolean(busyMode)}
                      onClick={() =>
                        void runLink(
                          pendingCrossDrive.partIndex,
                          pendingCrossDrive.sourcePath,
                          pendingCrossDrive.overwrite,
                          true,
                        )
                      }
                    >
                      {t("splitModal.confirmCopy")}
                    </button>
                  </div>
                </div>
              )}
            </>
          )}

          {error && (
            <div className="split-modal-banner err">
              <AlertTriangle size={14} />
              <span>{error}</span>
            </div>
          )}

          {/* 卡片 2：本机候选文件列表 */}
          <section className="split-card">
            <div className="split-card-head">
              <h3>{mode === "ple" ? t("splitModal.pleCandidatesLabel") : t("splitModal.candidatesLabel")}</h3>
              {!scanning && <span className="split-count-pill">{visibleCandidates.length}</span>}
            </div>
            {scanning ? (
              <div className="split-candidates-empty">
                <Loader2 size={14} className="spin" />
                <span>{t("splitModal.scanning")}</span>
              </div>
            ) : visibleCandidates.length === 0 ? (
              <div className="split-candidates-empty">
                {mode === "ple" ? t("splitModal.pleNoCandidates") : t("splitModal.noCandidates")}
              </div>
            ) : (
              <div className="split-candidates-list">
                {visibleCandidates.map((cand) => {
                  const isMounted = mode === "ple" && Boolean(currentPleNorm && normPath(cand.path) === currentPleNorm);
                  return (
                    <div key={cand.path} className={cn("split-candidate-row", isMounted && "active-ple")}>
                      <div className="split-candidate-info">
                        <div className="split-candidate-head">
                          <span className={cn("split-cand-kind", cand.kind)}>
                            {cand.kind === "ngram" ? t("splitModal.kindNgram") : t("splitModal.kindShard")}
                          </span>
                          <strong title={cand.path}>{cand.fileName}</strong>
                        </div>
                        <div className="split-candidate-meta">
                          {cand.folderHint && (
                            <span title={cand.path}>
                              <Layers3 size={11} />
                              {cand.folderHint}
                            </span>
                          )}
                          <span>
                            <HardDrive size={11} />
                            {formatBytes(cand.sizeBytes)}
                          </span>
                          {mode === "ple" ? (
                            <span className="split-drive-pill same">{t("splitModal.pleDirectTag")}</span>
                          ) : (
                            <span className={cn("split-drive-pill", cand.sameDrive ? "same" : "cross")}>
                              {cand.sameDrive ? t("splitModal.sameDriveTag") : t("splitModal.crossDriveTag")}
                            </span>
                          )}
                        </div>
                      </div>
                      {mode === "ple" ? (
                        isMounted ? (
                          <span className="split-ple-active-pill">
                            <Check size={12} />
                            {t("splitModal.pleMountedBadge")}
                          </span>
                        ) : (
                          <button
                            type="button"
                            className="secondary-button compact split-row-btn"
                            disabled={isRunning || Boolean(busyMode)}
                            onClick={() => void runSetPle(cand.path)}
                          >
                            <PlugZap size={13} />
                            <span>{currentPlePath ? t("splitModal.pleActionSwitch") : t("splitModal.pleActionMount")}</span>
                          </button>
                        )
                      ) : (
                        <button
                          type="button"
                          className="secondary-button compact split-row-btn"
                          disabled={isRunning || Boolean(busyMode)}
                          onClick={() => requestLink(cand.path)}
                        >
                          <Link2 size={13} />
                          <span>{slotExists ? t("splitModal.actionReplace") : t("splitModal.actionLink")}</span>
                        </button>
                      )}
                    </div>
                  );
                })}
              </div>
            )}
          </section>
        </div>

        <footer>
          <button
            type="button"
            className="secondary-button"
            disabled={Boolean(busyMode)}
            onClick={onClose}
          >
            {t("ariaClose")}
          </button>
        </footer>
      </div>
    </div>
  );
}
