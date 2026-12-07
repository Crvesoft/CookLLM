import { AlertTriangle, Check, Copy, FolderOpen, HardDrive, Layers3, Link2, Loader2, X } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { useI18n } from "../i18n";
import { findSplitShardCandidates, pickFiles, type LinkSplitShardResult, type SplitShardCandidate } from "../tauri";
import type { ModelAsset } from "../types";
import { cn, fileName, formatBytes, modelTitle } from "../utils";
import { parseSplitShardName } from "./explore/vramFit";

interface Props {
  model: ModelAsset;
  modelsDir?: string;
  isRunning: boolean;
  onLinkShard: (
    modelId: string,
    partIndex: number,
    sourcePath: string,
    options?: { overwrite?: boolean; allowCopyFallback?: boolean },
  ) => Promise<LinkSplitShardResult>;
  onClose: () => void;
}

/** 按参考分卷文件名拼出目标卷号对应的标准文件名（如 -00001-of-00002.gguf → -00002-of-00002.gguf） */
function buildTargetShardName(refName: string, targetPart: number): string {
  const match = refName.match(/^(.*[-_.])(\d+)([-_]of[-_])(\d+)(\.gguf)$/i);
  if (!match) return refName;
  const [, prefixWithSep, partStr, ofSep, totalStr, ext] = match;
  const padded = String(targetPart).padStart(partStr.length, "0");
  return `${prefixWithSep}${padded}${ofSep}${totalStr}${ext}`;
}

export default function SplitShardModal({ model, modelsDir, isRunning, onLinkShard, onClose }: Props) {
  const { t } = useI18n();
  const refFile = fileName(model.path);
  const parsedPrimary = useMemo(() => parseSplitShardName(refFile), [refFile]);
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

  const [selectedPart, setSelectedPart] = useState<number>(defaultPart);
  const [candidates, setCandidates] = useState<SplitShardCandidate[]>([]);
  const [scanning, setScanning] = useState(false);
  const [busyMode, setBusyMode] = useState<"link" | "copy" | null>(null);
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
  }, [model.path, model.splitInfo, modelsDir, selectedPart]);

  const targetFileName = useMemo(
    () => buildTargetShardName(refFile, selectedPart),
    [refFile, selectedPart],
  );
  const slotExists = partMap.has(selectedPart);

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
      // 若所有分卷都已补齐，保留界面一小下或直接自动切换下一缺卷；已全部就绪则关闭弹窗
      const remainingMissing = result.group?.missingParts ?? [];
      if (remainingMissing.length > 0) {
        setSelectedPart(remainingMissing[0]);
      } else {
        onClose();
      }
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

  const handleBrowseLocal = async () => {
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

  return (
    <div
      className="modal-backdrop"
      style={{ zIndex: 1100 }}
      onMouseDown={(e) => {
        if (e.target === e.currentTarget && !busyMode) onClose();
      }}
    >
      <div className="confirm-modal split-shard-modal" style={{ width: 580, maxWidth: "94vw" }}>
        <header>
          <div className="tag-modal-title-wrap">
            <div className="tag-modal-icon">
              <Link2 size={18} />
            </div>
            <div>
              <h2>{t("splitModal.title")}</h2>
              <span className="tag-modal-subtitle">{modelTitle(model)}</span>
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
          <p className="split-modal-desc">{t("splitModal.desc")}</p>

          {isRunning && (
            <div className="split-modal-banner warn">
              <AlertTriangle size={14} />
              <span>{t("splitModal.runningWarn")}</span>
            </div>
          )}

          {/* 分卷槽位列表 */}
          <div className="split-modal-section">
            <div className="tag-section-head">
              <label>{t("splitModal.slotsLabel")}</label>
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
          </div>

          {/* 目标文件名与手动浏览按钮 */}
          <div className="split-modal-target-box">
            <div className="split-target-meta">
              <span className="split-target-label">{t("splitModal.targetFileLabel")}</span>
              <code title={targetFileName}>{targetFileName}</code>
            </div>
            <button
              type="button"
              className="primary-button compact"
              disabled={isRunning || Boolean(busyMode)}
              onClick={() => void handleBrowseLocal()}
            >
              {busyMode ? <Loader2 size={14} className="spin" /> : <FolderOpen size={14} />}
              <span>
                {busyMode === "copy"
                  ? t("splitModal.copying")
                  : busyMode === "link"
                    ? t("splitModal.linking")
                    : t("splitModal.browseBtn")}
              </span>
            </button>
          </div>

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

          {error && (
            <div className="split-modal-banner err">
              <AlertTriangle size={14} />
              <span>{error}</span>
            </div>
          )}

          {/* 本机候选列表 */}
          <div className="split-modal-section">
            <div className="tag-section-head">
              <label>{t("splitModal.candidatesLabel")}</label>
            </div>
            {scanning ? (
              <div className="split-candidates-empty">
                <Loader2 size={14} className="spin" />
                <span>{t("splitModal.scanning")}</span>
              </div>
            ) : candidates.length === 0 ? (
              <div className="split-candidates-empty">{t("splitModal.noCandidates")}</div>
            ) : (
              <div className="split-candidates-list">
                {candidates.map((cand) => (
                  <div key={cand.path} className="split-candidate-row">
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
                        <span className={cn("split-drive-pill", cand.sameDrive ? "same" : "cross")}>
                          {cand.sameDrive ? t("splitModal.sameDriveTag") : t("splitModal.crossDriveTag")}
                        </span>
                      </div>
                    </div>
                    <button
                      type="button"
                      className="secondary-button compact"
                      disabled={isRunning || Boolean(busyMode)}
                      onClick={() => requestLink(cand.path)}
                    >
                      <Link2 size={13} />
                      <span>{slotExists ? t("splitModal.actionReplace") : t("splitModal.actionLink")}</span>
                    </button>
                  </div>
                ))}
              </div>
            )}
          </div>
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
