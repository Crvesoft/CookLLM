import {
  AlertTriangle,
  ArrowLeft,
  ArrowRightLeft,
  Check,
  Clock,
  FolderOpen,
  History,
  Trash2,
} from "lucide-react";
import { useI18n } from "../../i18n";
import { revealInFolder } from "../../tauri";
import type { NinferConvertHistoryItem } from "../../types";
import { cn, fileName, formatBytes } from "../../utils";
import { compactFilePath, formatDuration, formatHistoryTime, normalizePathKey } from "./labUtils";

interface Props {
  history: NinferConvertHistoryItem[];
  existingOutputs: Set<string>;
  converting: boolean;
  onClearHistory: () => Promise<void>;
  onDeleteHistory: (id: string) => Promise<void>;
  onBackToModels: () => void;
  onReconvertHistory: (item: NinferConvertHistoryItem) => Promise<void>;
}

/** 实验室：GGUF → NInfer 转换历史记录列表 */
export default function LabHistoryPanel({
  history,
  existingOutputs,
  converting,
  onClearHistory,
  onDeleteHistory,
  onBackToModels,
  onReconvertHistory,
}: Props) {
  const { t } = useI18n();

  return (
    <>
      <div className="lab-toolbar">
        <div className="lab-card-title">
          <div className="lab-title-line">
            <h3>{t("lab.historyTitle")}</h3>
          </div>
          <span className="lab-count-tag">
            {t("lab.historyCount", { count: history.length })}
          </span>
        </div>
        <div className="lab-card-actions">
          {history.length > 0 && (
            <button
              type="button"
              className="secondary-button compact"
              onClick={() => void onClearHistory()}
            >
              <Trash2 size={12} />
              {t("lab.clearHistory")}
            </button>
          )}
          <button
            type="button"
            className="secondary-button compact"
            onClick={onBackToModels}
          >
            <ArrowLeft size={13} />
            {t("lab.backToModels")}
          </button>
        </div>
      </div>

      {history.length > 0 ? (
        <div className="lab-history-list">
          {history.map((item) => {
            const isOk = item.status === "success";
            const isBasaltItem =
              item.targetFormat === "basalt" ||
              item.outputPath.trim().toLowerCase().endsWith(".basalt");
            const outputExists = Boolean(
              isOk && existingOutputs.has(normalizePathKey(item.outputPath)),
            );
            const dur = formatDuration(item.durationSec);
            return (
              <div key={item.id} className="lab-history-row">
                <div className="lab-history-head">
                  <div className="lab-history-title">
                    <span className={cn("convert-pill", isOk ? "ok" : "err")}>
                      {isOk ? <Check size={11} /> : <AlertTriangle size={11} />}
                      {isOk ? t("lab.historySuccess") : t("lab.historyFailed")}
                    </span>
                    <span className="convert-pill neutral">
                      {isBasaltItem ? "Basalt" : "NInfer"}
                    </span>
                    <strong>{item.sourceName || fileName(item.sourcePath)}</strong>
                    {item.includeMtp && <span className="convert-pill neutral">MTP</span>}
                    {item.visionPath && (
                      <span className="convert-pill neutral">{t("lab.historyVisionTag")}</span>
                    )}
                  </div>
                  <div className="lab-history-actions">
                    {isOk && item.sizeBytes ? (
                      <span className="lab-history-meta-text">{formatBytes(item.sizeBytes)}</span>
                    ) : null}
                    {dur && (
                      <span className="lab-history-meta-text">
                        <Clock size={11} />
                        {dur}
                      </span>
                    )}
                    <span className="lab-history-time">{formatHistoryTime(item.createdAt)}</span>
                    {outputExists && (
                      <button
                        type="button"
                        className="secondary-button compact"
                        onClick={() => void revealInFolder(item.outputPath)}
                      >
                        <FolderOpen size={12} />
                        {t("convert.revealOutput")}
                      </button>
                    )}
                    <button
                      type="button"
                      className="secondary-button compact"
                      disabled={converting}
                      onClick={() => void onReconvertHistory(item)}
                    >
                      <ArrowRightLeft size={12} />
                      {t("lab.reconvertBtn")}
                    </button>
                    <button
                      type="button"
                      className="ghost-icon"
                      title={t("lab.deleteHistoryItem")}
                      aria-label={t("lab.deleteHistoryItem")}
                      onClick={() => void onDeleteHistory(item.id)}
                    >
                      <Trash2 size={14} />
                    </button>
                  </div>
                </div>

                <div className="lab-history-path-summary">
                  <span title={item.sourcePath}>{compactFilePath(item.sourcePath)}</span>
                  <span className="lab-history-arrow" aria-hidden="true">→</span>
                  <span title={item.outputPath}>{compactFilePath(item.outputPath)}</span>
                  {isOk && !outputExists && (
                    <em className="lab-history-missing">{t("lab.historyOutputMissing")}</em>
                  )}
                </div>

                {!isOk && item.error && <div className="convert-alert">{item.error}</div>}
              </div>
            );
          })}
        </div>
      ) : (
        <div className="lab-empty">
          <History size={22} />
          <p>{t("lab.historyEmpty")}</p>
          <button
            type="button"
            className="secondary-button compact"
            onClick={onBackToModels}
          >
            <ArrowLeft size={13} />
            {t("lab.backToModels")}
          </button>
        </div>
      )}
    </>
  );
}
