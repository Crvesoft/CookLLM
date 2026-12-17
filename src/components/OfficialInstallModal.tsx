import { Check, Cpu, X } from "lucide-react";
import { useI18n } from "../i18n";
import type { DownloadProgress } from "../tauri";
import type { OfficialManagedEngineType } from "../types";
import { formatBytes, formatMB } from "../utils";

interface Props {
  engineType: OfficialManagedEngineType | "llamacpp";
  progress: DownloadProgress | null;
  installing: boolean;
  onCancel: () => void;
  onClose: () => void;
}

export default function OfficialInstallModal({
  engineType,
  progress,
  installing,
  onCancel,
  onClose,
}: Props) {
  const { t } = useI18n();
  if (!progress) return null;

  const engineLabel =
    engineType === "llamacpp"
      ? "llama.cpp"
      : engineType === "basalt"
        ? "Basalt"
        : "PolyStrata";
  const exactProgressPercent =
    progress.phase === "done"
      ? 100
      : progress.total > 0
        ? Math.min(100, Math.max(0, (progress.downloaded / progress.total) * 100))
        : Math.min(100, Math.max(0, progress.percent || 0));
  const progressPercent = Math.min(100, Math.floor(exactProgressPercent));
  const isIndeterminate = progress.phase === "download" && progress.total === 0;
  const speedText = progress.speedBps > 0 ? `${formatBytes(progress.speedBps)}/s` : "";
  const sizeText =
    progress.downloaded > 0 || progress.total > 0
      ? progress.total > 0
        ? `${formatMB(progress.downloaded)} / ${formatMB(progress.total)}`
        : `${formatMB(progress.downloaded)}`
      : "";

  return (
    <div className="modal-backdrop">
      <div className="import-modal download-modal" role="dialog" aria-modal="true">
        <header className="update-modal-header">
          <div className="update-modal-title">
            <Cpu size={17} className="update-modal-icon" />
            <h2>{t("llama.officialInstallModalTitle", { engine: engineLabel })}</h2>
          </div>
          {installing && progress.phase !== "done" && (
            <button type="button" className="ghost-icon" onClick={onCancel} title={t("llama.cancelUpdate")}>
              <X size={18} />
            </button>
          )}
        </header>

        <div className="download-body">
          {progress.phase === "done" ? (
            <div className="download-done-simple">
              <div className="download-done-icon">
                <Check size={24} strokeWidth={2.4} />
              </div>
              <div className="download-done-info">
                <h3>{t("llama.officialInstallDoneTitle", { engine: engineLabel })}</h3>
                <p>{t("llama.officialInstallDoneDesc")}</p>
              </div>
            </div>
          ) : (
            <div className="download-minimal">
              <div className="download-minimal-header">
                <div className="download-minimal-left">
                  <span className="download-status-dot" />
                  <span className="download-status-title">
                    {progress.phase === "extract"
                      ? t("llama.phaseExtract")
                      : progress.phase === "install"
                        ? t("llama.phaseInstall")
                        : t("llama.phaseDownload")}
                  </span>
                  {speedText && progress.phase === "download" && (
                    <span className="download-status-speed">{speedText}</span>
                  )}
                </div>
                <div className="download-minimal-right">
                  {sizeText && progress.phase === "download" && (
                    <span className="download-status-size">{sizeText}</span>
                  )}
                  {!isIndeterminate && (
                    <span className="download-status-percent">{progressPercent}%</span>
                  )}
                </div>
              </div>

              <div className="download-bar">
                <div
                  key={isIndeterminate ? "indeterminate" : progress.phase}
                  className={`download-bar-inner${isIndeterminate ? " indeterminate" : ""}`}
                  style={isIndeterminate ? undefined : { width: `${exactProgressPercent.toFixed(2)}%` }}
                />
              </div>

              <div className="download-minimal-sub">
                <span className="download-minimal-hint">
                  {progress.message || t("llama.phaseDownloadHint")}
                </span>
                <span className="download-minimal-tag">{engineLabel}</span>
              </div>
            </div>
          )}
        </div>

        <footer>
          {progress.phase === "done" ? (
            <button type="button" className="primary-button" onClick={onClose}>
              <Check size={14} />
              <span>{t("done")}</span>
            </button>
          ) : installing ? (
            <button type="button" className="secondary-button" onClick={onCancel}>
              <X size={14} />
              <span>{t("llama.cancelUpdate")}</span>
            </button>
          ) : (
            <button type="button" className="secondary-button" onClick={onClose}>
              <X size={14} />
              <span>{t("close")}</span>
            </button>
          )}
        </footer>
      </div>
    </div>
  );
}
