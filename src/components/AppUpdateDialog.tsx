import { AlertTriangle, ArrowRight, Clock, Download, ExternalLink, FileText, Loader2, PackageCheck, RefreshCw, RotateCw, Sparkles, X } from "lucide-react";
import { APP_VERSION } from "../data";
import { useI18n } from "../i18n";
import { openExternal, type DownloadProgress, type UpdateCheckResult } from "../tauri";
import type { AppUpdatePhase } from "../types";
import { formatBytes, formatMB } from "../utils";
import ChangelogViewer from "./ChangelogViewer";

interface AppUpdateDialogProps {
  open: boolean;
  update: UpdateCheckResult | null;
  phase: AppUpdatePhase;
  progress: DownloadProgress | null;
  error: string;
  scheduledOnExit: boolean;
  serviceRunning: boolean;
  onStartDownload: () => Promise<unknown>;
  onCancelDownload: () => Promise<void>;
  onRestartToUpdate: () => Promise<void>;
  onToggleScheduleOnExit: () => Promise<void>;
  onClose: () => void;
}

export default function AppUpdateDialog({
  open,
  update,
  phase,
  progress,
  error,
  scheduledOnExit,
  serviceRunning,
  onStartDownload,
  onCancelDownload,
  onRestartToUpdate,
  onToggleScheduleOnExit,
  onClose,
}: AppUpdateDialogProps) {
  const { t } = useI18n();

  if (!open || !update) return null;

  const isMsi = update.installKind === "msi" || Boolean(update.assetName?.toLowerCase().endsWith(".msi"));
  const hasInstaller = Boolean(update.assetUrl && update.assetName);
  const speedText = progress?.speedBps ? `${formatBytes(progress.speedBps)}/s` : "";
  const sizeText = progress && (progress.downloaded > 0 || progress.total > 0)
    ? progress.total > 0
      ? `${formatMB(progress.downloaded)} / ${formatMB(progress.total)}`
      : formatMB(progress.downloaded)
    : "";
  const exactPercent =
    phase === "downloading" && progress
      ? progress.total > 0
        ? Math.min(100, Math.max(0, (progress.downloaded / progress.total) * 100))
        : Math.min(100, Math.max(0, progress.percent))
      : phase === "ready" || phase === "launching"
        ? 100
        : 0;
  const percent = Math.min(100, Math.floor(exactPercent));
  // 下载中允许关闭弹窗，下载任务会在后台持续进行并在顶栏胶囊显示实时进度
  const canClose = phase !== "launching";

  return (
    <div className="modal-backdrop" onMouseDown={(event) => event.target === event.currentTarget && canClose && onClose()}>
      <section className="import-modal update-modal" aria-live="polite" role="dialog" aria-modal="true">
        <header className="update-modal-header">
          <div className="update-modal-title">
            <Sparkles size={17} className="update-modal-icon" />
            <h2>{t("update.dialogTitle")}</h2>
            {update.latestTag && <span className="update-modal-tag">{update.latestTag}</span>}
          </div>
          {canClose && <button className="ghost-icon" onClick={onClose} aria-label={t("cancel")}><X size={18} /></button>}
        </header>

        {phase === "downloading" ? (
          <div className="update-body">
            <div className="download-minimal">
              <div className="download-minimal-header">
                <div className="download-minimal-left">
                  <span className="download-status-dot" />
                  <span className="download-status-title">{t("update.downloadingTitle")}</span>
                  {speedText && <span className="download-status-speed">{speedText}</span>}
                </div>
                <div className="download-minimal-right">
                  {sizeText && <span className="download-status-size">{sizeText}</span>}
                  <span className="download-status-percent">{percent}%</span>
                </div>
              </div>

              <div className="download-bar">
                <div className="download-bar-inner" style={{ width: `${exactPercent.toFixed(2)}%` }} />
              </div>

              <div className="download-minimal-sub">
                <span className="download-minimal-hint">{t("update.downloadingHint")}</span>
                {update.assetName && (
                  <span className="download-minimal-tag">
                    {isMsi ? t("update.badgeHotMsi") : t("update.badgeHotNsis")}
                  </span>
                )}
              </div>
            </div>
          </div>
        ) : phase === "launching" ? (
          <div className="update-body">
            <div className="download-done-simple">
              <div className="download-done-icon spin">
                <Loader2 size={24} />
              </div>
              <div className="download-done-info">
                <h3>{t("update.launchingTitle")}</h3>
                <p>{t("update.launching")}</p>
              </div>
            </div>
          </div>
        ) : phase === "error" ? (
          <div className="update-body">
            <div className="download-done-simple">
              <div className="download-done-icon error">
                <AlertTriangle size={24} />
              </div>
              <div className="download-done-info">
                <h3>{t("update.errorTitle")}</h3>
                <p>{error}</p>
              </div>
            </div>
          </div>
        ) : (
          <div className="update-body">
            <div className="update-version-card">
              <div className="update-version-col">
                <span className="update-version-tag">{t("update.currentVersion")}</span>
                <strong>v{APP_VERSION}</strong>
              </div>
              <div className="update-version-arrow">
                <ArrowRight size={15} />
              </div>
              <div className="update-version-col highlight">
                <span className="update-version-tag new">{t("update.latestVersion")}</span>
                <strong>{update.latestTag}</strong>
              </div>
              {hasInstaller && (
                <div className="update-asset-pill" title={update.assetName || undefined}>
                  <PackageCheck size={13} />
                  <span>
                    {isMsi ? t("update.badgeHotMsi") : t("update.badgeHotNsis")}
                    {update.assetSize ? ` · ${formatMB(update.assetSize)}` : ""}
                  </span>
                </div>
              )}
            </div>

            {phase === "ready" && serviceRunning && !scheduledOnExit && (
              <div className="update-running-warn">
                <AlertTriangle size={14} />
                <span>{t("update.runningWarning")}</span>
              </div>
            )}

            <div className="update-changelog-wrap">
              <div className="update-changelog-header">
                <FileText size={13} />
                <strong>{t("update.changelog")}</strong>
              </div>
              <div className="update-changelog-content">
                <ChangelogViewer content={update.releaseNotes?.trim() || t("update.noChangelog")} />
              </div>
            </div>
          </div>
        )}

        <footer>
          {phase === "ready" ? (
            <>
              <button className="secondary-button" onClick={() => void onToggleScheduleOnExit()}>
                <Clock size={14} />
                {scheduledOnExit ? t("update.cancelOnExit") : t("update.installOnExit")}
              </button>
              <button className="primary-button update-button" onClick={() => void onRestartToUpdate()}>
                <RotateCw size={14} />
                {t("update.installReady")}
              </button>
            </>
          ) : phase === "downloading" ? (
            <>
              <button className="secondary-button" onClick={() => void onCancelDownload()}>
                <X size={14} />
                {t("update.cancelDownload")}
              </button>
              <button className="primary-button update-button" onClick={onClose}>
                {t("update.continueInBg")}
              </button>
            </>
          ) : phase === "launching" ? (
            <span className="download-footer-hint">{t("update.launchingHint")}</span>
          ) : phase === "error" ? (
            <>
              <button className="secondary-button" onClick={onClose}>{t("update.later")}</button>
              <button className="primary-button update-button" onClick={() => void onStartDownload()}>
                <RefreshCw size={14} />
                {t("retry")}
              </button>
            </>
          ) : hasInstaller ? (
            <>
              <button className="secondary-button" onClick={onClose}>{t("update.later")}</button>
              <button className="primary-button update-button" onClick={() => void onStartDownload()}>
                <Download size={14} />
                {t("update.installNow")}
              </button>
            </>
          ) : (
            <>
              <button className="secondary-button" onClick={onClose}>{t("update.later")}</button>
              <button className="primary-button update-button" onClick={() => void openExternal(update.releaseUrl)}>
                <ExternalLink size={14} />
                {t("update.openReleasePage")}
              </button>
            </>
          )}
        </footer>
      </section>
    </div>
  );
}
