import {
  Check,
  ChevronDown,
  ChevronUp,
  Download,
  FolderOpen,
  HardDriveDownload,
  Loader2,
  Package,
  RefreshCw,
  RotateCcw,
  SlidersHorizontal,
  Trash2,
} from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { DEFAULT_NINFER_CONVERTER_REPO } from "../../data";
import { useI18n } from "../../i18n";
import type {
  AppConfig,
  NinferConverterDownloadProgress,
  NinferConverterRelease,
  NinferConverterStatus,
} from "../../types";
import { cn, formatBytes, formatMB } from "../../utils";

interface Props {
  config: AppConfig;
  converterStatus: NinferConverterStatus | null;
  remoteRelease: NinferConverterRelease | null;
  checkingRelease: boolean;
  downloadingBundle: boolean;
  downloadProgress: NinferConverterDownloadProgress | null;
  bundleError: string | null;
  converting: boolean;
  onCheckRelease: (repo?: string, silent?: boolean) => Promise<NinferConverterRelease | null>;
  onDownloadBundle: (repo?: string) => Promise<NinferConverterStatus | null>;
  onCancelDownload: () => void;
  onImportBundleZip: () => Promise<NinferConverterStatus | null>;
  onPickBundleDir: () => Promise<NinferConverterStatus | null>;
  onUninstallBundle: () => Promise<NinferConverterStatus | null>;
  onSaveRepo: (repo: string) => Promise<string | null>;
  onResetRepo: () => Promise<string | null>;
}

/** 实验室：NInfer 转换整合包环境状态、按需下载/更新与目录/仓库配置卡 */
export default function LabBundleCard({
  config,
  converterStatus,
  remoteRelease,
  checkingRelease,
  downloadingBundle,
  downloadProgress,
  bundleError,
  converting,
  onCheckRelease,
  onDownloadBundle,
  onCancelDownload,
  onImportBundleZip,
  onPickBundleDir,
  onUninstallBundle,
  onSaveRepo,
  onResetRepo,
}: Props) {
  const { t } = useI18n();
  const [bundleSettingsOpen, setBundleSettingsOpen] = useState(false);
  const [checkDone, setCheckDone] = useState(false);
  const checkDoneTimerRef = useRef<number | null>(null);
  const [repoInput, setRepoInput] = useState(
    config.ninferConverterRepo || converterStatus?.repo || DEFAULT_NINFER_CONVERTER_REPO,
  );

  useEffect(() => {
    return () => {
      if (checkDoneTimerRef.current) window.clearTimeout(checkDoneTimerRef.current);
    };
  }, []);

  useEffect(() => {
    const nextRepo =
      config.ninferConverterRepo || converterStatus?.repo || DEFAULT_NINFER_CONVERTER_REPO;
    setRepoInput(nextRepo);
  }, [config.ninferConverterRepo, converterStatus?.repo]);

  const handleManualCheckRelease = async () => {
    if (checkingRelease || downloadingBundle || converting) return;
    setCheckDone(false);
    const rel = await onCheckRelease(repoInput);
    if (rel?.upToDate) {
      setCheckDone(true);
      if (checkDoneTimerRef.current) window.clearTimeout(checkDoneTimerRef.current);
      checkDoneTimerRef.current = window.setTimeout(() => setCheckDone(false), 2500);
    }
  };

  const activeRepo =
    config.ninferConverterRepo || converterStatus?.repo || DEFAULT_NINFER_CONVERTER_REPO;
  const isCustomRepo =
    activeRepo.trim().toLowerCase() !== DEFAULT_NINFER_CONVERTER_REPO.toLowerCase();
  const isRepoInputDefault =
    !isCustomRepo &&
    repoInput.trim().toLowerCase() === DEFAULT_NINFER_CONVERTER_REPO.toLowerCase();

  const hasRemoteUpdate = Boolean(
    converterStatus?.ready && remoteRelease?.tag && !remoteRelease.upToDate,
  );
  const needsPrimaryDownload = !converterStatus?.ready || hasRemoteUpdate;
  const dlSpeed =
    downloadProgress && downloadProgress.speedBps > 0
      ? `${formatBytes(downloadProgress.speedBps)}/s`
      : "";
  const dlSize =
    downloadProgress && (downloadProgress.downloaded > 0 || downloadProgress.total > 0)
      ? downloadProgress.total > 0
        ? `${formatMB(downloadProgress.downloaded)} / ${formatMB(downloadProgress.total)}`
        : formatMB(downloadProgress.downloaded)
      : "";

  const bundleSummaryLine = (() => {
    if (!converterStatus?.ready) {
      return t("convert.bundleNotInstalledHint");
    }
    if (hasRemoteUpdate && remoteRelease?.tag) {
      return remoteRelease.assetSize
        ? t("convert.bundleSummaryUpdate", {
            tag: remoteRelease.tag,
            size: formatBytes(remoteRelease.assetSize),
          })
        : t("convert.bundleSummaryUpdateNoSize", { tag: remoteRelease.tag });
    }
    if (isCustomRepo) {
      return t("convert.bundleSummaryCustomRepo", { repo: activeRepo });
    }
    if (!remoteRelease) {
      return t("convert.bundleSummaryInstalled", { repo: activeRepo });
    }
    return t("convert.bundleSummaryReady", { repo: activeRepo });
  })();

  return (
    <div className="lab-card lab-bundle-card">
      <div className="lab-bundle-row">
        <div className="lab-bundle-lead">
          <div className={cn("lab-bundle-icon", converterStatus?.ready && "ready")}>
            <Package size={16} />
          </div>
          <div className="lab-bundle-text">
            <div className="lab-bundle-title-row">
              <h3>{t("convert.bundleTitle")}</h3>
              {converterStatus?.ready ? (
                <>
                  <span className="convert-pill ok">
                    <Check size={11} />
                    {converterStatus.localVersion
                      ? t("convert.bundleReady", { version: converterStatus.localVersion })
                      : t("convert.bundleReadyUnknown")}
                  </span>
                  <span className="convert-pill neutral">NInfer</span>
                  {converterStatus.supportsBasalt && (
                    <span className="convert-pill neutral">Basalt</span>
                  )}
                </>
              ) : converterStatus?.installed ? (
                <span className="convert-pill warn">{t("convert.bundleIncomplete")}</span>
              ) : (
                <span className="convert-pill neutral">{t("convert.bundleMissing")}</span>
              )}
              {hasRemoteUpdate && remoteRelease?.tag && (
                <span className="convert-pill warn">
                  {t("convert.bundleUpdateAvailable", { tag: remoteRelease.tag })}
                </span>
              )}
            </div>
            <p className="lab-bundle-sub">{bundleSummaryLine}</p>
          </div>
        </div>

        <div className="lab-bundle-actions">
          {downloadingBundle ? (
            <button
              type="button"
              className="secondary-button compact"
              onClick={onCancelDownload}
            >
              {t("convert.cancelDownload")}
            </button>
          ) : needsPrimaryDownload ? (
            <>
              <button
                type="button"
                className="primary-button compact"
                disabled={converting}
                onClick={() => void onDownloadBundle(repoInput)}
              >
                <Download size={13} />
                {hasRemoteUpdate && remoteRelease?.tag
                  ? t("convert.updateBundle", { tag: remoteRelease.tag })
                  : remoteRelease?.tag
                    ? t("convert.downloadBundleTag", { tag: remoteRelease.tag })
                    : t("convert.downloadBundle")}
              </button>
              {!converterStatus?.ready && (
                <button
                  type="button"
                  className="secondary-button compact"
                  disabled={converting}
                  onClick={() => void onImportBundleZip()}
                >
                  <HardDriveDownload size={12} />
                  {t("convert.importZip")}
                </button>
              )}
            </>
          ) : (
            <button
              type="button"
              className="secondary-button compact"
              disabled={checkingRelease || converting}
              onClick={() => void handleManualCheckRelease()}
            >
              {checkingRelease ? (
                <Loader2 size={12} className="spin" />
              ) : checkDone ? (
                <Check size={12} />
              ) : (
                <RefreshCw size={12} />
              )}
              {checkingRelease
                ? t("st.checkingUpdate")
                : checkDone
                  ? t("st.checkDoneShort")
                  : t("convert.checkRelease")}
            </button>
          )}

          <button
            type="button"
            className={cn(
              "secondary-button compact lab-bundle-manage-btn",
              bundleSettingsOpen && "active",
            )}
            onClick={() => setBundleSettingsOpen((v) => !v)}
            aria-expanded={bundleSettingsOpen}
          >
            <SlidersHorizontal size={12} />
            <span>{t("convert.bundleManage")}</span>
            {bundleSettingsOpen ? <ChevronUp size={12} /> : <ChevronDown size={12} />}
          </button>
        </div>
      </div>

      {downloadingBundle && downloadProgress && (
        <div className="convert-progress-wrap">
          <div className="convert-progress-bar">
            <div style={{ width: `${Math.min(100, downloadProgress.percent)}%` }} />
          </div>
          <div className="convert-progress-meta">
            <span>{downloadProgress.message || downloadProgress.phase}</span>
            <span>{[dlSize, dlSpeed].filter(Boolean).join(" · ") || `${downloadProgress.percent}%`}</span>
          </div>
        </div>
      )}

      {bundleError && <div className="convert-alert">{bundleError}</div>}

      {bundleSettingsOpen && (
        <div className="lab-bundle-drawer">
          <div className="lab-bundle-drawer-grid">
            <div className="lab-bundle-setting">
              <span className="lab-setting-label">{t("convert.localVersionLabel")}</span>
              <div className="lab-setting-value-row">
                <span className="lab-setting-mono">
                  {converterStatus?.ready
                    ? converterStatus.localVersion || t("convert.versionUnknown")
                    : t("convert.notInstalledShort")}
                  {converterStatus?.upstreamCommit
                    ? ` · ${converterStatus.upstreamCommit.slice(0, 7)}`
                    : ""}
                </span>
                <span className="lab-setting-muted">
                  / {t("convert.remoteVersionLabel")}:{" "}
                  {checkingRelease
                    ? t("convert.checkingVersion")
                    : remoteRelease
                      ? `${remoteRelease.tag}${remoteRelease.assetSize ? ` (${formatBytes(remoteRelease.assetSize)})` : ""}`
                      : t("convert.versionNotChecked")}
                </span>
              </div>
            </div>

            <div className="lab-bundle-setting">
              <span className="lab-setting-label">{t("convert.installDirLabel")}</span>
              <div className="lab-setting-value-row">
                <span
                  className="lab-setting-mono truncate"
                  title={converterStatus?.installDir || ""}
                >
                  {converterStatus?.installDir || "—"}
                </span>
                <button
                  type="button"
                  className="secondary-button compact"
                  disabled={downloadingBundle || converting}
                  onClick={() => void onPickBundleDir()}
                >
                  <FolderOpen size={12} />
                  {t("convert.pickDir")}
                </button>
              </div>
            </div>

            <div className="lab-bundle-setting full">
              <div className="lab-setting-label-row">
                <span className="lab-setting-label">{t("convert.repoShortLabel")}</span>
                <span className="lab-setting-hint">
                  {t("convert.bundleDefaultRepoHint", { repo: DEFAULT_NINFER_CONVERTER_REPO })}
                </span>
              </div>
              <div className="lab-repo-controls">
                <input
                  className="convert-input"
                  value={repoInput}
                  onChange={(e) => setRepoInput(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key !== "Enter") return;
                    e.preventDefault();
                    void onSaveRepo(repoInput).then((saved) => {
                      if (saved) setRepoInput(saved);
                    });
                  }}
                  placeholder={DEFAULT_NINFER_CONVERTER_REPO}
                  disabled={downloadingBundle || converting}
                  aria-label={t("convert.repoLabel")}
                />
                <button
                  type="button"
                  className="secondary-button compact"
                  disabled={downloadingBundle || converting}
                  onClick={() =>
                    void onSaveRepo(repoInput).then((saved) => {
                      if (saved) setRepoInput(saved);
                    })
                  }
                >
                  {t("convert.saveRepo")}
                </button>
                <button
                  type="button"
                  className="secondary-button compact"
                  disabled={downloadingBundle || converting || isRepoInputDefault}
                  title={t("convert.resetRepoTitle", { repo: DEFAULT_NINFER_CONVERTER_REPO })}
                  onClick={() =>
                    void onResetRepo().then((restored) => {
                      if (restored) setRepoInput(restored);
                    })
                  }
                >
                  <RotateCcw size={12} />
                  {t("convert.resetRepo")}
                </button>
              </div>
            </div>
          </div>

          <div className="lab-bundle-drawer-foot">
            <div className="convert-actions-group">
              <button
                type="button"
                className="secondary-button compact"
                disabled={checkingRelease || downloadingBundle || converting}
                onClick={() => void handleManualCheckRelease()}
              >
                {checkingRelease ? (
                  <Loader2 size={12} className="spin" />
                ) : checkDone ? (
                  <Check size={12} />
                ) : (
                  <RefreshCw size={12} />
                )}
                {checkingRelease
                  ? t("st.checkingUpdate")
                  : checkDone
                    ? t("st.checkDoneShort")
                    : t("convert.checkRelease")}
              </button>
              <button
                type="button"
                className="secondary-button compact"
                disabled={downloadingBundle || converting}
                onClick={() => void onImportBundleZip()}
              >
                <HardDriveDownload size={12} />
                {t("convert.importZip")}
              </button>
            </div>

            {converterStatus?.installed && (
              <button
                type="button"
                className="convert-danger-ghost"
                disabled={downloadingBundle || converting}
                onClick={() => void onUninstallBundle()}
              >
                <Trash2 size={12} />
                {t("convert.uninstallBundle")}
              </button>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
