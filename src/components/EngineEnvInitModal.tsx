import { useCallback, useEffect, useRef, useState } from "react";
import { AlertTriangle, Check, Copy, FolderOpen, Loader2, RefreshCw, Terminal, X } from "lucide-react";
import { useI18n } from "../i18n";
import { inspectEngineEnv, launchEngineEnvInit, revealInFolder, writeClipboard } from "../tauri";
import type { EngineEnvInitMode, EngineEnvStatus, OfficialManagedEngineType } from "../types";
import { cn } from "../utils";

interface Props {
  open: boolean;
  engineType: OfficialManagedEngineType;
  initialStatus: EngineEnvStatus | null;
  probePath?: string;
  reason?: string | null;
  onClose: () => void;
  onEnvUpdated?: (status: EngineEnvStatus) => void;
}

export default function EngineEnvInitModal({
  open,
  engineType,
  initialStatus,
  probePath,
  reason,
  onClose,
  onEnvUpdated,
}: Props) {
  const { t } = useI18n();
  const [status, setStatus] = useState<EngineEnvStatus | null>(initialStatus);
  const [checking, setChecking] = useState(false);
  const [launchingMode, setLaunchingMode] = useState<EngineEnvInitMode | null>(null);
  const [copied, setCopied] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [launchedNotice, setLaunchedNotice] = useState(false);
  const autoCheckBusyRef = useRef(false);

  const probeTarget = probePath || status?.exePath || status?.rootDir || "";

  const runSilentRecheck = useCallback(async () => {
    if (!probeTarget || autoCheckBusyRef.current) return;
    autoCheckBusyRef.current = true;
    try {
      const next = await inspectEngineEnv(engineType, probeTarget);
      setStatus(next);
      onEnvUpdated?.(next);
      if (next.venvReady && next.exeExists) {
        setLaunchedNotice(false);
      }
    } catch {
      /* 自动静默探测失败不覆盖用户界面错误 */
    } finally {
      autoCheckBusyRef.current = false;
    }
  }, [engineType, onEnvUpdated, probeTarget]);

  useEffect(() => {
    setStatus(initialStatus);
    setError(null);
    setLaunchedNotice(false);
  }, [initialStatus, open]);

  useEffect(() => {
    if (!open) return;
    if (!initialStatus && probePath) {
      void runSilentRecheck();
    }
  }, [open, initialStatus, probePath, runSilentRecheck]);

  // 触发终端初始化后：每 3 秒自动静默检测环境 + 切回 CookLLM 窗口瞬间立即检测，无需用户手动点「重新检测」
  useEffect(() => {
    if (!open || !launchedNotice || !probeTarget) return;
    const onFocus = () => {
      void runSilentRecheck();
    };
    window.addEventListener("focus", onFocus);
    const timer = window.setInterval(() => {
      void runSilentRecheck();
    }, 3000);
    return () => {
      window.removeEventListener("focus", onFocus);
      window.clearInterval(timer);
    };
  }, [open, launchedNotice, probeTarget, runSilentRecheck]);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        e.stopPropagation();
        onClose();
      }
    };
    window.addEventListener("keydown", onKey, true);
    return () => window.removeEventListener("keydown", onKey, true);
  }, [open, onClose]);

  if (!open) return null;

  const isBasalt = engineType === "basalt";
  const engineLabel = isBasalt ? "Basalt" : "PolyStrata";
  const rootDir = status?.rootDir || "";

  const officialCommands = isBasalt
    ? "py -3.12 -m venv .venv\n.venv\\Scripts\\pip install -r requirements.txt"
    : "cd terminal\npy -3.12 -m venv .venv\n.venv\\Scripts\\pip install -r requirements.txt\n.venv\\Scripts\\pip install nvidia-cublas==13.0.2.14 nvidia-cuda-runtime==13.0.96";

  const handleRecheck = async () => {
    const target = probePath || status?.exePath || status?.rootDir;
    if (!target) return;
    setChecking(true);
    setError(null);
    try {
      const next = await inspectEngineEnv(engineType, target);
      setStatus(next);
      onEnvUpdated?.(next);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setChecking(false);
    }
  };

  const handleLaunch = async (mode: EngineEnvInitMode) => {
    if (!rootDir) return;
    setLaunchingMode(mode);
    setError(null);
    try {
      await launchEngineEnvInit(engineType, rootDir, mode);
      setLaunchedNotice(true);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLaunchingMode(null);
    }
  };

  const handleCopy = async () => {
    try {
      if (navigator.clipboard?.writeText) {
        await navigator.clipboard.writeText(officialCommands);
      } else {
        await writeClipboard(officialCommands);
      }
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      try {
        await writeClipboard(officialCommands);
        setCopied(true);
        window.setTimeout(() => setCopied(false), 1800);
      } catch { /* ignore */ }
    }
  };

  const allReady = Boolean(status?.venvReady && status?.exeExists && status?.asciiPathOk);

  const reasonBanner =
    reason === "requirements_changed"
      ? t("llama.envInit.reasonReqChanged", { engine: engineLabel })
      : reason === "missing_venv"
        ? t("llama.envInit.reasonMissingVenv", { engine: engineLabel })
        : t("llama.envInit.reasonDefault", { engine: engineLabel });

  return (
    <div
      className="modal-backdrop engine-hub-backdrop"
      onMouseDown={(e) => {
        e.stopPropagation();
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="confirm-modal engine-env-modal" role="dialog" aria-modal="true" aria-label={t("llama.envInit.title", { engine: engineLabel })}>
        <header className="engine-env-header">
          <div className="engine-env-title-wrap">
            <span className="engine-env-icon">
              <Terminal size={17} />
            </span>
            <div>
              <h2>{t("llama.envInit.title", { engine: engineLabel })}</h2>
              <p className="engine-env-subtitle">{reasonBanner}</p>
            </div>
          </div>
          <button type="button" className="ghost-icon" aria-label={t("ariaClose")} onClick={onClose}>
            <X size={17} />
          </button>
        </header>

        <div className="confirm-modal-body engine-env-body">
          {/* 根目录路径行 */}
          {rootDir && (
            <div className="engine-env-path-bar">
              <span className="engine-env-path-label">{t("llama.envInit.installDir")}</span>
              <code className="engine-env-path-value" title={rootDir}>{rootDir}</code>
              <button
                type="button"
                className="secondary-button compact"
                onClick={() => void revealInFolder(rootDir)}
              >
                <FolderOpen size={12} />
                <span>{t("llama.openFolder")}</span>
              </button>
            </div>
          )}

          {/* 环境状态检查清单 */}
          <div className="engine-env-checklist">
            <div className="engine-env-check-item">
              <span className={cn("engine-env-dot", status?.venvReady ? "ok" : "warn")}>
                {status?.venvReady ? <Check size={11} /> : <AlertTriangle size={11} />}
              </span>
              <div className="engine-env-check-copy">
                <div className="engine-env-check-title">
                  {isBasalt ? t("llama.envInit.basaltVenvLabel") : t("llama.envInit.polyVenvLabel")}
                </div>
                <div className="engine-env-check-desc">
                  {status?.venvReady
                    ? t("llama.envInit.venvReady", { path: status.venvPython || ".venv" })
                    : t("llama.envInit.venvMissing")}
                </div>
              </div>
              <span className={cn("engine-badge", status?.venvReady ? "ok" : "warn")}>
                {status?.venvReady ? t("llama.envInit.statusReady") : t("llama.envInit.statusNeeded")}
              </span>
            </div>

            <div className="engine-env-check-item">
              <span className={cn("engine-env-dot", status?.pythonFound || status?.venvReady ? "ok" : "warn")}>
                {status?.pythonFound || status?.venvReady ? <Check size={11} /> : <AlertTriangle size={11} />}
              </span>
              <div className="engine-env-check-copy">
                <div className="engine-env-check-title">
                  {isBasalt ? t("llama.envInit.python312Label") : t("llama.envInit.python310Label")}
                </div>
                <div className="engine-env-check-desc">
                  {status?.pythonFound
                    ? t("llama.envInit.pythonFound", { ver: status.pythonVersion || "", cmd: status.pythonCmd || "python" })
                    : isBasalt
                      ? t("llama.envInit.pythonMissingBasalt")
                      : t("llama.envInit.pythonMissingPoly")}
                </div>
              </div>
              <span className={cn("engine-badge", status?.pythonFound || status?.venvReady ? "ok" : "warn")}>
                {status?.pythonFound || status?.venvReady ? t("llama.envInit.statusReady") : t("llama.envInit.statusMissing")}
              </span>
            </div>

            <div className="engine-env-check-item">
              <span className={cn("engine-env-dot", status?.cudaReady ? "ok" : "info")}>
                {status?.cudaReady ? <Check size={11} /> : <AlertTriangle size={11} />}
              </span>
              <div className="engine-env-check-copy">
                <div className="engine-env-check-title">{t("llama.envInit.cudaLabel")}</div>
                <div className="engine-env-check-desc">
                  {status?.cudaReady
                    ? t("llama.envInit.cudaReady", { source: status.cudaSource || "CUDA 13" })
                    : isBasalt
                      ? t("llama.envInit.cudaMissingBasalt")
                      : t("llama.envInit.cudaMissingPoly")}
                </div>
              </div>
              <span className={cn("engine-badge", status?.cudaReady ? "ok" : "warn")}>
                {status?.cudaReady ? t("llama.envInit.statusReady") : t("llama.envInit.statusOptional")}
              </span>
            </div>

            {!isBasalt && status && !status.asciiPathOk && (
              <div className="engine-env-check-item">
                <span className="engine-env-dot warn"><AlertTriangle size={11} /></span>
                <div className="engine-env-check-copy">
                  <div className="engine-env-check-title">{t("llama.envInit.asciiLabel")}</div>
                  <div className="engine-env-check-desc">{t("llama.envInit.asciiWarn")}</div>
                </div>
                <span className="engine-badge warn">{t("llama.envInit.statusNeeded")}</span>
              </div>
            )}
          </div>

          {/* 官方命令预览 */}
          <div className="engine-env-cmd-box">
            <div className="engine-env-cmd-head">
              <span>{t("llama.envInit.officialCmdTitle")}</span>
              <button type="button" className="ghost-icon compact engine-env-copy-btn" onClick={() => void handleCopy()}>
                {copied ? <Check size={12} /> : <Copy size={12} />}
                <span>{copied ? t("copied") : t("copy")}</span>
              </button>
            </div>
            <pre className="engine-env-cmd-pre">{officialCommands}</pre>
            <p className="engine-env-cmd-note">
              {isBasalt ? t("llama.envInit.basaltNote") : t("llama.envInit.polyNote")}
            </p>
          </div>

          {launchedNotice && (
            <div className="engine-env-notice">
              <Check size={14} />
              <span>{t("llama.envInit.launchedTip")}</span>
            </div>
          )}

          {allReady && (
            <div className="engine-env-notice ready">
              <Check size={14} />
              <span>{t("llama.envInit.allReadyTip", { engine: engineLabel })}</span>
            </div>
          )}

          {error && <p className="import-error">{error}</p>}
        </div>

        <footer className="engine-env-footer">
          <div className="engine-env-footer-left">
            <button
              type="button"
              className="secondary-button compact"
              disabled={checking || !rootDir}
              onClick={() => void handleRecheck()}
            >
              <RefreshCw size={13} className={checking ? "spin" : ""} />
              <span>{t("llama.envInit.recheckBtn")}</span>
            </button>
          </div>

          <div className="engine-env-footer-right">
            {isBasalt ? (
              <button
                type="button"
                className="primary-button compact"
                disabled={launchingMode !== null || !rootDir}
                onClick={() => void handleLaunch("basalt_venv")}
              >
                {launchingMode === "basalt_venv" ? <Loader2 size={13} className="spin" /> : <Terminal size={13} />}
                <span>{t("llama.envInit.runBasaltBtn")}</span>
              </button>
            ) : (
              <button
                type="button"
                className="primary-button compact"
                disabled={launchingMode !== null || !rootDir}
                onClick={() => void handleLaunch("polystrata_venv_only")}
              >
                {launchingMode === "polystrata_venv_only" ? <Loader2 size={13} className="spin" /> : <Terminal size={13} />}
                <span>{t("llama.envInit.runPolyVenvBtn")}</span>
              </button>
            )}
            <button type="button" className="secondary-button compact" onClick={onClose}>
              <span>{allReady ? t("done") : t("close")}</span>
            </button>
          </div>
        </footer>
      </div>
    </div>
  );
}
