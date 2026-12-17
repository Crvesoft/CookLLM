import { AlertTriangle, Check, ChevronDown, Cpu, Download, Info, Loader2, RefreshCw, RotateCw, Settings, Wrench, X } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { useI18n } from "../../i18n";
import {
  cancelLlamaCppUpdate,
  cancelOfficialEngineUpdate,
  checkLlamaCppUpdate,
  checkOfficialEngineUpdate,
  detectHardware,
  downloadLlamaCpp,
  getLlamaCppStatus,
  inspectEngineEnv,
  installOrUpdateOfficialEngine,
  onDownloadProgress,
  type DownloadProgress,
  type LlamaCppLocalStatus,
  type LlamaCppRelease,
} from "../../tauri";
import type {
  AppConfig,
  EngineEnvStatus,
  LlamaBackend,
  LlamaEngine,
  LlamaLogPayload,
  LlamaReleaseChannel,
  OfficialEngineRelease,
  OfficialManagedEngineType,
} from "../../types";
import {
  cn,
  formatBytes,
  formatEngineBackend,
  formatLlamaReleaseTag,
  formatMB,
  getEngineTypeDisplay,
  isLlamaVersionUpToDate,
} from "../../utils";
import EngineEnvInitModal from "../EngineEnvInitModal";

interface Props {
  config: AppConfig;
  activeEngine?: LlamaEngine;
  engines?: LlamaEngine[];
  onSelectActiveEngine?: (engine: LlamaEngine) => void;
  onPersist: (config: AppConfig, message?: string) => Promise<void>;
  onLog: (line: string, stream?: LlamaLogPayload["stream"]) => void;
  onOpenEngineHub?: () => void;
}

const POLY_HIP_LABELS: Record<string, string> = {
  rdna4: "RDNA 4 (RX 9000)",
  rdna3: "RDNA 3 (RX 7000)",
  rdna2: "RDNA 2 (RX 6000)",
  rdna1: "RDNA 1 (RX 5000)",
  igpu: "Ryzen AI / iGPU",
};

export default function EngineCard({
  config,
  activeEngine,
  engines,
  onSelectActiveEngine,
  onPersist,
  onLog,
  onOpenEngineHub,
}: Props) {
  const { t } = useI18n();
  const [engineStatus, setEngineStatus] = useState<LlamaCppLocalStatus | null>(null);
  const [remote, setRemote] = useState<LlamaCppRelease | null>(null);
  const [officialRemote, setOfficialRemote] = useState<OfficialEngineRelease | null>(null);
  const [checking, setChecking] = useState(false);
  const [backend, setBackend] = useState<LlamaBackend>(config.llamaBackend || "cuda");
  const [cudaVersion, setCudaVersion] = useState(config.llamaCudaVersion || "12");
  const [releaseChannel, setReleaseChannel] = useState<LlamaReleaseChannel>(config.llamaReleaseChannel || "nightly");
  const [channelMenuOpen, setChannelMenuOpen] = useState(false);
  const channelMenuRef = useRef<HTMLDivElement>(null);
  const [cudaMenuOpen, setCudaMenuOpen] = useState(false);
  const cudaMenuRef = useRef<HTMLDivElement>(null);
  const remoteCheckSeqRef = useRef(0);
  const lastCheckedChannelRef = useRef<LlamaReleaseChannel>(config.llamaReleaseChannel || "nightly");

  // PolyStrata 后端与 AMD HIP 架构家族选择
  const [polyBackend, setPolyBackend] = useState<"cuda" | "hip">("cuda");
  const [polyHipFamily, setPolyHipFamily] = useState<string>("rdna3");
  const [hipMenuOpen, setHipMenuOpen] = useState(false);
  const hipMenuRef = useRef<HTMLDivElement>(null);

  // Basalt / PolyStrata 环境检测与初始化弹窗状态
  const [envStatus, setEnvStatus] = useState<EngineEnvStatus | null>(null);
  const [envInitOpen, setEnvInitOpen] = useState(false);
  const [envInitReason, setEnvInitReason] = useState<string | null>(null);

  const [updating, setUpdating] = useState(false);
  const updatingRef = useRef(false);
  const [progress, setProgress] = useState<DownloadProgress | null>(null);
  const [engineError, setEngineError] = useState<string | null>(null);
  const availableEngines = engines && engines.length > 0 ? engines : (config.engines ?? []);

  const activeEngineType = getEngineTypeDisplay(activeEngine?.engineType, activeEngine?.path);
  const isLlamaCppEngine = activeEngineType.key === "llamacpp";
  const officialEngineKey: OfficialManagedEngineType | null =
    activeEngineType.key === "basalt" || activeEngineType.key === "polystrata"
      ? activeEngineType.key
      : null;

  useEffect(() => {
    updatingRef.current = updating;
  }, [updating]);

  useEffect(() => {
    if (config.llamaBackend) setBackend(config.llamaBackend);
    if (config.llamaCudaVersion) setCudaVersion(config.llamaCudaVersion);
  }, [config.llamaBackend, config.llamaCudaVersion]);

  useEffect(() => {
    const nextChannel: LlamaReleaseChannel = config.llamaReleaseChannel || "nightly";
    setReleaseChannel(nextChannel);
    if (isLlamaCppEngine && nextChannel !== lastCheckedChannelRef.current) {
      void ensureRemote(undefined, undefined, true, nextChannel);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [config.llamaReleaseChannel]);

  useEffect(() => {
    if (!cudaMenuOpen) return;
    const handleClickOutside = (e: MouseEvent) => {
      if (cudaMenuRef.current && !cudaMenuRef.current.contains(e.target as Node)) {
        setCudaMenuOpen(false);
      }
    };
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") setCudaMenuOpen(false);
    };
    window.addEventListener("mousedown", handleClickOutside);
    window.addEventListener("keydown", handleKeyDown);
    return () => {
      window.removeEventListener("mousedown", handleClickOutside);
      window.removeEventListener("keydown", handleKeyDown);
    };
  }, [cudaMenuOpen]);

  useEffect(() => {
    if (!channelMenuOpen) return;
    const handleClickOutside = (e: MouseEvent) => {
      if (channelMenuRef.current && !channelMenuRef.current.contains(e.target as Node)) {
        setChannelMenuOpen(false);
      }
    };
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") setChannelMenuOpen(false);
    };
    window.addEventListener("mousedown", handleClickOutside);
    window.addEventListener("keydown", handleKeyDown);
    return () => {
      window.removeEventListener("mousedown", handleClickOutside);
      window.removeEventListener("keydown", handleKeyDown);
    };
  }, [channelMenuOpen]);

  useEffect(() => {
    if (!hipMenuOpen) return;
    const handleClickOutside = (e: MouseEvent) => {
      if (hipMenuRef.current && !hipMenuRef.current.contains(e.target as Node)) {
        setHipMenuOpen(false);
      }
    };
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") setHipMenuOpen(false);
    };
    window.addEventListener("mousedown", handleClickOutside);
    window.addEventListener("keydown", handleKeyDown);
    return () => {
      window.removeEventListener("mousedown", handleClickOutside);
      window.removeEventListener("keydown", handleKeyDown);
    };
  }, [hipMenuOpen]);

  const refreshEngine = async (targetPath?: string) => {
    try {
      const p = targetPath ?? activeEngine?.path ?? config.serverPath;
      const [hw, st] = await Promise.all([
        detectHardware(),
        getLlamaCppStatus(p || undefined),
      ]);
      setEngineStatus(st);
      if (config.llamaBackend) {
        setBackend(config.llamaBackend);
      } else if (hw) {
        setBackend(hw.recommendedBackend);
      } else if (st?.localBackend) {
        setBackend(st.localBackend);
      }

      if (config.llamaCudaVersion) {
        setCudaVersion(config.llamaCudaVersion);
      } else if (st?.cudaVersion) {
        const major = st.cudaVersion.split(".")[0];
        if (major) setCudaVersion(major);
      }

      const detectedKey = getEngineTypeDisplay(st?.engineType || activeEngine?.engineType, p).key;
      if (detectedKey === "polystrata") {
        const b = (st?.localBackend || activeEngine?.backend || "cuda").toLowerCase();
        setPolyBackend(b === "hip" ? "hip" : "cuda");
      }
    } catch { /* 非 Tauri 环境忽略 */ }
  };

  /** 检查 llama.cpp 远程最新版本 */
  const ensureRemote = async (
    overrideBackend?: LlamaBackend,
    overrideCuda?: string,
    silent = false,
    overrideChannel?: LlamaReleaseChannel,
  ): Promise<LlamaCppRelease | null> => {
    const useBackend = overrideBackend ?? backend;
    const useCuda = overrideCuda ?? cudaVersion;
    const useChannel = overrideChannel ?? releaseChannel;
    const seq = ++remoteCheckSeqRef.current;
    lastCheckedChannelRef.current = useChannel;
    setChecking(true);
    if (!silent) setEngineError(null);
    try {
      const result = await checkLlamaCppUpdate(useBackend, useCuda, useChannel);
      if (seq !== remoteCheckSeqRef.current) return null;
      const local = activeEngine?.version || engineStatus?.localVersion || "";
      const isSameBackend = engineStatus?.localBackend ? engineStatus.localBackend === useBackend : true;
      const upToDate = isSameBackend && isLlamaVersionUpToDate(local, result);
      const next = { ...result, upToDate };
      setRemote(next);
      return next;
    } catch (error) {
      if (seq !== remoteCheckSeqRef.current) return null;
      if (!silent) setEngineError(error instanceof Error ? error.message : String(error));
      setRemote(null);
      return null;
    } finally {
      if (seq === remoteCheckSeqRef.current) {
        setChecking(false);
      }
    }
  };

  /** 检查 Basalt / PolyStrata 官方最新 Release */
  const ensureOfficialRemote = async (
    engineType: OfficialManagedEngineType,
    overrideBackend?: "cuda" | "hip",
    overrideHipFamily?: string,
    silent = false,
  ): Promise<OfficialEngineRelease | null> => {
    setChecking(true);
    if (!silent) setEngineError(null);
    const targetPath = activeEngine?.path || config.serverPath || undefined;
    try {
      const result = await checkOfficialEngineUpdate({
        engineType,
        targetPath,
        backend: engineType === "polystrata" ? overrideBackend : "cuda",
        hipFamily: engineType === "polystrata" && (overrideBackend ?? polyBackend) === "hip" ? (overrideHipFamily ?? polyHipFamily) : undefined,
      });
      setOfficialRemote(result);
      if (engineType === "polystrata") {
        if (!overrideBackend && (result.matchBackend === "hip" || result.matchBackend === "cuda")) {
          setPolyBackend(result.matchBackend);
        }
        if (!overrideHipFamily && result.matchHipFamily) {
          setPolyHipFamily(result.matchHipFamily);
        }
      }
      return result;
    } catch (error) {
      if (!silent) setEngineError(error instanceof Error ? error.message : String(error));
      setOfficialRemote(null);
      return null;
    } finally {
      setChecking(false);
    }
  };

  const refreshEnvStatus = async (engineType: OfficialManagedEngineType, pathStr?: string) => {
    const p = pathStr || activeEngine?.path || config.serverPath;
    if (!p) {
      setEnvStatus(null);
      return;
    }
    try {
      const env = await inspectEngineEnv(engineType, p);
      setEnvStatus(env);
    } catch {
      setEnvStatus(null);
    }
  };

  useEffect(() => {
    setEngineError(null);
    void refreshEngine(activeEngine?.path);
    if (isLlamaCppEngine) {
      setOfficialRemote(null);
      setEnvStatus(null);
      void ensureRemote(undefined, undefined, true);
    } else if (officialEngineKey) {
      setRemote(null);
      void ensureOfficialRemote(officialEngineKey, undefined, undefined, true);
      void refreshEnvStatus(officialEngineKey, activeEngine?.path);
    } else {
      setRemote(null);
      setOfficialRemote(null);
      setEnvStatus(null);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [config.serverPath, config.activeEngineId, activeEngineType.key]);

  const runCheck = async () => {
    if (checking) return;
    if (isLlamaCppEngine) {
      await ensureRemote();
    } else if (officialEngineKey) {
      await Promise.all([
        ensureOfficialRemote(
          officialEngineKey,
          officialEngineKey === "polystrata" ? polyBackend : undefined,
          officialEngineKey === "polystrata" && polyBackend === "hip" ? polyHipFamily : undefined,
        ),
        refreshEnvStatus(officialEngineKey),
      ]);
    }
  };

  // 从远程资产提取可用的 CUDA 主版本（去重、降序；远程尚未拉取时提供常用版本候选）
  const discoveredCuda = Array.from(
    new Set(
      (remote?.assets ?? [])
        .filter((asset) => asset.backend === "cuda" && asset.cudaVersion)
        .map((asset) => asset.cudaVersion as string),
    ),
  ).sort((a, b) => Number(b) - Number(a));

  const cudaOptions = discoveredCuda.length > 0 ? discoveredCuda : ["13", "12", "11"];

  const cudaSelectOptions = cudaOptions.map((ver) => {
    const asset = remote?.assets?.find((a) => a.backend === "cuda" && a.cudaVersion === ver);
    const full = asset?.cudaFullVersion || (ver === "12" ? "12.4" : ver === "11" ? "11.8" : ver === "13" ? "13.4" : ver);
    const label = full && full !== ver ? `CUDA ${ver} (${full})` : `CUDA ${ver}`;
    return { value: ver, label, full };
  });

  const getCudaDisplayShort = () => {
    if (cudaVersion && cudaVersion !== "auto") {
      const opt = cudaSelectOptions.find((o) => o.value === cudaVersion);
      if (opt?.full) return opt.full;
      if (cudaVersion === "12") return "12.4";
      if (cudaVersion === "11") return "11.8";
      if (cudaVersion === "13") return "13.4";
      return cudaVersion;
    }
    if (engineStatus?.cudaVersion) return engineStatus.cudaVersion;
    if (activeEngine?.cudaVersion) return activeEngine.cudaVersion;
    return cudaSelectOptions[0]?.full || "12.4";
  };

  const hipFamilyOptions = (officialRemote?.hipFamilies?.length ? officialRemote.hipFamilies : ["rdna4", "rdna3", "rdna2", "rdna1", "igpu"]).map((fam) => ({
    value: fam,
    label: POLY_HIP_LABELS[fam] || fam.toUpperCase(),
  }));

  const cancelUpdate = () => {
    if (officialEngineKey) {
      void cancelOfficialEngineUpdate().catch(() => undefined);
    } else {
      void cancelLlamaCppUpdate().catch(() => undefined);
    }
  };

  const runLlamaUpdate = async (useBackend: LlamaBackend) => {
    if (updating) return;
    setUpdating(true);
    setEngineError(null);
    setProgress({ phase: "download", percent: 0, downloaded: 0, total: 0, speedBps: 0, message: "" });
    let cancelled = false;
    try {
      const path = await downloadLlamaCpp({
        backend: useBackend,
        cudaVersion,
        channel: releaseChannel,
        tag: remote?.tag,
      });
      const parentDir = path.replace(/[/\\][^/\\]+$/, "");
      const newStatus = await getLlamaCppStatus(parentDir).catch(() => null);
      const installedCuda = newStatus?.cudaVersion || (useBackend === "cuda" ? getCudaDisplayShort() : undefined);
      const installedVer = newStatus?.localVersion || (remote ? formatLlamaReleaseTag(remote.tag, remote.buildTag) : undefined);

      const nextEngines = config.engines && config.engines.length > 0 ? [...config.engines] : [];
      if (config.activeEngineId && nextEngines.length > 0) {
        const idx = nextEngines.findIndex((e) => e.id === config.activeEngineId);
        if (idx >= 0) {
          nextEngines[idx] = {
            ...nextEngines[idx],
            path,
            backend: useBackend,
            cudaVersion: installedCuda,
            version: installedVer,
          };
        }
      } else if (nextEngines.length > 0) {
        nextEngines[0] = {
          ...nextEngines[0],
          path,
          backend: useBackend,
          cudaVersion: installedCuda,
          version: installedVer,
        };
      }
      await onPersist(
        {
          ...config,
          serverPath: path,
          llamaBackend: useBackend,
          llamaCudaVersion: cudaVersion,
          llamaReleaseChannel: releaseChannel,
          engines: nextEngines,
        },
        "",
      );
      onLog(t("llama.updated", { path }), "system");
      await refreshEngine();
      setRemote((prev) => (prev ? { ...prev, upToDate: true } : prev));
    } catch (error) {
      const raw = error instanceof Error ? error.message : String(error);
      cancelled = raw.includes("取消");
      setEngineError(cancelled ? t("llama.cancelled") : raw);
      onLog(cancelled ? t("llama.cancelled") : t("llama.failed", { error: raw }), cancelled ? "system" : "stderr");
    } finally {
      setUpdating(false);
      window.setTimeout(() => setProgress(null), cancelled ? 400 : 1200);
    }
  };

  const runOfficialUpdate = async (engineType: OfficialManagedEngineType) => {
    if (updating) return;
    setUpdating(true);
    setEngineError(null);
    setProgress({ phase: "download", percent: 0, downloaded: 0, total: 0, speedBps: 0, message: "" });
    let cancelled = false;
    try {
      const result = await installOrUpdateOfficialEngine({
        engineType,
        existingExePath: activeEngine?.path || config.serverPath || undefined,
        backend: engineType === "polystrata" ? polyBackend : "cuda",
        hipFamily: engineType === "polystrata" && polyBackend === "hip" ? polyHipFamily : undefined,
      });

      const nextEngines = config.engines && config.engines.length > 0 ? [...config.engines] : [];
      const targetIdx = config.activeEngineId
        ? nextEngines.findIndex((e) => e.id === config.activeEngineId)
        : nextEngines.findIndex((e) => e.path.toLowerCase() === (config.serverPath || "").toLowerCase());
      if (targetIdx >= 0) {
        nextEngines[targetIdx] = {
          ...nextEngines[targetIdx],
          path: result.exePath,
          backend: result.backend,
          cudaVersion: result.cudaVersion || undefined,
          version: result.version,
          engineType,
        };
      }
      await onPersist(
        {
          ...config,
          serverPath: result.exePath,
          engines: nextEngines,
        },
        "",
      );
      onLog(t("llama.updated", { path: result.exePath }), "system");
      await refreshEngine(result.exePath);
      setEnvStatus(result.envStatus);
      setOfficialRemote((prev) =>
        prev
          ? {
              ...prev,
              localVersion: result.version,
              localReleaseTag: result.tag,
              upToDate: true,
            }
          : prev,
      );
      if (result.needsEnvInit) {
        setEnvInitReason(result.envReason || "missing_venv");
        window.setTimeout(() => setEnvInitOpen(true), 600);
      }
    } catch (error) {
      const raw = error instanceof Error ? error.message : String(error);
      cancelled = raw.includes("取消");
      setEngineError(cancelled ? t("llama.cancelled") : raw);
      onLog(cancelled ? t("llama.cancelled") : t("llama.failed", { error: raw }), cancelled ? "system" : "stderr");
    } finally {
      setUpdating(false);
      window.setTimeout(() => setProgress(null), cancelled ? 400 : 1200);
    }
  };

  // 强制重装：忽略版本比较，直接重新下载安装（用于修复损坏文件）
  const forceReinstall = async () => {
    if (updating) return;
    if (isLlamaCppEngine) {
      if (!remote && !(await ensureRemote())) return;
      await runLlamaUpdate(backend);
    } else if (officialEngineKey) {
      await runOfficialUpdate(officialEngineKey);
    }
  };

  // 一键更新：未检查过则先检查；已是最新则直接返回；否则直接开始下载
  const startUpdate = async () => {
    if (updating) return;
    if (isLlamaCppEngine) {
      if (!remote) {
        const next = await ensureRemote();
        if (!next || next.upToDate) return;
      } else if (remote.upToDate) return;
      await runLlamaUpdate(backend);
    } else if (officialEngineKey) {
      if (!officialRemote) {
        const next = await ensureOfficialRemote(
          officialEngineKey,
          officialEngineKey === "polystrata" ? polyBackend : undefined,
          officialEngineKey === "polystrata" && polyBackend === "hip" ? polyHipFamily : undefined,
        );
        if (!next || next.upToDate) return;
      } else if (officialRemote.upToDate) return;
      await runOfficialUpdate(officialEngineKey);
    }
  };

  // 订阅下载进度事件（仅当本卡片主动触发更新时消费，避免与全局首次官方安装弹窗冲突）
  useEffect(() => {
    let disposed = false;
    let unlisten: (() => void) | undefined;
    void onDownloadProgress((payload) => {
      if (disposed || !updatingRef.current) return;
      setProgress(payload);
      if (payload.phase === "done") {
        onLog(t("llama.progress.done"), "system");
      }
    }).then((fn) => {
      if (disposed) {
        fn?.();
      } else {
        unlisten = fn;
      }
    }).catch(() => undefined);
    return () => {
      disposed = true;
      unlisten?.();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const isUpToDate = isLlamaCppEngine
    ? remote !== null && remote.upToDate === true
    : officialEngineKey !== null && officialRemote !== null && officialRemote.upToDate === true;

  const activeRemoteTag = isLlamaCppEngine ? remote?.tag : officialRemote?.tag;
  const activeRemoteDisplayTag = isLlamaCppEngine
    ? (remote ? formatLlamaReleaseTag(remote.tag, remote.buildTag) : undefined)
    : officialRemote?.tag;
  const activeRemoteSize = isLlamaCppEngine
    ? remote?.matchAsset?.size
    : officialRemote?.matchAsset?.size;
  const displayLocalVersion =
    (officialEngineKey ? officialRemote?.localVersion : undefined) ||
    engineStatus?.localVersion ||
    activeEngine?.version;
  const displayBackend =
    activeEngineType.key === "basalt"
      ? "cuda"
      : engineStatus?.localBackend || activeEngine?.backend;
  const displayCuda =
    (activeEngine?.id === config.activeEngineId || !config.activeEngineId ? engineStatus?.cudaVersion : undefined) ||
    activeEngine?.cudaVersion ||
    (activeEngineType.key === "basalt" ? "13" : undefined);
  const isIndeterminate = Boolean(progress && progress.phase === "download" && progress.total === 0);
  const activeModalTitle = isLlamaCppEngine
    ? t("llama.updateModalTitle")
    : t("llama.officialUpdateModalTitle", { engine: officialEngineKey === "basalt" ? "Basalt" : "PolyStrata" });

  const activeModalTagLabel = isLlamaCppEngine
    ? `${releaseChannel === "stable" ? t("llama.channelStable") : t("llama.channelNightly")} · ${backend.toUpperCase()}${backend === "cuda" && cudaVersion && cudaVersion !== "auto" ? ` · CUDA ${cudaVersion}` : ""}`
    : officialEngineKey === "polystrata"
      ? polyBackend === "hip"
        ? `HIP · ${polyHipFamily.toUpperCase()}`
        : "CUDA 13"
      : "CUDA 13";

  const speedText = progress && progress.speedBps > 0
    ? `${formatBytes(progress.speedBps)}/s`
    : "";

  const sizeText = progress && (progress.downloaded > 0 || progress.total > 0)
    ? progress.total > 0
      ? `${formatMB(progress.downloaded)} / ${formatMB(progress.total)}`
      : formatMB(progress.downloaded)
    : "";

  const exactProgressPercent = !progress
    ? 0
    : progress.phase === "done"
      ? 100
      : progress.total > 0
        ? Math.min(100, Math.max(0, (progress.downloaded / progress.total) * 100))
        : Math.min(100, Math.max(0, progress.percent));
  const progressPercent = Math.min(100, Math.floor(exactProgressPercent));

  return (
    <>
      <div className="settings-card engine-management-card">
        <div className="settings-card-header">
          <div className="settings-card-icon"><Settings size={16} /></div>
          <h3>{t("llama.title")}</h3>
          <div className="settings-card-header-actions">
            <button
              type="button"
              className="secondary-button compact engine-header-hub-btn settings-action-btn"
              onClick={() => onOpenEngineHub?.()}
              title={t("llama.manageInstallHubBtn")}
            >
              <Wrench size={13} />
              <span>{t("llama.manageInstallHubBtn")}</span>
            </button>
          </div>
        </div>
        <div className="settings-card-body">
          {/* 行 1：当前默认引擎（支持下拉 1 秒快切） */}
          <div className="engine-card-row">
            <span className="engine-row-label">{t("llama.currentBranchTitle")}</span>
            <div className="engine-row-main">
              {availableEngines.length > 1 && onSelectActiveEngine ? (
                <select
                  className="engine-quick-select"
                  value={activeEngine?.id || ""}
                  disabled={updating}
                  aria-label={t("llama.currentBranchTitle")}
                  onChange={(e) => {
                    const picked = availableEngines.find((item) => item.id === e.target.value);
                    if (picked && picked.id !== activeEngine?.id) {
                      onSelectActiveEngine(picked);
                    }
                  }}
                >
                  {availableEngines.map((item) => (
                    <option key={item.id} value={item.id}>
                      {item.name}
                    </option>
                  ))}
                </select>
              ) : (
                <span className="engine-name-text">{activeEngine?.name || "llama.cpp"}</span>
              )}
              <span className="engine-pill-tag backend">
                {formatEngineBackend(displayBackend, displayCuda)}
              </span>
              {displayLocalVersion && (
                <span className="engine-pill-tag version">
                  {displayLocalVersion}
                </span>
              )}
              {officialEngineKey && envStatus && !envStatus.venvReady && (
                <button
                  type="button"
                  className="engine-env-warn-pill"
                  onClick={() => {
                    setEnvInitReason("missing_venv");
                    setEnvInitOpen(true);
                  }}
                  title={t("llama.envInit.missingVenvTitle")}
                >
                  <AlertTriangle size={11} />
                  <span>{t("llama.envInit.needInitBadge")}</span>
                </button>
              )}
            </div>
            <div className="engine-row-right">
              {isLlamaCppEngine ? (
                <div className="mini-seg engine-backend-seg" ref={cudaMenuRef}>
                  {/* CUDA 复合胶囊按钮 */}
                  <div className={cn("mini-seg-item cuda-compound-pill", backend === "cuda" && "active")}>
                    <button
                      type="button"
                      className="cuda-text-btn"
                      onClick={() => {
                        setBackend("cuda");
                        void onPersist({ ...config, llamaBackend: "cuda", llamaCudaVersion: cudaVersion }, "");
                        if (backend === "cuda") {
                          setCudaMenuOpen((prev) => !prev);
                        } else {
                          setCudaMenuOpen(false);
                          if (remote) void ensureRemote("cuda", cudaVersion);
                        }
                      }}
                    >
                      CUDA
                    </button>

                    <button
                      type="button"
                      className={cn("cuda-dropdown-trigger", cudaMenuOpen && "open")}
                      onClick={(e) => {
                        e.stopPropagation();
                        if (backend !== "cuda") {
                          setBackend("cuda");
                          void onPersist({ ...config, llamaBackend: "cuda", llamaCudaVersion: cudaVersion }, "");
                          if (remote) void ensureRemote("cuda", cudaVersion);
                        }
                        setCudaMenuOpen((prev) => !prev);
                      }}
                      title={t("llama.cudaVersionLabel")}
                    >
                      <span className="cuda-version-badge">({getCudaDisplayShort()})</span>
                      <ChevronDown size={11} className={cn("cuda-chevron", cudaMenuOpen && "open")} />
                    </button>

                    {/* 浮动下拉菜单 */}
                    {cudaMenuOpen && (
                      <div className="cuda-version-dropdown-menu" onClick={(e) => e.stopPropagation()}>
                        <div className="cuda-dropdown-list">
                          {cudaSelectOptions.map((opt) => {
                            const isSelected = cudaVersion === opt.value || (cudaVersion === "auto" && opt.value === "12");
                            return (
                              <button
                                key={opt.value}
                                type="button"
                                className={cn("cuda-dropdown-item", isSelected && "selected")}
                                onClick={() => {
                                  setCudaVersion(opt.value);
                                  void onPersist({ ...config, llamaCudaVersion: opt.value, llamaBackend: "cuda" }, "");
                                  if (remote) void ensureRemote("cuda", opt.value);
                                  setCudaMenuOpen(false);
                                }}
                              >
                                <span className="opt-label">{opt.label}</span>
                                {isSelected && <Check size={13} className="opt-check" />}
                              </button>
                            );
                          })}
                        </div>
                      </div>
                    )}
                  </div>

                  <span className="mini-seg-divider" />

                  {/* Vulkan */}
                  <button
                    type="button"
                    className={cn("mini-seg-btn", backend === "vulkan" && "active")}
                    onClick={() => {
                      setCudaMenuOpen(false);
                      setBackend("vulkan");
                      void onPersist({ ...config, llamaBackend: "vulkan" }, "");
                      if (remote) void ensureRemote("vulkan", cudaVersion);
                    }}
                  >
                    Vulkan
                  </button>

                  <span className="mini-seg-divider" />

                  {/* CPU */}
                  <button
                    type="button"
                    className={cn("mini-seg-btn", backend === "cpu" && "active")}
                    onClick={() => {
                      setCudaMenuOpen(false);
                      setBackend("cpu");
                      void onPersist({ ...config, llamaBackend: "cpu" }, "");
                      if (remote) void ensureRemote("cpu", cudaVersion);
                    }}
                  >
                    CPU
                  </button>
                </div>
              ) : officialEngineKey === "polystrata" ? (
                <div className="mini-seg engine-backend-seg" ref={hipMenuRef}>
                  <button
                    type="button"
                    className={cn("mini-seg-btn", polyBackend === "cuda" && "active")}
                    onClick={() => {
                      setHipMenuOpen(false);
                      setPolyBackend("cuda");
                      void ensureOfficialRemote("polystrata", "cuda", undefined);
                    }}
                  >
                    CUDA
                  </button>
                  <span className="mini-seg-divider" />
                  <div className={cn("mini-seg-item cuda-compound-pill", polyBackend === "hip" && "active")}>
                    <button
                      type="button"
                      className="cuda-text-btn"
                      onClick={() => {
                        if (polyBackend === "hip") {
                          setHipMenuOpen((prev) => !prev);
                        } else {
                          setPolyBackend("hip");
                          setHipMenuOpen(false);
                          void ensureOfficialRemote("polystrata", "hip", polyHipFamily);
                        }
                      }}
                    >
                      AMD HIP
                    </button>
                    <button
                      type="button"
                      className={cn("cuda-dropdown-trigger", hipMenuOpen && "open")}
                      onClick={(e) => {
                        e.stopPropagation();
                        if (polyBackend !== "hip") {
                          setPolyBackend("hip");
                          void ensureOfficialRemote("polystrata", "hip", polyHipFamily);
                        }
                        setHipMenuOpen((prev) => !prev);
                      }}
                      title={t("llama.polyHipFamilyLabel")}
                    >
                      <span className="cuda-version-badge">({polyHipFamily.toUpperCase()})</span>
                      <ChevronDown size={11} className={cn("cuda-chevron", hipMenuOpen && "open")} />
                    </button>
                    {hipMenuOpen && (
                      <div className="cuda-version-dropdown-menu" onClick={(e) => e.stopPropagation()}>
                        <div className="cuda-dropdown-list">
                          {hipFamilyOptions.map((opt) => {
                            const isSelected = polyHipFamily === opt.value;
                            return (
                              <button
                                key={opt.value}
                                type="button"
                                className={cn("cuda-dropdown-item", isSelected && "selected")}
                                onClick={() => {
                                  setPolyHipFamily(opt.value);
                                  setPolyBackend("hip");
                                  void ensureOfficialRemote("polystrata", "hip", opt.value);
                                  setHipMenuOpen(false);
                                }}
                              >
                                <span className="opt-label">{opt.label}</span>
                                {isSelected && <Check size={13} className="opt-check" />}
                              </button>
                            );
                          })}
                        </div>
                      </div>
                    )}
                  </div>
                </div>
              ) : null}
            </div>
          </div>

          {/* 行 2：版本状态（llama.cpp 在左侧内联紧凑通道下拉，严格保持两行） */}
          <div className="engine-card-row">
            <span className="engine-row-label">{t("llama.versionStatusTitle")}</span>
            <div className="engine-row-main">
              {isLlamaCppEngine && (
                <div className="engine-channel-dropdown-wrap" ref={channelMenuRef}>
                  <button
                    type="button"
                    className={cn("engine-channel-trigger", channelMenuOpen && "open")}
                    disabled={updating}
                    aria-haspopup="listbox"
                    aria-expanded={channelMenuOpen}
                    title={t("llama.channelSwitchTitle")}
                    onClick={() => setChannelMenuOpen((prev) => !prev)}
                  >
                    <span>
                      {releaseChannel === "stable"
                        ? t("llama.channelStable")
                        : t("llama.channelNightly")}
                    </span>
                    <ChevronDown size={11} className={cn("cuda-chevron", channelMenuOpen && "open")} />
                  </button>

                  {channelMenuOpen && (
                    <div
                      className="cuda-version-dropdown-menu engine-channel-menu"
                      role="listbox"
                      aria-label={t("llama.releaseChannelTitle")}
                      onClick={(e) => e.stopPropagation()}
                    >
                      <div className="cuda-dropdown-list">
                        {(["stable", "nightly"] as const).map((opt) => {
                          const isSelected = releaseChannel === opt;
                          return (
                            <button
                              key={opt}
                              type="button"
                              role="option"
                              aria-selected={isSelected}
                              className={cn("cuda-dropdown-item engine-channel-option", isSelected && "selected")}
                              onClick={() => {
                                setChannelMenuOpen(false);
                                if (releaseChannel === opt) return;
                                setReleaseChannel(opt);
                                setRemote(null);
                                void onPersist({ ...config, llamaReleaseChannel: opt }, "");
                                void ensureRemote(backend, cudaVersion, false, opt);
                              }}
                            >
                              <span className="engine-channel-option-copy">
                                <span className="opt-label">
                                  {opt === "stable" ? t("llama.channelStable") : t("llama.channelNightly")}
                                </span>
                                <span className="engine-channel-option-desc">
                                  {opt === "stable" ? t("llama.channelStableHint") : t("llama.channelNightlyHint")}
                                </span>
                              </span>
                              {isSelected && <Check size={13} className="opt-check" />}
                            </button>
                          );
                        })}
                      </div>
                    </div>
                  )}
                </div>
              )}
              {isLlamaCppEngine || officialEngineKey ? (
                <div
                  className="engine-status-text engine-status-single-line"
                  title={
                    activeRemoteTag
                      ? `${t("llama.localVersionLabel")} ${displayLocalVersion || t("llama.localVersionNone")} → ${t("llama.remoteVersionLabel")} ${activeRemoteDisplayTag || activeRemoteTag}${activeRemoteSize && activeRemoteSize > 0 ? ` (${formatMB(activeRemoteSize)})` : ""}`
                      : undefined
                  }
                >
                  {isUpToDate && activeRemoteTag ? (
                    <>
                      <span className="engine-ver-summary">
                        <span className="engine-ver-target">{displayLocalVersion || activeRemoteDisplayTag || activeRemoteTag}</span>
                        {activeRemoteSize && activeRemoteSize > 0 && (
                          <span className="engine-ver-size"> · {formatMB(activeRemoteSize)}</span>
                        )}
                      </span>
                      <span className="engine-ver-status-pill latest inline">
                        <Check size={10} />
                        <span>{t("llama.upToDateBadge")}</span>
                      </span>
                    </>
                  ) : activeRemoteTag ? (
                    <>
                      <span className="engine-ver-summary">
                        <span className="engine-ver-local">{displayLocalVersion || t("llama.localVersionNone")}</span>
                        <span className="engine-ver-arrow">→</span>
                        <span className="engine-ver-target">{activeRemoteDisplayTag || activeRemoteTag}</span>
                        {activeRemoteSize && activeRemoteSize > 0 && (
                          <span className="engine-ver-size"> · {formatMB(activeRemoteSize)}</span>
                        )}
                      </span>
                      <span className="engine-ver-status-pill updatable inline">
                        <span>{t("llama.updateAvailableBadge")}</span>
                      </span>
                    </>
                  ) : (
                    <span className="engine-ver-summary">
                      <span className="engine-ver-local">{displayLocalVersion || t("llama.localVersionNone")}</span>
                      <span className="engine-ver-size"> · {checking ? t("llama.checking") : "--"}</span>
                    </span>
                  )}
                </div>
              ) : (
                <span className="engine-status-text">
                  {t("llama.localVersionLabel")} {displayLocalVersion || t("llama.localVersionNone")}
                  {"  ·  "}
                  <span className="engine-nonllama-hint-inline">
                    <Info size={13} className="engine-nonllama-inline-icon" />
                    {t("llama.nonLlamaUpdateHint", { engine: activeEngineType.label })}
                  </span>
                </span>
              )}
            </div>
            <div className="engine-row-right">
              {(isLlamaCppEngine || officialEngineKey) && (
                <div className="engine-row-actions">
                  <button
                    type="button"
                    className="secondary-button compact settings-action-btn"
                    disabled={checking || updating}
                    onClick={() => void runCheck()}
                  >
                    <RefreshCw size={13} className={checking ? "spin" : ""} />
                    <span>{t("llama.checkUpdateBtn")}</span>
                  </button>

                  {isUpToDate ? (
                    <button
                      type="button"
                      className="secondary-button compact settings-action-btn"
                      disabled={updating || checking}
                      onClick={() => void forceReinstall()}
                    >
                      <RotateCw size={13} className={updating ? "spin" : ""} />
                      <span>{t("llama.forceReinstall")}</span>
                    </button>
                  ) : (
                    <button
                      type="button"
                      className="engine-primary-btn compact settings-action-btn"
                      disabled={updating || checking}
                      onClick={() => void startUpdate()}
                    >
                      {updating ? <Loader2 size={13} className="spin" /> : <Download size={13} />}
                      <span>{activeRemoteTag ? t("llama.updateBtnTag", { tag: activeRemoteTag }) : t("llama.checkAndUpdate")}</span>
                    </button>
                  )}
                </div>
              )}
            </div>
          </div>

          {engineError && <p className="import-error">{engineError}</p>}
        </div>
      </div>

      {/* 下载进度弹窗（极简设计） */}
      {progress && (
        <div className="modal-backdrop">
          <div className="import-modal download-modal" role="dialog" aria-modal="true">
            <header className="update-modal-header">
              <div className="update-modal-title">
                <Cpu size={17} className="update-modal-icon" />
                <h2>{activeModalTitle}</h2>
                {activeRemoteTag && <span className="update-modal-tag">{activeRemoteDisplayTag || activeRemoteTag}</span>}
              </div>
              {updating && progress.phase !== "done" && (
                <button className="ghost-icon" onClick={() => void cancelUpdate()} title={t("llama.cancelUpdate")}>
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
                    <h3>{t("llama.updateDoneTitle", { engine: isLlamaCppEngine ? "llama.cpp" : officialEngineKey === "basalt" ? "Basalt" : "PolyStrata" })}</h3>
                    <p>{activeRemoteDisplayTag ? `${activeRemoteDisplayTag} · ` : ""}{t("llama.updateDoneDesc")}</p>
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
                      className={cn("download-bar-inner", isIndeterminate && "indeterminate")}
                      style={isIndeterminate ? undefined : { width: `${exactProgressPercent.toFixed(2)}%` }}
                    />
                  </div>

                  <div className="download-minimal-sub">
                    <span className="download-minimal-hint">
                      {progress.message || (
                        progress.phase === "extract"
                          ? t("llama.phaseExtractHint")
                          : progress.phase === "install"
                            ? t("llama.phaseInstallHint")
                            : t("llama.phaseDownloadHint")
                      )}
                    </span>
                    <span className="download-minimal-tag">{activeModalTagLabel}</span>
                  </div>
                </div>
              )}
            </div>

            <footer>
              {progress.phase === "done" ? (
                <button className="primary-button" onClick={() => setProgress(null)}>
                  <Check size={14} />{t("done")}
                </button>
              ) : updating ? (
                <button className="secondary-button" onClick={() => void cancelUpdate()}>
                  <X size={14} />{t("llama.cancelUpdate")}
                </button>
              ) : (
                <button className="secondary-button" onClick={() => setProgress(null)}>
                  <X size={14} />{t("close")}
                </button>
              )}
            </footer>
          </div>
        </div>
      )}

      {officialEngineKey && (
        <EngineEnvInitModal
          open={envInitOpen}
          engineType={officialEngineKey}
          initialStatus={envStatus}
          probePath={activeEngine?.path || config.serverPath}
          reason={envInitReason}
          onClose={() => setEnvInitOpen(false)}
          onEnvUpdated={(next) => setEnvStatus(next)}
        />
      )}
    </>
  );
}
