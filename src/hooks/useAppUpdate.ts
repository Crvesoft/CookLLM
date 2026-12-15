import { useCallback, useEffect, useRef, useState } from "react";
import { APP_VERSION } from "../data";
import {
  cancelAppUpdate,
  cancelScheduledAppUpdate,
  checkForUpdate,
  downloadAppUpdate,
  installAppUpdate,
  onAppUpdateProgress,
  scheduleAppUpdateOnExit,
  type DownloadProgress,
  type UpdateCheckResult,
} from "../tauri";
import type { AppConfig, AppUpdatePhase } from "../types";

/** 自动检测更新间隔：30 分钟，兼顾及时性与 GitHub 匿名 API 频率限制 */
const AUTO_UPDATE_INTERVAL_MINUTES = 30;
const AUTO_UPDATE_INTERVAL_MS = AUTO_UPDATE_INTERVAL_MINUTES * 60 * 1000;

/** 应用热更新状态机：自动检测新版本、用户手动确认下载、静默覆盖重启与「退出时自动更新」预约 */
export function useAppUpdate(config: AppConfig, configReady: boolean) {
  const [appUpdate, setAppUpdate] = useState<UpdateCheckResult | null>(null);
  const [updatePhase, setUpdatePhase] = useState<AppUpdatePhase>("idle");
  const [updateProgress, setUpdateProgress] = useState<DownloadProgress | null>(null);
  const [installerPath, setInstallerPath] = useState("");
  const [updateError, setUpdateError] = useState("");
  const [scheduledOnExit, setScheduledOnExit] = useState(false);
  const [appUpdateDialogOpen, setAppUpdateDialogOpen] = useState(false);
  const [appUpdateChecking, setAppUpdateChecking] = useState(false);

  const activeTagRef = useRef<string | null>(null);
  const downloadingRef = useRef(false);
  const cancelledByUserRef = useRef(false);
  const unmountedRef = useRef(false);
  const appUpdateRef = useRef<UpdateCheckResult | null>(null);
  const installerPathRef = useRef("");
  const phaseRef = useRef<AppUpdatePhase>("idle");

  appUpdateRef.current = appUpdate;
  installerPathRef.current = installerPath;
  phaseRef.current = updatePhase;

  useEffect(() => {
    unmountedRef.current = false;
    return () => {
      unmountedRef.current = true;
    };
  }, []);

  /** 仅在下载阶段挂载独立进度监听，与引擎下载进度彻底隔离 */
  useEffect(() => {
    if (updatePhase !== "downloading") return;
    let active = true;
    const unlistenPromise = onAppUpdateProgress((payload) => {
      if (active) setUpdateProgress(payload);
    });
    return () => {
      active = false;
      void unlistenPromise.then((fn) => fn?.());
    };
  }, [updatePhase]);

  const startDownloadUpdate = useCallback(async (target?: UpdateCheckResult | null): Promise<string | null> => {
    const info = target ?? appUpdateRef.current;
    if (!info || info.status !== "available") return null;
    if (!info.assetUrl || !info.assetName) {
      setUpdateError("未找到可用的 Windows 更新包");
      setUpdatePhase("error");
      return null;
    }
    if (
      installerPathRef.current &&
      activeTagRef.current === info.latestTag &&
      phaseRef.current === "ready"
    ) {
      return installerPathRef.current;
    }
    if (downloadingRef.current && activeTagRef.current === info.latestTag) {
      return null;
    }

    downloadingRef.current = true;
    cancelledByUserRef.current = false;
    activeTagRef.current = info.latestTag;
    setUpdatePhase("downloading");
    setUpdateProgress(null);
    setUpdateError("");

    try {
      const path = await downloadAppUpdate(info);
      if (unmountedRef.current) return null;
      downloadingRef.current = false;
      setInstallerPath(path);
      setUpdatePhase("ready");
      setUpdateProgress(null);
      return path;
    } catch (caught) {
      if (unmountedRef.current) return null;
      downloadingRef.current = false;
      setUpdateProgress(null);
      if (cancelledByUserRef.current) {
        setUpdatePhase("available");
        setUpdateError("");
        return null;
      }
      setUpdateError(caught instanceof Error ? caught.message : String(caught));
      setUpdatePhase("error");
      return null;
    }
  }, []);

  const cancelDownloadUpdate = useCallback(async () => {
    cancelledByUserRef.current = true;
    await cancelAppUpdate();
    downloadingRef.current = false;
    setUpdatePhase("available");
    setUpdateProgress(null);
    setUpdateError("");
  }, []);

  const restartToUpdate = useCallback(async () => {
    const path = installerPathRef.current;
    if (!path) return;
    setUpdatePhase("launching");
    setUpdateError("");
    try {
      await installAppUpdate(path);
    } catch (caught) {
      if (unmountedRef.current) return;
      setUpdateError(caught instanceof Error ? caught.message : String(caught));
      setUpdatePhase("error");
    }
  }, []);

  const toggleScheduleOnExit = useCallback(async (): Promise<boolean> => {
    if (scheduledOnExit) {
      await cancelScheduledAppUpdate();
      setScheduledOnExit(false);
      return false;
    }
    const path = installerPathRef.current;
    if (!path) return false;
    await scheduleAppUpdateOnExit(path);
    setScheduledOnExit(true);
    return true;
  }, [scheduledOnExit]);

  const runCheck = useCallback(
    async (openWhenAvailable: boolean, showChecking: boolean) => {
      if (showChecking) setAppUpdateChecking(true);
      try {
        const result = await checkForUpdate(APP_VERSION);
        if (unmountedRef.current) return result;
        setAppUpdate(result);

        if (result.status !== "available") {
          if (!downloadingRef.current) {
            setUpdatePhase("idle");
            setInstallerPath("");
            setScheduledOnExit(false);
            setUpdateError("");
            activeTagRef.current = null;
          }
          return result;
        }

        // 若线上又发布了更新的 tag，清空旧缓存态与退出预约
        if (activeTagRef.current && activeTagRef.current !== result.latestTag) {
          setInstallerPath("");
          setScheduledOnExit(false);
          void cancelScheduledAppUpdate().catch(() => undefined);
        }

        if (result.cachedInstallerPath) {
          // 之前手动下载并校验完成的更新包仍有效，直接进入可重启更新态
          activeTagRef.current = result.latestTag;
          setInstallerPath(result.cachedInstallerPath);
          setUpdatePhase("ready");
          setUpdateError("");
        } else if (downloadingRef.current && activeTagRef.current === result.latestTag) {
          // 用户已手动发起的下载仍在进行中，保持下载态
        } else {
          // 仅标记发现新版本，不自动下载，等待用户手动确认
          setUpdatePhase("available");
        }

        if (openWhenAvailable) {
          setAppUpdateDialogOpen(true);
        }
        return result;
      } finally {
        if (showChecking && !unmountedRef.current) setAppUpdateChecking(false);
      }
    },
    [],
  );

  /** 手动检查：按钮展示检测中状态，发现新版本时打开更新面板由用户确认下载 */
  const checkAppUpdate = useCallback(
    (openWhenAvailable = true) => runCheck(openWhenAvailable, true),
    [runCheck],
  );

  useEffect(() => {
    if (!configReady || config.autoUpdateEnabled === false) return;
    let interval: number | undefined;
    // 后台自动检测完全不打扰：不自动弹窗、不自动下载，只在左下角版本号处安静亮 NEW
    const run = () => {
      void runCheck(false, false).catch(() => undefined);
    };
    const startupTimer = window.setTimeout(() => {
      run();
      interval = window.setInterval(run, AUTO_UPDATE_INTERVAL_MS);
    }, 1200);
    return () => {
      window.clearTimeout(startupTimer);
      if (interval !== undefined) window.clearInterval(interval);
    };
  }, [configReady, config.autoUpdateEnabled, runCheck]);

  return {
    appUpdate,
    updatePhase,
    updateProgress,
    installerPath,
    updateError,
    scheduledOnExit,
    appUpdateDialogOpen,
    setAppUpdateDialogOpen,
    appUpdateChecking,
    checkAppUpdate,
    startDownloadUpdate,
    cancelDownloadUpdate,
    restartToUpdate,
    toggleScheduleOnExit,
  };
}
