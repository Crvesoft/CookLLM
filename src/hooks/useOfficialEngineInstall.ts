import { useCallback, useEffect, useRef, useState } from "react";
import { uid } from "../data";
import {
  cancelLlamaCppUpdate,
  cancelOfficialEngineUpdate,
  detectHardware,
  downloadLlamaCpp,
  getLlamaCppStatus,
  inspectEngineEnv,
  installOrUpdateOfficialEngine,
  onDownloadProgress,
  pickOfficialEngineInstallDir,
  type DownloadProgress,
} from "../tauri";
import type {
  AppConfig,
  EngineEnvStatus,
  LlamaEngine,
  LlamaLogPayload,
  OfficialManagedEngineType,
} from "../types";
import { getEngineTypeDisplay } from "../utils";
import type { PersistConfig, Translate } from "./types";

interface UseOfficialEngineInstallOptions {
  getLatestConfig: () => AppConfig;
  persist: PersistConfig;
  setToast: (message: string) => void;
  appendLog: (line: string, stream?: LlamaLogPayload["stream"]) => void;
  t: Translate;
}

export type InstallableEngineType = OfficialManagedEngineType | "llamacpp";

export interface EnvInitModalState {
  open: boolean;
  engineType: OfficialManagedEngineType;
  status: EngineEnvStatus | null;
  probePath: string;
  reason?: string | null;
}

/** 首次官方下载安装 llama.cpp / Basalt / PolyStrata 与导入后环境初始化引导流程 */
export function useOfficialEngineInstall({
  getLatestConfig,
  persist,
  setToast,
  appendLog,
  t,
}: UseOfficialEngineInstallOptions) {
  const [installingEngine, setInstallingEngine] = useState<InstallableEngineType | null>(null);
  const [installProgress, setInstallProgress] = useState<DownloadProgress | null>(null);
  const installingRef = useRef(false);
  const installingEngineRef = useRef<InstallableEngineType | null>(null);
  const [envInitModal, setEnvInitModal] = useState<EnvInitModalState | null>(null);

  useEffect(() => {
    installingRef.current = installingEngine !== null;
    installingEngineRef.current = installingEngine;
  }, [installingEngine]);

  useEffect(() => {
    let disposed = false;
    let unlisten: (() => void) | undefined;
    void onDownloadProgress((payload) => {
      if (disposed || !installingRef.current) return;
      setInstallProgress(payload);
    })
      .then((fn) => {
        if (disposed) {
          fn?.();
        } else {
          unlisten = fn;
        }
      })
      .catch(() => undefined);
    return () => {
      disposed = true;
      unlisten?.();
    };
  }, []);

  const startOfficialInstall = useCallback(
    async (engineType: InstallableEngineType) => {
      if (installingRef.current) return;
      const engineLabel =
        engineType === "llamacpp"
          ? "llama.cpp"
          : engineType === "basalt"
            ? "Basalt"
            : "PolyStrata";

      let pickedDir = "";
      try {
        pickedDir = await pickOfficialEngineInstallDir(engineType);
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        setToast(msg);
        appendLog(msg, "stderr");
        return;
      }
      if (!pickedDir.trim()) return;

      installingRef.current = true;
      installingEngineRef.current = engineType;
      setInstallingEngine(engineType);
      setInstallProgress({
        phase: "download",
        percent: 0,
        downloaded: 0,
        total: 0,
        speedBps: 0,
        message: "",
      });

      let cancelled = false;
      try {
        if (engineType === "llamacpp") {
          const latestBefore = getLatestConfig();
          const hw = await detectHardware().catch(() => null);
          const useBackend = latestBefore.llamaBackend || hw?.recommendedBackend || "cuda";
          const useCuda = latestBefore.llamaCudaVersion || "12";
          const useChannel = latestBefore.llamaReleaseChannel || "nightly";
          const exePath = await downloadLlamaCpp({
            backend: useBackend,
            cudaVersion: useCuda,
            channel: useChannel,
            targetDir: pickedDir,
          });
          const status = await getLlamaCppStatus(exePath).catch(() => null);
          const latest = getLatestConfig();
          const nextEngines = latest.engines && latest.engines.length > 0 ? [...latest.engines] : [];
          const existingIdx = nextEngines.findIndex(
            (e) => e.path.toLowerCase() === exePath.toLowerCase(),
          );
          let registeredId: string;
          if (existingIdx >= 0) {
            registeredId = nextEngines[existingIdx].id;
            nextEngines[existingIdx] = {
              ...nextEngines[existingIdx],
              path: exePath,
              backend: status?.localBackend || useBackend,
              cudaVersion: status?.cudaVersion || undefined,
              version: status?.localVersion || undefined,
              engineType: "llamacpp",
            };
          } else {
            registeredId = uid("engine");
            nextEngines.push({
              id: registeredId,
              name: "llama.cpp",
              path: exePath,
              backend: status?.localBackend || useBackend,
              cudaVersion: status?.cudaVersion || undefined,
              version: status?.localVersion || undefined,
              createdAt: Date.now(),
              engineType: "llamacpp",
            });
          }
          const shouldActivate = !latest.activeEngineId && !latest.serverPath;
          await persist(
            {
              ...latest,
              engines: nextEngines,
              activeEngineId: shouldActivate ? registeredId : latest.activeEngineId,
              serverPath: shouldActivate ? exePath : latest.serverPath,
            },
            t("llama.officialInstallToast", { engine: engineLabel }),
          );
          appendLog(t("llama.updated", { path: exePath }), "system");
          return;
        }

        const res = await installOrUpdateOfficialEngine({
          engineType,
          targetDir: pickedDir,
        });

        const latest = getLatestConfig();
        const nextEngines = latest.engines && latest.engines.length > 0 ? [...latest.engines] : [];
        const existingIdx = nextEngines.findIndex(
          (e) => e.path.toLowerCase() === res.exePath.toLowerCase(),
        );
        let registeredId: string;
        if (existingIdx >= 0) {
          registeredId = nextEngines[existingIdx].id;
          nextEngines[existingIdx] = {
            ...nextEngines[existingIdx],
            path: res.exePath,
            backend: res.backend,
            cudaVersion: res.cudaVersion || undefined,
            version: res.version,
            engineType,
          };
        } else {
          registeredId = uid("engine");
          nextEngines.push({
            id: registeredId,
            name: engineLabel,
            path: res.exePath,
            backend: res.backend,
            cudaVersion: res.cudaVersion || undefined,
            version: res.version,
            createdAt: Date.now(),
            engineType,
          });
        }

        const shouldActivate = !latest.activeEngineId && !latest.serverPath;
        await persist(
          {
            ...latest,
            engines: nextEngines,
            activeEngineId: shouldActivate ? registeredId : latest.activeEngineId,
            serverPath: shouldActivate ? res.exePath : latest.serverPath,
          },
          t("llama.officialInstallToast", { engine: engineLabel }),
        );
        appendLog(t("llama.updated", { path: res.exePath }), "system");

        if (res.needsEnvInit) {
          window.setTimeout(() => {
            setEnvInitModal({
              open: true,
              engineType,
              status: res.envStatus,
              probePath: res.exePath,
              reason: res.envReason || "missing_venv",
            });
          }, 500);
        }
      } catch (err) {
        const raw = err instanceof Error ? err.message : String(err);
        cancelled = raw.includes("取消");
        const msg = cancelled ? t("llama.cancelled") : t("llama.failed", { error: raw });
        setToast(msg);
        appendLog(msg, cancelled ? "system" : "stderr");
      } finally {
        installingRef.current = false;
        installingEngineRef.current = null;
        window.setTimeout(() => {
          setInstallingEngine(null);
          setInstallProgress(null);
        }, cancelled ? 400 : 1000);
      }
    },
    [appendLog, getLatestConfig, persist, setToast, t],
  );

  const cancelOfficialInstall = useCallback(() => {
    if (installingEngineRef.current === "llamacpp") {
      void cancelLlamaCppUpdate().catch(() => undefined);
    } else {
      void cancelOfficialEngineUpdate().catch(() => undefined);
    }
  }, []);

  const closeInstallProgress = useCallback(() => {
    if (!installingRef.current) {
      setInstallingEngine(null);
      setInstallProgress(null);
    }
  }, []);

  /** 手动导入 Basalt / PolyStrata 分支后，如检测到缺少 .venv 自动弹窗提示执行官方初始化 */
  const promptEnvInitIfNeeded = useCallback(async (engine: LlamaEngine) => {
    const key = getEngineTypeDisplay(engine.engineType, engine.path).key;
    if (key !== "basalt" && key !== "polystrata") return;
    try {
      const env = await inspectEngineEnv(key, engine.path);
      if (!env.venvReady) {
        setEnvInitModal({
          open: true,
          engineType: key,
          status: env,
          probePath: engine.path,
          reason: "missing_venv",
        });
      }
    } catch {
      /* 静默跳过探测异常 */
    }
  }, []);

  const closeEnvInitModal = useCallback(() => {
    setEnvInitModal(null);
  }, []);

  return {
    installingEngine,
    installProgress,
    envInitModal,
    startOfficialInstall,
    cancelOfficialInstall,
    closeInstallProgress,
    promptEnvInitIfNeeded,
    closeEnvInitModal,
  };
}
