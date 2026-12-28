import { Suspense, lazy, useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { DEMO_CONFIG, DEFAULT_PROFILES, DEFAULT_NINFER_PROFILES, migrateConfig, resolvePerfConfig, resolveSidebarNav, uid } from "./data";
import { setLocale, useI18n } from "./i18n";
import { checkOrphanServer, exportConfigBackup, getServerStatus, isTauri, loadConfig, onConfigUpdated, onShortcutOpenEngineHub, onLlamaLog, onServerLifecycle, onTrayViewError, onWebUiState, openExternal, pathsExist, pickConfigBackup, pickDirectory, reportStartupTiming, retryWebUi as requestWebUiRetry, saveConfig, setWindowTheme, showMainWindow, type ConfigBackupEnvelope, type WebUiStatePayload } from "./tauri";
import { PAGE_LOG_MODE, type AppConfig, type EngineUpdateInfo, type LlamaEngine, type LlamaReleaseChannel, type Page, type ServerStatus, type Theme } from "./types";
import { EMPTY_STATUS, cn, modelTitle, parseTokPerSec, isKeyboardEventMatchingShortcut, DEFAULT_SHORTCUTS } from "./utils";
import LogDock from "./components/LogDock";
import { LogsPage, Sidebar, Toast, Topbar } from "./components/Layout";
import ModelsPage from "./components/ModelsPage";
import Playground from "./components/Playground";
import ConvertMinimizedBar from "./components/lab/ConvertMinimizedBar";
import { useAppUpdate } from "./hooks/useAppUpdate";
import { useDownloads } from "./hooks/useDownloads";
import { useEngines } from "./hooks/useEngines";
import { useOfficialEngineInstall } from "./hooks/useOfficialEngineInstall";
import { useLogs } from "./hooks/useLogs";
import { useModelLibrary } from "./hooks/useModelLibrary";
import { useNinferConvert } from "./hooks/useNinferConvert";
import { useServiceController } from "./hooks/useServiceController";
import { useToast } from "./hooks/useToast";

// 二级页面与低频弹窗按需拆分 chunk，缩减首屏 JS 解析与冷启动耗时
const ImportModelModal = lazy(() => import("./components/ImportModelModal"));
const ProfilesPage = lazy(() => import("./components/ProfilesPage"));
const SettingsPage = lazy(() => import("./components/SettingsPage"));
const ExplorePage = lazy(() => import("./components/ExplorePage"));
const LabPage = lazy(() => import("./components/LabPage"));
const ProfileEditor = lazy(() => import("./components/ProfileEditor"));
const AppUpdateDialog = lazy(() => import("./components/AppUpdateDialog"));
const OrphanServerModal = lazy(() => import("./components/OrphanServerModal"));
const EngineHubModal = lazy(() => import("./components/EngineHubModal"));
const EngineModal = lazy(() => import("./components/EngineModal"));
const EngineEnvInitModal = lazy(() => import("./components/EngineEnvInitModal"));
const OfficialInstallModal = lazy(() => import("./components/OfficialInstallModal"));
const BackupImportModal = lazy(() => import("./components/BackupImportModal"));
const ConvertNinferModal = lazy(() => import("./components/ConvertNinferModal"));

/**
 * 服务「真正就绪」日志特征：引擎加载完毕并开始监听。
 * llama.cpp 输出 "server is listening on ..."，Ninfer 输出 "listening on http://..."。
 * 这是最快的就绪信号；后端探针还会在 HTTP 接口真正可服务后广播 ready，
 * 兜底日志文案随引擎版本变化的场景（如 Ninfer 未输出可匹配的监听行）。
 */
const READY_LOG_RE = /is listening|listening on/i;
const LAB_BETA_NOTICE_KEY = "cookllm.lab.betaNoticeSeen";
const EMPTY_LOGS: import("./types").LlamaLogPayload[] = [];

/** 首帧主题：复用 index.html 启动脚本写入的本地缓存，避免深色配置异步读盘完成前先闪成浅色 */
function readCachedTheme(): Theme {
  try {
    const direct = localStorage.getItem("cookllm.theme");
    if (direct === "dark" || direct === "light") return direct;
    const raw = localStorage.getItem("cookllm-config");
    if (raw) {
      const cached = (JSON.parse(raw) as { theme?: string } | null)?.theme;
      if (cached === "dark" || cached === "light") return cached;
    }
  } catch {}
  return "light";
}

export default function App() {
  /** 界面语言：文案经 t() 查当前 locale；locale 由 AppConfig.language 驱动（adopt/persist 时同步） */
  const { t } = useI18n();
  const { toast, setToast } = useToast();
  const { logs, appendLog, queueLogs, clearLogs } = useLogs();
  const [config, setConfig] = useState<AppConfig>(DEMO_CONFIG);
  /** config 镜像：下载完成回调等长周期闭包读取最新配置，避免用过期快照覆盖用户中途的修改 */
  const configRef = useRef(config);
  configRef.current = config;
  const [page, setPage] = useState<Page>("models");
  /** 首次访问后再挂载并保活：消除冷启动时隐藏页面触发多轮探测/网络请求，切走后仍保留筛选与更新进度 */
  const [exploreMounted, setExploreMounted] = useState(false);
  const [settingsMounted, setSettingsMounted] = useState(false);
  useEffect(() => {
    if (page === "explore") setExploreMounted(true);
    else if (page === "settings") setSettingsMounted(true);
  }, [page]);
  const [labBetaNoticeVisible, setLabBetaNoticeVisible] = useState<boolean>(() => {
    try {
      return localStorage.getItem(LAB_BETA_NOTICE_KEY) !== "1";
    } catch {
      return true;
    }
  });
  const dismissLabBetaNotice = useCallback(() => {
    setLabBetaNoticeVisible(false);
    try {
      localStorage.setItem(LAB_BETA_NOTICE_KEY, "1");
    } catch {}
  }, []);
  /** page 镜像：生命周期事件等一次性注册的监听器读取实时页面，避免闭包过期 */
  const pageRef = useRef(page);
  pageRef.current = page;
  const [status, setStatus] = useState<ServerStatus>(EMPTY_STATUS);
  /** 会话页 WebUI 资源状态：失败时在会话页顶部常驻横幅，API 使用不受影响 */
  const [webUiState, setWebUiState] = useState<WebUiStatePayload | null>(null);
  /** 配置加载完成前不启用 GPU/状态轮询，避免「关闭监测」用户首次挂载闪现图表 */
  const [configReady, setConfigReady] = useState(false);

  /** 配置写盘唯一入口：先更新界面，再持久化；失败仅记日志，不打断当前交互 */
  const persist = useCallback(async (next: AppConfig, message?: string) => {
    configRef.current = next;
    setConfig(next);
    /** 语言随本次保存立即生效（值未变时为空操作） */
    setLocale(next.language ?? "zh");
    try { await saveConfig(next); if (message) setToast(message); }
    catch (error) { appendLog(t("log.saveConfigFailed", { error: String(error) }), "stderr"); }
  }, [appendLog, setToast, t]);

  const { appEngines, activeAppEngine, handleSelectActiveEngine, handleSaveEngine, handleDeleteEngine } = useEngines({ config, persist, setToast, t });
  const {
    installingEngine,
    installProgress,
    envInitModal,
    startOfficialInstall,
    cancelOfficialInstall,
    closeInstallProgress,
    promptEnvInitIfNeeded,
    closeEnvInitModal,
  } = useOfficialEngineInstall({
    getLatestConfig: () => configRef.current,
    persist,
    setToast,
    appendLog,
    t,
  });
  const {
    query, setQuery, menuModelId, setMenuModelId, selectedProfiles, setSelectedProfiles,
    profileEditing, setProfileEditing, importOpen, setImportOpen, openImport, handleImportModels,
    filteredModels, addModelFromPaths, removeModel, reorderModels, removeMultipleModels,
    saveProfile, createProfiles, deleteProfile, reorderProfiles, deleteMultipleProfiles, duplicateProfile,
    setDefaultProfile, renameModel, updateModelTags, setDefaultModel, linkModelSplitShard, unlinkModelSplitShard, setModelPlePath,
  } = useModelLibrary({ config, configReady, status, persist, setToast, t });
  const ninferConvert = useNinferConvert({
    config,
    getLatestConfig: () => configRef.current,
    persist,
    onSyncConfig: async () => {
      const cfg = await loadConfig();
      if (cfg) adopt(cfg);
    },
    addModelFromPaths,
    setToast,
    t,
  });
  // ---- Dock 日志状态（除"日志"整页外的所有页面共用同一份展开/高度状态）----
  /** Dock 默认收起：只显示底部状态栏，主区空间最大 */
  const [logDockOpen, setLogDockOpen] = useState(false);
  /** Dock 展开高度 px（120 ~ 60% 视口），持久化到 localStorage */
  const [logDockHeight, setLogDockHeight] = useState(() => { const stored = Number(localStorage.getItem("cookllm.logDock.height")); return Number.isFinite(stored) ? Math.max(120, Math.min(window.innerHeight * 0.6, stored)) : 160; });
  const [quickModelId, setQuickModelId] = useState("");
  /** 侧边菜单收起（图标轨），持久化到 localStorage */
  const [sidebarCollapsed, setSidebarCollapsed] = useState(() => localStorage.getItem("cookllm.sidebar.collapsed") === "1");
  /** 会话沉浸模式（仅在会话页生效，隐藏侧边栏与会话顶栏，保留窗口标题栏） */
  const [zenMode, setZenMode] = useState(false);
  const {
    appUpdate,
    updatePhase,
    updateProgress,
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
  } = useAppUpdate(config, configReady);
  const handleOpenUpdateDialog = useCallback(() => setAppUpdateDialogOpen(true), [setAppUpdateDialogOpen]);
  const handleToggleScheduleOnExit = useCallback(async () => {
    try {
      const armed = await toggleScheduleOnExit();
      setToast(t(armed ? "update.toastScheduledOnExit" : "update.toastCancelledOnExit"));
      if (armed) setAppUpdateDialogOpen(false);
    } catch (error) {
      setToast(error instanceof Error ? error.message : String(error));
    }
  }, [toggleScheduleOnExit, setToast, setAppUpdateDialogOpen, t]);
  const {
    downloads, modelProgress, diskUsage, justImportedIds, refreshDiskUsage,
    handleModelDownload, handlePauseTask, handleResumeTasks, handlePauseTasks,
    handleClearDone, handleCancelTask, handleDeleteTask, deleteTasksImpl,
    handleRetry, handleReveal,
  } = useDownloads({ config, configRef, configReady, persist, setToast, appendLog, setSelectedProfiles, t });
  const {
    serviceAbnormal, tokSample, setTokSample, inferenceTrackerRef, latestInference, setLatestInference, inferenceHistory, setInferenceHistory,
    realtimeSamples,
    perfStats, busy, serviceStarting, startingModelId,
    markServiceReady, serverLifecycleHandlerRef,
    handleStart, handleStop, handleClearInferenceStats,
    orphanPids, orphanProcesses, orphanPendingModel, setOrphanPids, setOrphanProcesses,
    handleKillOrphan, handleCloseOrphanModal,
  } = useServiceController({ config, configReady, page, pageRef, status, setStatus, selectedProfiles, setMenuModelId, setLogDockOpen, setToast, appendLog, t, persist });

  /** llama.cpp 运行时管理中心（Alt+Shift+E） */
  const [engineHubOpen, setEngineHubOpen] = useState(false);
  const [engineAddModalOpen, setEngineAddModalOpen] = useState(false);
  /** 引擎更新检测结果缓存：弹窗关闭卸载后仍保留，重开无需重新检测 */
  const [engineUpdates, setEngineUpdates] = useState<Record<string, EngineUpdateInfo>>({});
  const handleSaveEngineAndSyncUpdates = async (engine: LlamaEngine) => {
    const prev = appEngines.find((e) => e.id === engine.id);
    if (
      prev &&
      (prev.path !== engine.path ||
        prev.version !== engine.version ||
        prev.backend !== engine.backend ||
        prev.cudaVersion !== engine.cudaVersion ||
        prev.engineType !== engine.engineType)
    ) {
      setEngineUpdates((map) => {
        if (!map[engine.id]) return map;
        const next = { ...map };
        delete next[engine.id];
        return next;
      });
    }
    await handleSaveEngine(engine);
  };
  const handleDeleteEngineAndSyncUpdates = (engineId: string) => {
    setEngineUpdates((map) => {
      if (!map[engineId]) return map;
      const next = { ...map };
      delete next[engineId];
      return next;
    });
    void handleDeleteEngine(engineId);
  };
  /** 配置备份导入向导弹窗 */
  const [backupImportEnvelope, setBackupImportEnvelope] = useState<ConfigBackupEnvelope | null>(null);

  useEffect(() => {
    const handleGlobalKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement)?.tagName?.toLowerCase();
      if (tag === "input" || tag === "textarea") return;

      const rawShortcut = config.shortcuts?.switchEngine;
      const configuredShortcut = rawShortcut !== undefined ? rawShortcut : DEFAULT_SHORTCUTS.switchEngine;
      if (!configuredShortcut || !configuredShortcut.trim()) {
        return;
      }

      if (isKeyboardEventMatchingShortcut(e, configuredShortcut)) {
        e.preventDefault();
        setEngineHubOpen((prev) => !prev);
      }
    };
    window.addEventListener("keydown", handleGlobalKeyDown);
    return () => window.removeEventListener("keydown", handleGlobalKeyDown);
  }, [config.shortcuts?.switchEngine]);

  const adopt = (cfg: AppConfig) => {
    const usable = migrateConfig(cfg);
    setConfig(usable);
    /** 从磁盘配置同步界面语言（未设置过则回退中文） */
    setLocale(usable.language ?? "zh");
    setSelectedProfiles((previous) => {
      const next: Record<string, string> = {};
      for (const model of usable.models) {
        const prevId = model.profiles.some((p) => p.id === previous[model.id]) ? previous[model.id] : undefined;
        next[model.id] = prevId || model.defaultProfileId || model.profiles[0]?.id || "";
      }
      return next;
    });
    // 若历史配置中有缺少预设的模型，通过 migrateConfig 自动补齐后静默回写磁盘
    const needPersist = usable.models.some((m, idx) => m.profiles.length !== (cfg.models?.[idx]?.profiles?.length ?? 0));
    if (needPersist) {
      void saveConfig(usable);
    }
  };

  useEffect(() => {
    let active = true; let unlisten: (() => void) | undefined; let unlistenLifecycle: (() => void) | undefined; let unlistenConfig: (() => void) | undefined; let unlistenEngineHub: (() => void) | undefined; let unlistenWebUi: (() => void) | undefined;
    void (async () => {
      try {
        if (isTauri()) {
          const loaded = await loadConfig();
          if (active && loaded) adopt(loaded);
          const current = await getServerStatus(); if (active) setStatus(current);
          // 检测是否存在上次运行未正常退出的后台残留 llama-server 进程
          void checkOrphanServer().then((orphanInfo) => {
            if (active && orphanInfo.hasOrphan && orphanInfo.pids.length > 0) {
              setOrphanPids(orphanInfo.pids);
              setOrphanProcesses(orphanInfo.processes ?? null);
              appendLog(t("orphan.detectedLog", { pids: orphanInfo.pids.join(", ") }), "system");
            }
          }).catch(() => undefined);
          // 服务生命周期事件：托盘启动/停止时同步主界面过渡动画与异常标记（ref 转发读取最新闭包）
          unlistenLifecycle = await onServerLifecycle((payload) => {
            if (active) serverLifecycleHandlerRef.current(payload);
          });
          // WebUI 资源准备状态：只有最终失败才常驻会话页横幅；重试/就绪时自动收起
          unlistenWebUi = await onWebUiState((payload) => {
            if (active) setWebUiState(payload.phase === "failed" ? payload : null);
          });
          // 快捷键等后台操作触发的配置变更事件
          unlistenConfig = await onConfigUpdated((updated) => {
            if (active && updated) adopt(updated);
          });
          // 全局快捷键呼出引擎管理界面事件
          unlistenEngineHub = await onShortcutOpenEngineHub(() => {
            if (active) setEngineHubOpen((prev) => !prev);
          });
          unlisten = await onLlamaLog((payload) => {
            if (!active) return;
            queueLogs([payload]);
            // 服务「真正」就绪 = 引擎加载完毕并开始监听（llama.cpp: server is listening / Ninfer: listening on）。
            // 与后端探针广播的 ready 事件互为兜底：任一先到都会收尾过渡动画。
            // 该信号同时驱动「自动收起 Dock」「结束启动旋转动画」「播报已启动」，保证三者同步完成。
            if (READY_LOG_RE.test(payload.line)) markServiceReady(true);

            // 结构化推理指标跟踪（Prefill / Decode / KV Cache 命中）
            const trackerRes = inferenceTrackerRef.current.processLine(payload.line);
            if (trackerRes.updated && trackerRes.latest) {
              setLatestInference({ ...trackerRes.latest });
              setInferenceHistory(inferenceTrackerRef.current.getHistory());
              const speed = trackerRes.latest.decodeTps ?? trackerRes.latest.prefillTps;
              if (speed != null) setTokSample({ rate: speed, at: Date.now() });
            } else {
              const tps = parseTokPerSec(payload.line);
              if (tps !== null) setTokSample({ rate: tps, at: Date.now() });
            }
          });
          void onTrayViewError((errMsg) => {
            if (!active) return;
            setLogDockOpen(true);
            if (errMsg) {
              setToast(errMsg);
            }
          });
        } else {
          const stored = localStorage.getItem("cookllm-config"); if (stored && active) { const parsed = JSON.parse(stored) as AppConfig; adopt(parsed); }
        }
      } catch (error) { appendLog(t("log.initFailed", { error: String(error) }), "stderr"); }
      // 无论成功失败，配置读取阶段结束 → 解锁轮询
      if (active) setConfigReady(true);
    })();
    return () => { active = false; unlisten?.(); unlistenLifecycle?.(); unlistenConfig?.(); unlistenEngineHub?.(); unlistenWebUi?.(); };
  }, []);



  /** Dock 高度持久化：下次进入会话页时恢复 */
  useEffect(() => { localStorage.setItem("cookllm.logDock.height", String(logDockHeight)); }, [logDockHeight]);
  useEffect(() => { localStorage.setItem("cookllm.sidebar.collapsed", sidebarCollapsed ? "1" : "0"); }, [sidebarCollapsed]);
  /** 服务停止后 WebUI 状态失效，避免下次启动前残留上一次的失败横幅 */
  useEffect(() => { if (!status.running) setWebUiState(null); }, [status.running]);

  /** 配置未就绪时沿用缓存的启动主题，读盘完成后再以配置文件为准 */
  const theme = config.theme || readCachedTheme();
  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    /** configReady 之前不写缓存：此时的 theme 只是回退值，避免浅色默认覆盖已缓存的深色 */
    if (configReady) {
      try { localStorage.setItem("cookllm.theme", theme); } catch {}
    }
    void setWindowTheme(theme === "dark");
  }, [theme, configReady]);

  /** 首帧完成渲染后显示窗口：使用双 requestAnimationFrame 确保 React DOM 真正绘制到 WebView2 缓冲区后再显示窗口，彻底消除黑屏与闪烁 */
  useLayoutEffect(() => {
    if (!isTauri()) return;
    let cancelled = false;
    let count = 0;
    const checkFrame = () => {
      if (cancelled) return;
      count++;
      if (count >= 2) {
        showMainWindow().catch(() => {});
        const now = Date.now();
        const startup = window.__startup;
        reportStartupTiming({
          pageLoadMs: startup?.wall0 ?? now,
          splashShownMs: startup?.domReady || now,
          reactMountedMs: now,
        }).catch(() => {});
      } else {
        requestAnimationFrame(checkFrame);
      }
    };
    requestAnimationFrame(checkFrame);
    return () => {
      cancelled = true;
    };
  }, []);

  // 离开会话页时自动退出沉浸模式
  useEffect(() => {
    if (page !== "playground" && zenMode) {
      setZenMode(false);
    }
  }, [page, zenMode]);

  const sidebarNav = useMemo(() => resolveSidebarNav(config), [config]);

  // 实验室提示条仅在首次打开时展示：离开实验室页面或带提示关闭窗口后记为已读
  const prevPageForNoticeRef = useRef<Page>(page);
  useEffect(() => {
    const prev = prevPageForNoticeRef.current;
    prevPageForNoticeRef.current = page;
    if (prev === "lab" && page !== "lab" && labBetaNoticeVisible) {
      dismissLabBetaNotice();
    }
  }, [page, labBetaNoticeVisible]);

  useEffect(() => {
    if (page !== "lab" || !labBetaNoticeVisible) return;
    const markSeen = () => {
      try {
        localStorage.setItem(LAB_BETA_NOTICE_KEY, "1");
      } catch {}
    };
    window.addEventListener("beforeunload", markSeen);
    return () => window.removeEventListener("beforeunload", markSeen);
  }, [page, labBetaNoticeVisible]);

  // 菜单隐藏或关闭实验室开关时，自动切回「模型仓库」并按需收起转换弹窗
  useEffect(() => {
    if (!configReady) return;
    if (sidebarNav.hidden.has(page)) {
      setPage("models");
    }
    if (config.labEnabled === false && ninferConvert.targetModel && !ninferConvert.converting && !ninferConvert.downloadingBundle) {
      ninferConvert.closeModal();
    }
  }, [
    configReady,
    config.labEnabled,
    sidebarNav.hidden,
    page,
    ninferConvert.targetModel,
    ninferConvert.converting,
    ninferConvert.downloadingBundle,
    ninferConvert.closeModal,
  ]);

  // F11 快捷键切换会话沉浸模式（非会话页不拦截，且绝不占用/拦截 WebUI 设置等常用的 Esc 键）
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === "F11" && page === "playground") {
        e.preventDefault();
        setZenMode((v) => !v);
      }
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [page]);



  const activeModel = config.models.find((model) => model.id === status.modelId);
  const activeProfile = activeModel?.profiles.find((profile) => profile.id === status.profileId);

  /** 当前运行预设是否开启 MTP / 投机解码（分析页据此决定是否展示接受率卡片） */
  const mtpEnabled = useMemo(() => {
    if (!activeProfile) return false;
    if (status.engineType === "ninfer_kvmem") return activeProfile.specMtp ?? true;
    if (status.engineType === "ninfer") return activeProfile.specMtp ?? activeProfile.mtp;
    if (status.engineType === "basalt") {
      return (activeProfile.basaltDrafter ?? "auto") !== "off" && activeProfile.basaltSpec !== 0;
    }
    if (status.engineType === "polystrata" || status.engineType === "polystrata_kvmem") {
      if (activeProfile.specType) return activeProfile.specType !== "none";
      return activeProfile.mtp || Boolean(activeProfile.mtpDraftPath?.trim());
    }
    if (activeProfile.specType) {
      return activeProfile.specType !== "none";
    }
    return activeProfile.mtp || Boolean(activeProfile.mtpDraftPath?.trim());
  }, [activeProfile, status.engineType]);

  /** 当前运行预设的投机算法：分析页接受率卡片据此显示 MTP / DFlash / DFlash 2 */
  const specBackend = useMemo(() => {
    if (!mtpEnabled || !activeProfile) return null;
    if (status.engineType === "ninfer" || status.engineType === "ninfer_kvmem") return activeProfile.ninferSpecType ?? "mtp";
    if (status.engineType === "basalt") {
      if (activeProfile.basaltDrafter === "mtp") return "mtp";
      if (activeProfile.basaltDrafter === "dmtp") return "dmtp";
      return "dflash2";
    }
    if (status.engineType === "polystrata" || status.engineType === "polystrata_kvmem") {
      if (activeProfile.specType === "dmtp") return "dmtp";
      if (activeProfile.specType === "dflash") return "dflash2";
      return activeProfile.specType === "draft" ? "draft" : "mtp";
    }
    if (activeProfile.ninferSpecType) return activeProfile.ninferSpecType;
    return activeProfile.specType === "mtp" ? "mtp" : null;
  }, [mtpEnabled, activeProfile, status.engineType]);

  /** 底部状态栏胶囊展示的引擎分支：运行中准确展示当前服务实际使用的引擎分支，未运行时展示全局默认引擎 */
  const dockEngine = useMemo(() => {
    if (status.running) {
      if (activeProfile?.engineId) {
        const matched = appEngines.find((e) => e.id === activeProfile.engineId);
        if (matched) return matched;
      }
      if (status.engineName) {
        const matched = appEngines.find((e) => e.name === status.engineName);
        if (matched) return matched;
        return {
          id: "running",
          name: status.engineName,
          path: "",
          backend: status.engineBackend || "cuda",
        };
      }
    }
    return activeAppEngine;
  }, [status.running, status.engineName, status.engineBackend, activeProfile?.engineId, appEngines, activeAppEngine]);
  /** 浏览器/iframe 无法导航到 0.0.0.0，统一替换为 127.0.0.1（用户显式配置的局域网 IP 保留原样） */
  const browserHost = (() => { const host = activeProfile?.host || "0.0.0.0"; return host === "0.0.0.0" ? "127.0.0.1" : host; })();
  const port = status.port || activeProfile?.port || 9931;
  // 启用 API Key 时后端会启动本机回环代理，WebUI 与指标请求经代理自动补鉴权头
  const webUiPort = status.webuiPort || port;
  const webUiUrl = `http://${status.webuiPort ? "127.0.0.1" : browserHost}:${webUiPort}`;
  const openWebUi = useCallback(async () => {
    if (!status.running) return;
    await openExternal(webUiUrl);
    setToast(t("toast.webUiOpened"));
  }, [status.running, webUiUrl, setToast, t]);
  /** 网络恢复后重新准备会话界面资源；后台线程仍在跑时后端会忽略本次请求 */
  const retryWebUi = useCallback(async () => {
    try {
      await requestWebUiRetry();
      setWebUiState(null);
    } catch (error) {
      setToast(String(error));
    }
  }, [setToast]);

  const exportBackup = useCallback(async () => {
    try {
      const path = await exportConfigBackup();
      if (path) setToast(t("toast.backupExported"));
    } catch (error) {
      setToast(t("toast.backupFailed", { error: String(error) }));
    }
  }, [setToast, t]);
  const importBackup = useCallback(async () => {
    try {
      const envelope = await pickConfigBackup();
      if (!envelope) return;
      const migrated = migrateConfig(envelope.config);
      setBackupImportEnvelope({
        ...envelope,
        config: migrated,
      });
    } catch (error) {
      setToast(t("toast.backupFailed", { error: String(error) }));
    }
  }, [setToast, t]);
  const handleToggleSidebarCollapsed = useCallback(() => setSidebarCollapsed((value) => !value), []);
  const handleToggleTheme = useCallback(() => {
    const latest = configRef.current;
    const currentTheme = latest.theme || readCachedTheme();
    void persist({ ...latest, theme: currentTheme === "dark" ? "light" : "dark" });
  }, [persist]);
  const handleToggleZenMode = useCallback(() => setZenMode((v) => !v), []);
  const handleToggleLogDock = useCallback(() => setLogDockOpen((value) => !value), []);
  const handleOpenEngineHub = useCallback(() => setEngineHubOpen(true), []);
  const handleChangeLlamaReleaseChannel = useCallback(
    (channel: LlamaReleaseChannel) => {
      const latest = configRef.current;
      void persist({ ...latest, llamaReleaseChannel: channel }, "");
      setEngineUpdates((map) => {
        let changed = false;
        const next = { ...map };
        for (const [id, info] of Object.entries(next)) {
          if (info.channel && info.channel !== channel) {
            delete next[id];
            changed = true;
          }
        }
        return changed ? next : map;
      });
    },
    [persist],
  );
  const handleGoSettings = useCallback(() => setPage("settings"), []);
  const handleOpenProfiles = useCallback(() => setPage("profiles"), []);
  const handleSelectModelProfile = useCallback((modelId: string, profileId: string) => {
    setSelectedProfiles((previous) => ({ ...previous, [modelId]: profileId }));
  }, [setSelectedProfiles]);
  const handleEditModelProfile = useCallback((model: import("./types").ModelAsset, profile: import("./types").Profile) => {
    setProfileEditing({ modelId: model.id, profile });
  }, [setProfileEditing]);
  const handleAddModelProfile = useCallback((model: import("./types").ModelAsset) => {
    const isN = model.path.toLowerCase().endsWith(".ninfer");
    const baseP = isN ? DEFAULT_NINFER_PROFILES[0] : DEFAULT_PROFILES[0];
    setProfileEditing({ modelId: model.id, profile: { ...baseP, id: uid("profile"), name: t("newProfile") } });
  }, [setProfileEditing, t]);
  const startQuick = useCallback(async () => {
    const latest = configRef.current;
    const id = quickModelId || latest.preferredModelId || latest.models[0]?.id || "";
    const model = latest.models.find((item) => item.id === id) || latest.models[0];
    if (!model) return setToast(t("toast.addFirst"));
    await handleStart(model);
  }, [quickModelId, handleStart, setToast, t]);
  const handleToggleTopbarService = useCallback(() => {
    if (status.running || serviceStarting) return handleStop();
    return startQuick();
  }, [status.running, serviceStarting, handleStop, startQuick]);

  /** 当前页是否使用 Dock 日志（除"日志"整页外所有页面）：Dock 参与布局，无悬浮遮挡 */
  const isDockPage = PAGE_LOG_MODE[page] === "dock";

  /** 性能卡片 DIY 配置：主开关关闭时整卡退回状态视图，不残留空磁贴与采样节拍 */
  const perfConfig = useMemo(() => resolvePerfConfig(config), [config]);

  /** 侧边栏「社区探索」下载角标：后台有进行中任务时显示数量 + 环形总进度 */
  const activeTaskList = downloads.filter((item) => item.status === "active");
  const exploreActive = activeTaskList.length;
  const exploreBadge = exploreActive > 0 ? String(exploreActive) : undefined;
  /** 环形进度的总进度：按各任务已下载字节数加权（无总量的任务不计入分母） */
  const exploreProgressBytes = activeTaskList.reduce((sum, item) => ({ downloaded: sum.downloaded + (item.downloaded || 0), total: sum.total + (item.total && item.total > 0 ? item.total : 0) }), { downloaded: 0, total: 0 });
  const exploreProgress = exploreProgressBytes.total > 0 ? Math.min(100, Math.round((exploreProgressBytes.downloaded / exploreProgressBytes.total) * 100)) : 0;

  return <div className={cn("app-shell", sidebarCollapsed && "sidebar-collapsed", zenMode && "zen-mode")}>
    <Sidebar page={page} onPage={setPage} downloadBadge={exploreBadge} badgeProgress={exploreActive > 0 ? exploreProgress : undefined} updateAvailable={appUpdate?.status === "available"} updatePhase={updatePhase} updateTag={appUpdate?.status === "available" ? appUpdate.latestTag : undefined} updatePercent={updateProgress?.percent} scheduledOnExit={scheduledOnExit} onOpenUpdateDialog={handleOpenUpdateDialog} navOrder={sidebarNav.order} hiddenPages={sidebarNav.hidden} status={status} abnormal={serviceAbnormal} perfStats={perfStats} perfConfig={perfConfig} collapsed={sidebarCollapsed} onToggleCollapsed={handleToggleSidebarCollapsed} theme={theme} onToggleTheme={handleToggleTheme} />
    <div className={cn("workspace", isDockPage && "dock-mode")}><Topbar page={page} status={status} abnormal={serviceAbnormal} busy={busy} serviceStarting={serviceStarting} onToggleService={handleToggleTopbarService} models={config.models} modelId={quickModelId || config.preferredModelId || config.models[0]?.id || ""} onSelectModel={setQuickModelId} zenMode={zenMode} onToggleZenMode={handleToggleZenMode} /><main className="main-content">
      {page === "models" && <ModelsPage config={config} models={filteredModels} status={status} selectedProfiles={selectedProfiles} busy={busy} serviceStarting={serviceStarting} startingModelId={startingModelId} query={query} onQuery={setQuery} onAddModel={openImport} onSelectProfile={handleSelectModelProfile} onStart={handleStart} onStop={handleStop} onEditProfile={handleEditModelProfile} onAddProfile={handleAddModelProfile} onRenameModel={renameModel} onUpdateModelTags={updateModelTags} onSetDefaultModel={setDefaultModel} onLinkSplitShard={linkModelSplitShard} onUnlinkSplitShard={unlinkModelSplitShard} onSetModelPlePath={setModelPlePath} onOpenProfiles={handleOpenProfiles} menuModelId={menuModelId} onMenuModel={setMenuModelId} onRemoveModel={removeModel} onReorderModel={reorderModels} onDeleteMultipleModels={removeMultipleModels} justImportedIds={justImportedIds} onToast={setToast} />}
      <Suspense fallback={null}>
        {exploreMounted && <ExplorePage visible={page === "explore"} config={config} onPersist={persist} onToast={setToast} onLog={appendLog} diskUsage={diskUsage} onRefreshDiskUsage={refreshDiskUsage} onDownload={handleModelDownload} activeDownloads={downloads} progressMap={modelProgress} onPauseTask={handlePauseTask} onResumeTasks={handleResumeTasks} onPauseTasks={handlePauseTasks} onClearDone={handleClearDone} onCancelTask={handleCancelTask} onDeleteTask={handleDeleteTask} onDeleteTasks={deleteTasksImpl} onRetry={handleRetry} onReveal={handleReveal} onGoSettings={handleGoSettings} />}
        {page === "profiles" && <ProfilesPage models={config.models} engines={config.engines} activeEngineId={config.activeEngineId} onEdit={(modelId, profile) => setProfileEditing({ modelId, profile })} onDelete={deleteProfile} onDuplicate={duplicateProfile} onSetDefault={setDefaultProfile} onReorderProfile={reorderProfiles} onDeleteProfiles={deleteMultipleProfiles} onCreateProfiles={createProfiles} />}
      </Suspense>
      {/* 会话页保持常驻（隐藏而非卸载）：切换菜单不销毁内嵌 WebUI，回来时无需从聊天记录重新进入；WebUI 始终填满 Dock 下全部剩余高度 */}
      <Playground visible={page === "playground"} status={status} webUiUrl={webUiUrl} webUiState={webUiState} onRetryWebUi={retryWebUi} modelName={activeModel ? modelTitle(activeModel) : undefined} onOpenWebUi={openWebUi} zenMode={zenMode} onToggleZenMode={handleToggleZenMode} theme={theme} />
      {page === "logs" && (
        <LogsPage
          logs={logs}
          status={status}
          tokPerSec={tokSample ? tokSample.rate : null}
          latestMetrics={latestInference}
          inferenceHistory={inferenceHistory}
          realtimeSamples={realtimeSamples}
          mtpEnabled={mtpEnabled}
          specBackend={specBackend}
          onClearHistory={handleClearInferenceStats}
          onClear={clearLogs}
        />
      )}
      <Suspense fallback={null}>
        {page === "lab" && config.labEnabled !== false && (
          <LabPage
            config={config}
            betaNoticeVisible={labBetaNoticeVisible}
            onDismissBetaNotice={dismissLabBetaNotice}
            converterStatus={ninferConvert.converterStatus}
            remoteRelease={ninferConvert.remoteRelease}
            checkingRelease={ninferConvert.checkingRelease}
            downloadingBundle={ninferConvert.downloadingBundle}
            downloadProgress={ninferConvert.downloadProgress}
            bundleError={ninferConvert.bundleError}
            activeTargetModel={ninferConvert.targetModel}
            minimized={ninferConvert.minimized}
            converting={ninferConvert.converting}
            onRefreshConverterStatus={ninferConvert.refreshStatus}
            onCheckRelease={ninferConvert.checkRelease}
            onDownloadBundle={ninferConvert.installBundleFromGithub}
            onCancelDownload={ninferConvert.cancelBundleDownload}
            onImportBundleZip={ninferConvert.importBundleZip}
            onPickBundleDir={ninferConvert.pickBundleDir}
            onUninstallBundle={ninferConvert.uninstallBundle}
            onSaveRepo={ninferConvert.saveConverterRepo}
            onResetRepo={ninferConvert.resetConverterRepo}
            onOpenConvert={(model) => void ninferConvert.openModal(model)}
            onExpandConvert={ninferConvert.expandModal}
            onDeleteHistory={ninferConvert.deleteHistoryItem}
            onClearHistory={ninferConvert.clearHistory}
          />
        )}
        {settingsMounted && <SettingsPage visible={page === "settings"} config={config} activeEngine={activeAppEngine} engines={appEngines} onSelectActiveEngine={handleSelectActiveEngine} appUpdate={appUpdate} updatePhase={updatePhase} updatePercent={updateProgress?.percent} scheduledOnExit={scheduledOnExit} checkingUpdate={appUpdateChecking} onCheckUpdate={checkAppUpdate} onOpenUpdateDialog={handleOpenUpdateDialog} onPersist={persist} onLog={appendLog} onOpenEngineHub={handleOpenEngineHub} onExportBackup={exportBackup} onImportBackup={importBackup} />}
      </Suspense>
    </main>
      {config.labEnabled !== false && ninferConvert.targetModel && ninferConvert.minimized && (
        <ConvertMinimizedBar
          targetModel={ninferConvert.targetModel}
          converting={ninferConvert.converting}
          convertProgress={ninferConvert.convertProgress}
          convertResult={ninferConvert.convertResult}
          convertError={ninferConvert.convertError}
          onExpand={ninferConvert.expandModal}
          onClose={ninferConvert.closeModal}
        />
      )}
      {/* Dock 日志参与布局（收起=底部状态栏 / 展开=可调高度面板），各页面共用同一份状态，不遮挡内容；仅"日志"整页除外 */}
      {isDockPage && (
        <LogDock
          open={logDockOpen}
          height={logDockHeight}
          logs={logDockOpen ? logs : EMPTY_LOGS}
          status={status}
          modelName={activeModel ? modelTitle(activeModel) : undefined}
          profileName={activeProfile?.name || status.profileName}
          abnormal={serviceAbnormal}
          tokPerSec={logDockOpen && tokSample ? tokSample.rate : null}
          latestMetrics={logDockOpen ? latestInference : null}
          inferenceHistory={logDockOpen ? inferenceHistory : undefined}
          onClearHistory={handleClearInferenceStats}
          activeEngineName={dockEngine?.name}
          activeEngineBackend={dockEngine?.backend}
          activeEngineCudaVersion={dockEngine?.cudaVersion}
          onOpenEnginePicker={handleOpenEngineHub}
          onToggle={handleToggleLogDock}
          onHeightChange={setLogDockHeight}
          onClear={clearLogs}
        />
      )}
    </div>
    <Suspense fallback={null}>
      {profileEditing && <ProfileEditor engines={config.engines} activeEngineId={config.activeEngineId} model={config.models.find((m) => m.id === profileEditing.modelId)} profile={profileEditing.profile} defaultProfileId={config.models.find((m) => m.id === profileEditing.modelId)?.defaultProfileId} onClose={() => setProfileEditing(null)} onSave={(profile, isDefault) => saveProfile(profileEditing.modelId, profile, isDefault)} />}
      {importOpen && <ImportModelModal existingPaths={new Set(config.models.map((model) => model.path.toLowerCase()))} onClose={() => setImportOpen(false)} onImport={handleImportModels} />}
      {engineHubOpen && (
        <EngineHubModal
          open={engineHubOpen}
          onClose={() => setEngineHubOpen(false)}
          activeEngineId={config.activeEngineId}
          engines={appEngines}
          defaultLlamaBackend={config.llamaBackend}
          defaultLlamaCudaVersion={config.llamaCudaVersion}
          llamaReleaseChannel={config.llamaReleaseChannel || "nightly"}
          onChangeLlamaReleaseChannel={handleChangeLlamaReleaseChannel}
          onSelectActiveEngine={handleSelectActiveEngine}
          onSaveEngine={handleSaveEngineAndSyncUpdates}
          onDeleteEngine={handleDeleteEngineAndSyncUpdates}
          updateMap={engineUpdates}
          setUpdateMap={setEngineUpdates}
          onOpenAddModal={() => setEngineAddModalOpen(true)}
          onInstallOfficialEngine={startOfficialInstall}
          onLog={appendLog}
        />
      )}
      {engineAddModalOpen && (
        <EngineModal
          onSave={(engine, setAsActive) => {
            let nextEngines = config.engines && config.engines.length > 0 ? [...config.engines] : [];
            nextEngines.push(engine);
            const nextActiveId = setAsActive ? engine.id : config.activeEngineId;
            const nextServerPath = setAsActive ? engine.path : config.serverPath;
            void persist(
              {
                ...config,
                engines: nextEngines,
                activeEngineId: nextActiveId,
                serverPath: nextServerPath,
              },
              t("toast.settingsSaved"),
            );
            setEngineAddModalOpen(false);
            void promptEnvInitIfNeeded(engine);
          }}
          onClose={() => setEngineAddModalOpen(false)}
        />
      )}
      {installingEngine && installProgress && (
        <OfficialInstallModal
          engineType={installingEngine}
          progress={installProgress}
          installing={installingEngine !== null}
          onCancel={cancelOfficialInstall}
          onClose={closeInstallProgress}
        />
      )}
      {envInitModal && (
        <EngineEnvInitModal
          open={envInitModal.open}
          engineType={envInitModal.engineType}
          initialStatus={envInitModal.status}
          probePath={envInitModal.probePath}
          reason={envInitModal.reason}
          onClose={closeEnvInitModal}
        />
      )}
      {appUpdateDialogOpen && (
        <AppUpdateDialog
          open={appUpdateDialogOpen}
          update={appUpdate}
          phase={updatePhase}
          progress={updateProgress}
          error={updateError}
          scheduledOnExit={scheduledOnExit}
          serviceRunning={status.running}
          onStartDownload={() => startDownloadUpdate()}
          onCancelDownload={cancelDownloadUpdate}
          onRestartToUpdate={restartToUpdate}
          onToggleScheduleOnExit={handleToggleScheduleOnExit}
          onClose={() => setAppUpdateDialogOpen(false)}
        />
      )}
      {orphanPids && orphanPids.length > 0 && (
        <OrphanServerModal
          pids={orphanPids}
          processes={orphanProcesses ?? undefined}
          isStartingService={Boolean(orphanPendingModel)}
          onKill={handleKillOrphan}
          onAdoptPath={async (path) => {
            let nextEngines = config.engines && config.engines.length > 0 ? [...config.engines] : [];
            if (config.activeEngineId) {
              const idx = nextEngines.findIndex((e) => e.id === config.activeEngineId);
              if (idx >= 0) nextEngines[idx] = { ...nextEngines[idx], path };
            }
            await persist({ ...config, serverPath: path, engines: nextEngines }, t("toast.settingsSaved"));
            setToast(t("toast.settingsSaved"));
          }}
          onClose={handleCloseOrphanModal}
        />
      )}
      {backupImportEnvelope && (
        <BackupImportModal
          envelope={backupImportEnvelope}
          currentConfig={config}
          onConfirm={async (merged, summaryToast) => {
            await persist(merged, summaryToast);
            setBackupImportEnvelope(null);
          }}
          onClose={() => setBackupImportEnvelope(null)}
          checkPathsExist={pathsExist}
          onPickFolder={pickDirectory}
        />
      )}
      {config.labEnabled !== false && ninferConvert.targetModel && (
        <ConvertNinferModal
          model={ninferConvert.targetModel}
          selectedProfileId={selectedProfiles[ninferConvert.targetModel.id]}
          minimized={ninferConvert.minimized}
          converterStatus={ninferConvert.converterStatus}
          downloadingBundle={ninferConvert.downloadingBundle}
          inspecting={ninferConvert.inspecting}
          inspection={ninferConvert.inspection}
          inspectError={ninferConvert.inspectError}
          fetchingAux={ninferConvert.fetchingAux}
          auxFetchResult={ninferConvert.auxFetchResult}
          auxFetchError={ninferConvert.auxFetchError}
          searchingAux={ninferConvert.searchingAux}
          auxSearchResults={ninferConvert.auxSearchResults}
          auxSearchError={ninferConvert.auxSearchError}
          auxSearchQueried={ninferConvert.auxSearchQueried}
          converting={ninferConvert.converting}
          convertProgress={ninferConvert.convertProgress}
          convertLogs={ninferConvert.convertLogs}
          convertError={ninferConvert.convertError}
          convertResult={ninferConvert.convertResult}
          onMinimize={ninferConvert.minimizeModal}
          onGoLabBundle={() => {
            ninferConvert.minimizeModal();
            setPage("lab");
          }}
          onClose={ninferConvert.closeModal}
          onSearchAuxRepos={ninferConvert.searchAuxRepos}
          onClearAuxSearch={ninferConvert.clearAuxSearch}
          onFetchAux={ninferConvert.fetchAuxConfigs}
          onStartConvert={ninferConvert.startConversion}
          onCancelConvert={ninferConvert.cancelConversion}
        />
      )}
    </Suspense>
    {toast && <Toast>{toast}</Toast>}
  </div>;
}
