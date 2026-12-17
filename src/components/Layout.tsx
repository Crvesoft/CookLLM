import { Activity, Check, ChevronDown, Copy, FlaskConical, MessageSquareText, PanelLeftClose, PanelLeftOpen, Play, Power, Settings, SlidersHorizontal, SquareTerminal, Boxes, Globe, Loader2, Minimize, type LucideIcon } from "lucide-react";
import { getCurrentWindow } from "@tauri-apps/api/window";
import type React from "react";
import { Suspense, lazy, memo, useEffect, useRef, useState } from "react";
import { useI18n } from "../i18n";
import { isTauri } from "../tauri";
import type { AppUpdatePhase, InferenceMetrics, LlamaLogPayload, ModelAsset, Page, PerfMonitorConfig, PerformanceStats, RealtimeTpsSample, ServerStatus } from "../types";
import { cn, lineKind, modelTitle, timeLabel, copyTextToClipboard, formatLogsPlainText } from "../utils";
import { LlamaMark } from "./LlamaMark";
import MiniStatusBar from "./MiniStatusBar";

const InferenceInspector = lazy(() => import("./InferenceInspector"));

const pageLogMetaCache = new WeakMap<LlamaLogPayload, { kind: ReturnType<typeof lineKind>; time: string }>();
function getPageLogMeta(log: LlamaLogPayload) {
  let meta = pageLogMetaCache.get(log);
  if (!meta) {
    meta = { kind: lineKind(log.stream, log.line), time: timeLabel(log.timestamp) };
    pageLogMetaCache.set(log, meta);
  }
  return meta;
}

/* ==================== 自定义标题栏：窗口控制按钮（无边框窗口） ==================== */

/** Windows 11 风格的窗口字形（1px 描边，替代系统控制按钮） */
function GlyphMinimize() {
  return <svg width="10" height="10" viewBox="0 0 10 10" aria-hidden="true"><path d="M0 5h10" stroke="currentColor" strokeWidth="1" /></svg>;
}
function GlyphMaximize() {
  return <svg width="10" height="10" viewBox="0 0 10 10" aria-hidden="true"><rect x="0.5" y="0.5" width="9" height="9" fill="none" stroke="currentColor" strokeWidth="1" /></svg>;
}
function GlyphRestore() {
  return <svg width="10" height="10" viewBox="0 0 10 10" aria-hidden="true"><rect x="0.5" y="2.5" width="7" height="7" fill="none" stroke="currentColor" strokeWidth="1" /><path d="M2.5 2.5v-2h7v7h-2" fill="none" stroke="currentColor" strokeWidth="1" /></svg>;
}
function GlyphClose() {
  return <svg width="10" height="10" viewBox="0 0 10 10" aria-hidden="true"><path d="M0 0l10 10M10 0L0 10" stroke="currentColor" strokeWidth="1" /></svg>;
}

/** 最小化 / 最大化还原 / 关闭；支持在左侧嵌入低调的沉浸模式切换键 */
function WindowControls({ zenToggle }: { zenToggle?: React.ReactNode }) {
  const { t } = useI18n();
  const [maximized, setMaximized] = useState(false);
  useEffect(() => {
    if (!isTauri()) return;
    const win = getCurrentWindow();
    let disposed = false;
    let unlisten: (() => void) | undefined;
    const sync = () => { void win.isMaximized().then((value) => { if (!disposed) setMaximized(value); }); };
    sync();
    void win.onResized(sync).then((fn) => { if (disposed) fn(); else unlisten = fn; });
    return () => { disposed = true; unlisten?.(); };
  }, []);
  if (!isTauri() && !zenToggle) return null;
  return (
    <div className="window-controls">
      {zenToggle}
      {isTauri() && (
        <>
          <button title={t("win.minimize")} aria-label={t("win.minimize")} onClick={() => void getCurrentWindow().minimize()}><GlyphMinimize /></button>
          <button title={t(maximized ? "win.restore" : "win.maximize")} aria-label={t(maximized ? "win.restore" : "win.maximize")} onClick={() => void getCurrentWindow().toggleMaximize()}>{maximized ? <GlyphRestore /> : <GlyphMaximize />}</button>
          <button className="close" title={t("win.close")} aria-label={t("win.close")} onClick={() => void getCurrentWindow().close()}><GlyphClose /></button>
        </>
      )}
    </div>
  );
}

export const Sidebar = memo(function Sidebar({ page, onPage, downloadBadge, badgeProgress, updateAvailable, updatePhase, updateTag, updatePercent, scheduledOnExit, onOpenUpdateDialog, navOrder, hiddenPages, status, abnormal, perfStats, perfConfig, collapsed, onToggleCollapsed, theme, onToggleTheme }: { page: Page; onPage: (page: Page) => void; downloadBadge?: string; badgeProgress?: number; updateAvailable?: boolean; updatePhase?: AppUpdatePhase; updateTag?: string; updatePercent?: number; scheduledOnExit?: boolean; onOpenUpdateDialog?: () => void; navOrder: Page[]; hiddenPages: Set<Page>; status: ServerStatus; abnormal: boolean; perfStats: PerformanceStats | null; perfConfig: PerfMonitorConfig; collapsed: boolean; onToggleCollapsed: () => void; theme: string; onToggleTheme: () => void }) {
  const { t } = useI18n();
  const navMeta: Record<Page, { label: string; icon: LucideIcon; badge?: string; badgeProgress?: number }> = {
    models: { label: t("nav.models"), icon: Boxes },
    profiles: { label: t("nav.profiles"), icon: SlidersHorizontal },
    explore: { label: t("nav.explore"), icon: Globe, badge: downloadBadge, badgeProgress },
    playground: { label: t("nav.playground"), icon: MessageSquareText },
    logs: { label: t("nav.logs"), icon: SquareTerminal },
    lab: { label: t("nav.lab"), icon: FlaskConical },
    settings: { label: t("nav.settings"), icon: Settings },
  };
  const nav: Array<{ id: Page; label: string; icon: LucideIcon; badge?: string; badgeProgress?: number; dot?: boolean }> = navOrder
    .filter((id) => !hiddenPages.has(id))
    .map((id) => ({ id, ...navMeta[id] }));
  return <aside className={cn("sidebar", collapsed && "collapsed")}>
    {/* 品牌区即标题栏左端：deep 拖拽区（收起/展开按钮自身可点击，自动豁免拖拽） */}
    <div className="brand" data-tauri-drag-region="deep"><div className="brand-mark"><LlamaMark size={36} /></div><div className="brand-name"><strong>CookLLM</strong></div><button className="sidebar-toggle" title={collapsed ? t("expandMenu") : t("collapseMenu")} aria-label={collapsed ? t("expandMenu") : t("collapseMenu")} onClick={onToggleCollapsed}>{collapsed ? <PanelLeftOpen size={16} /> : <PanelLeftClose size={16} />}</button></div>
    <div className="side-section-label">{t("workspace")}</div>
    <nav className="side-nav">{nav.map((item) => { const Icon = item.icon; return <button key={item.id} title={collapsed ? item.label : undefined} className={cn("side-link", page === item.id && "active")} onClick={() => onPage(item.id)}><Icon size={18} /><span>{item.label}</span>{item.badge && <em className={cn("download-badge", item.badgeProgress != null && "ring")}><svg viewBox="0 0 18 18" aria-hidden="true"><circle className="badge-track" cx="9" cy="9" r="7" /><circle className="badge-fill" cx="9" cy="9" r="7" style={{ strokeDashoffset: `${43.98 * (1 - Math.max(0, Math.min(100, item.badgeProgress ?? 0)) / 100)}` }} /></svg><span>{item.badge}</span></em>}{item.dot && <i className="update-dot" aria-hidden="true" />}</button>; })}</nav>
    <div className="sidebar-spacer" />
    {/* 收起时仅用 CSS 隐藏（保持挂载）：迷你图的采样历史在收放之间不丢失 */}
    <MiniStatusBar status={status} abnormal={abnormal} perfStats={perfStats} perfConfig={perfConfig} theme={theme} updateAvailable={updateAvailable} updatePhase={updatePhase} updateTag={updateTag} updatePercent={updatePercent} scheduledOnExit={scheduledOnExit} onOpenUpdateDialog={onOpenUpdateDialog} onToggleTheme={onToggleTheme} />
  </aside>;
});

export const Topbar = memo(function Topbar({ page, status, abnormal, busy, serviceStarting, onToggleService, models, modelId, onSelectModel, zenMode, onToggleZenMode }: { page: Page; status: ServerStatus; abnormal: boolean; busy: boolean; serviceStarting?: boolean; onToggleService: () => void; models: ModelAsset[]; modelId: string; onSelectModel: (id: string) => void; zenMode?: boolean; onToggleZenMode?: () => void }) {
  const { t } = useI18n();
  /** 状态融入模型组件：运行中用只读胶囊替代下拉框（绿点 + 模型名称），停止服务后自动还原为可选下拉框 */
  const active = models.find((model) => model.id === status.modelId);
  const runningLabel = active ? modelTitle(active) : status.modelName || t("modelFallback");
  const isZenActive = zenMode && page === "playground";
  /** 忙碌（启停请求进行中）或启动中（接口未就绪）统一走旋转过渡，避免图标生硬跳变 */
  const pending = busy || !!serviceStarting;
  const [pickerOpen, setPickerOpen] = useState(false);
  const pickerRef = useRef<HTMLDivElement | null>(null);
  const selectedModel = models.find((model) => model.id === modelId);
  const pickerLabel = selectedModel ? modelTitle(selectedModel) : t("selectModel");

  useEffect(() => {
    if (!pickerOpen) return;
    const closeOnOutside = (event: PointerEvent) => {
      if (!pickerRef.current?.contains(event.target as Node)) setPickerOpen(false);
    };
    const closeOnEscape = (event: KeyboardEvent) => {
      if (event.key === "Escape") setPickerOpen(false);
    };
    document.addEventListener("pointerdown", closeOnOutside);
    document.addEventListener("keydown", closeOnEscape);
    return () => {
      document.removeEventListener("pointerdown", closeOnOutside);
      document.removeEventListener("keydown", closeOnEscape);
    };
  }, [pickerOpen]);

  useEffect(() => {
    if (status.running) setPickerOpen(false);
  }, [status.running]);

  return (
    <header className="topbar" data-tauri-drag-region="deep">
      <div className="breadcrumbs">
        <strong>{t(page === "models" ? "nav.models" : page === "explore" ? "nav.explore" : page === "profiles" ? "nav.profiles" : page === "playground" ? "nav.playground" : page === "logs" ? "nav.logs" : page === "lab" ? "nav.lab" : "nav.settings")}</strong>
        {page === "lab" && (
          <span className="topbar-beta-pill" title={t("lab.betaNotice")}>
            <FlaskConical size={11} />
            <span>{t("lab.betaBadge")}</span>
          </span>
        )}
      </div>
      <div className="topbar-actions">
        {!isZenActive && (
          <div className={cn("launcher-capsule", status.running && "running", abnormal && "abnormal", pending && "busy")} ref={pickerRef}>
            {status.running ? (
              <span className="capsule-model" title={pending ? t("statusStarting") : t("runningPrefix", { label: runningLabel })}>
                <i className={cn("status-dot", pending ? "busy" : "live")} aria-hidden="true" />
                <span>{runningLabel}</span>
              </span>
            ) : (
              <div className="capsule-select">
                <button
                  type="button"
                  className="capsule-picker-trigger"
                  title={t("selectModel")}
                  aria-haspopup="listbox"
                  aria-expanded={pickerOpen}
                  disabled={!models.length || busy}
                  onPointerDown={(event) => {
                    if (event.button !== 0 || !models.length || busy) return;
                    event.preventDefault();
                    setPickerOpen((value) => !value);
                  }}
                  onKeyDown={(event) => {
                    if (event.key === "Enter" || event.key === " " || event.key === "ArrowDown") {
                      event.preventDefault();
                      setPickerOpen((value) => !value);
                    }
                  }}
                >
                  <i className={cn("status-dot", pending ? "busy" : "idle")} aria-hidden="true" />
                  <span className="capsule-picker-name">{pickerLabel}</span>
                  <ChevronDown size={12} className={cn("capsule-chevron", pickerOpen && "open")} aria-hidden="true" />
                </button>
              </div>
            )}
            <span className="capsule-divider" aria-hidden="true" />
            <button
              type="button"
              className={cn("capsule-btn", status.running && "running", pending && "busy")}
              disabled={busy && !serviceStarting}
              onClick={() => { setPickerOpen(false); onToggleService(); }}
              title={t(status.running || serviceStarting ? "stopService" : "startService")}
              aria-label={t(status.running || serviceStarting ? "stopService" : "startService")}
            >
              {pending ? (
                <Loader2 size={12} className="spin" />
              ) : status.running ? (
                <Power size={13} />
              ) : (
                <Play size={13} />
              )}
            </button>
            {pickerOpen && !status.running && (
              <div className="model-picker-menu" role="listbox" aria-label={t("selectModel")}>
                {models.map((item) => (
                  <button
                    type="button"
                    key={item.id}
                    role="option"
                    aria-selected={item.id === modelId}
                    className={cn("model-picker-item", item.id === modelId && "selected")}
                    onPointerDown={(event) => {
                      if (event.button !== 0) return;
                      event.preventDefault();
                      onSelectModel(item.id);
                      setPickerOpen(false);
                    }}
                    onKeyDown={(event) => {
                      if (event.key === "Enter" || event.key === " ") {
                        event.preventDefault();
                        onSelectModel(item.id);
                        setPickerOpen(false);
                      }
                    }}
                  >
                    <span className="model-picker-name">{modelTitle(item)}</span>
                    {item.id === modelId && <Check size={13} className="opt-check" aria-hidden="true" />}
                  </button>
                ))}
              </div>
            )}
          </div>
        )}
      </div>
      <WindowControls
        zenToggle={
          page === "playground" && zenMode && onToggleZenMode ? (
            <button
              type="button"
              className="zen-control-btn"
              onClick={onToggleZenMode}
              title={t("zen.exit")}
              aria-label={t("zen.exit")}
            >
              <Minimize size={13} />
            </button>
          ) : undefined
        }
      />
    </header>
  );
});

export function LogsPage({
  logs,
  status,
  tokPerSec,
  latestMetrics,
  inferenceHistory,
  realtimeSamples,
  mtpEnabled,
  specBackend,
  onClearHistory,
  onClear,
}: {
  logs: LlamaLogPayload[];
  status: ServerStatus;
  tokPerSec?: number | null;
  latestMetrics?: InferenceMetrics | null;
  inferenceHistory?: InferenceMetrics[];
  realtimeSamples?: RealtimeTpsSample[];
  mtpEnabled?: boolean;
  specBackend?: string | null;
  onClearHistory?: () => void;
  onClear: () => void;
}) {
  const { t } = useI18n();
  const endRef = useRef<HTMLDivElement>(null);
  const [copied, setCopied] = useState(false);

  const handleCopyLogs = async () => {
    if (!logs.length) return;
    const text = formatLogsPlainText(logs);
    const ok = await copyTextToClipboard(text);
    if (ok) {
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    }
  };

  /** 性能分析与运行日志记忆性选择：记录到 localStorage，切页回来时保持上次的选择 */
  const [tab, setTabState] = useState<"logs" | "perf">(() => {
    try {
      const saved = localStorage.getItem("cookllm_logs_tab");
      if (saved === "logs" || saved === "perf") return saved;
    } catch {}
    return "logs";
  });

  const setTab = (newTab: "logs" | "perf") => {
    setTabState(newTab);
    try {
      localStorage.setItem("cookllm_logs_tab", newTab);
    } catch {}
  };

  /** 服务若关闭后重新启动，自动切回"运行日志"以便查看启动状态；其余情况（如菜单切换）保留记忆性选择 */
  const prevRunningRef = useRef(status.running);
  useEffect(() => {
    if (!prevRunningRef.current && status.running) {
      setTabState("logs");
      try {
        localStorage.setItem("cookllm_logs_tab", "logs");
      } catch {}
    }
    prevRunningRef.current = status.running;
  }, [status.running]);

  // 立即跳到最后一行（无平滑动画，避免切页时从首行可见地滑到底）
  useEffect(() => { endRef.current?.scrollIntoView(); }, [logs, tab]);

  return (
    <div className="logs-page">
      <div className="console-toolbar">
        <div className="dock-tabs" role="tablist">
          <button type="button" role="tab" aria-selected={tab === "logs"} className={cn("dock-tab", tab === "logs" && "active")} onClick={() => setTab("logs")}>
            <SquareTerminal size={12} />{t("dock.tabLogs")}
          </button>
          <button type="button" role="tab" aria-selected={tab === "perf"} className={cn("dock-tab", tab === "perf" && "active")} onClick={() => setTab("perf")}>
            <Activity size={12} />{t("dock.tabPerf")}
          </button>
          {status.running ? (
            <span className="live-badge">
              <i />
              {t("statusRunning")}
            </span>
          ) : (
            <span className="logs-idle">{t("statusStopped")}</span>
          )}
        </div>
        <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
          {tab === "logs" ? (
            <>
              <button
                type="button"
                onClick={handleCopyLogs}
                disabled={!logs.length}
                title={copied ? t("logsCopied") : t("copyLogs")}
                style={{ display: "inline-flex", alignItems: "center", gap: 4 }}
              >
                {copied ? <Check size={11} style={{ color: "#34d399" }} /> : <Copy size={11} />}
                <span>{copied ? t("logsCopied") : t("copyLogs")}</span>
              </button>
              <button type="button" onClick={onClear}>{t("clearLogs")}</button>
            </>
          ) : (
            onClearHistory && <button type="button" onClick={onClearHistory}>{t("perf.clearStats")}</button>
          )}
        </div>
      </div>

      {tab === "perf" ? (
        <div className="dock-perf-pane">
          <Suspense fallback={null}>
            <InferenceInspector
              metrics={latestMetrics ?? null}
              history={inferenceHistory || []}
              realtime={realtimeSamples || []}
              mtpEnabled={mtpEnabled}
              specBackend={specBackend}
              serviceRunning={status.running}
              onClearHistory={onClearHistory}
              mode="page"
            />
          </Suspense>
        </div>
      ) : (
        <div className="console-lines">
          {logs.length ? logs.map((log, index) => {
            const { kind, time } = getPageLogMeta(log);
            return (
              <div className={cn("log-line", kind)} key={`${log.timestamp}-${index}`}>
                <span>{time}</span>
                <em>{kind === "err" ? "ERR" : kind === "warn" ? "WRN" : kind === "system" ? "SYS" : "OUT"}</em>
                <code>{log.line}</code>
              </div>
            );
          }) : <div className="console-empty">{t("noLogs")}</div>}
          <div ref={endRef} />
        </div>
      )}
    </div>
  );
}

export function Toast({ children }: { children: React.ReactNode }) { return <div className="toast"><Check size={15} />{children}</div>; }
