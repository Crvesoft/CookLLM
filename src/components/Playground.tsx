import { AlertTriangle, Bot, Globe, RefreshCw, Scan } from "lucide-react";
import { memo, useEffect, useRef, useState } from "react";
import { useI18n } from "../i18n";
import type { ServerStatus } from "../types";
import { openExternal, writeClipboard, type WebUiStatePayload } from "../tauri";
import { cn } from "../utils";

const Playground = memo(function Playground({
  visible,
  status,
  webUiUrl,
  webUiState,
  onRetryWebUi,
  modelName,
  onOpenWebUi,
  zenMode,
  onToggleZenMode,
  theme,
}: {
  visible: boolean;
  status: ServerStatus;
  webUiUrl: string;
  webUiState?: WebUiStatePayload | null;
  onRetryWebUi?: () => void;
  modelName?: string;
  onOpenWebUi: () => void;
  zenMode?: boolean;
  onToggleZenMode?: () => void;
  theme: "dark" | "light";
}) {
  const { t } = useI18n();
  /** 刷新内嵌 WebUI：key 变化时重建 iframe（服务重启后旧页面状态失效时用） */
  const [frameKey, setFrameKey] = useState(0);
  /** 已加载完成的 WebUI 标识：新文档加载前保留遮罩，避免官方界面首帧浅色一闪 */
  const [loadedFrame, setLoadedFrame] = useState("");
  const frameId = `${webUiUrl}:${frameKey}:${status.startedAt ?? ""}:${theme}`;
  /** 让内嵌 WebUI 跟随 CookLLM 主题，而不是它自己的“跟随系统”设置；绕开 Service Worker 预缓存的 "/" */
  const frameUrl = `${webUiUrl}/index.html?cookllm-theme=${theme}`;

  const frameRef = useRef<HTMLIFrameElement | null>(null);
  useEffect(() => {
    const onMessage = (event: MessageEvent) => {
      if (!frameRef.current || event.source !== frameRef.current.contentWindow) return;
      const data = event.data as { type?: string; text?: string; url?: string } | null;
      if (!data || typeof data !== "object") return;
      if (data.type === "cookllm:copy" && typeof data.text === "string") {
        void writeClipboard(data.text).catch(() => {});
      } else if (data.type === "cookllm:open" && typeof data.url === "string") {
        void openExternal(data.url);
      } else if (data.type === "cookllm:zen-toggle") {
        onToggleZenMode?.();
      }
    };
    window.addEventListener("message", onMessage);
    return () => window.removeEventListener("message", onMessage);
  }, [onToggleZenMode]);

  return (
    <div className="playground-pane" hidden={!visible}>
      {/* 高度相对面板容器（而非视口）：填满 Dock 下全部剩余高度，Dock 展开时随 flex 布局自动缩小 */}
      <section className="playground-layout">
        <div className="chat-panel">
          <div className="chat-header">
            <div><Bot size={18} /><span>{modelName || "Local model"}</span></div>
            <div className="playground-actions">
              <button
                type="button"
                className="chat-action-btn"
                title={status.running ? t("refreshWebUi") : t("waitingService")}
                aria-label={t("refreshWebUi")}
                disabled={!status.running}
                onClick={() => setFrameKey((key) => key + 1)}
              >
                <RefreshCw size={15} />
              </button>
              {onToggleZenMode && (
                <button
                  type="button"
                  className={cn("chat-action-btn", zenMode && "active")}
                  onClick={onToggleZenMode}
                  title={zenMode ? t("zen.exit") : t("zen.enter")}
                  aria-label={zenMode ? t("zen.exit") : t("zen.enter")}
                >
                  <Scan size={15} />
                </button>
              )}
              <button
                type="button"
                className="chat-action-btn"
                disabled={!status.running}
                onClick={onOpenWebUi}
                title={t("openInBrowser")}
                aria-label={t("openInBrowser")}
              >
                <Globe size={15} />
              </button>
            </div>
          </div>
          {status.running && webUiState?.phase === "failed" && (
            <div className="webui-notice" role="status" title={webUiState.error ?? undefined}>
              <AlertTriangle size={15} />
              <div className="webui-notice-text">
                <strong>{t("webUiFailedTitle")}</strong>
                <span>{t("webUiFailedHint")}</span>
              </div>
              <button type="button" className="webui-notice-retry" onClick={onRetryWebUi}>
                <RefreshCw size={13} />
                {t("webUiRetry")}
              </button>
            </div>
          )}
          {status.running
            ? (
              <div className="native-frame-wrap">
                <iframe ref={frameRef} key={frameId} src={frameUrl} title="llama.cpp Web UI" allow="clipboard-read; clipboard-write" onLoad={() => setLoadedFrame(frameId)} />
                <div className={cn("native-frame-veil", loadedFrame === frameId && "ready")} aria-hidden="true" />
              </div>
            )
            : <div className="messages-empty"><Globe size={30} /><p>{t("pgNotRunning")}</p></div>}
        </div>
      </section>
    </div>
  );
});

export default Playground;
