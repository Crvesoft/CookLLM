import { Check, Gauge } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { useI18n } from "../i18n";
import type { AppConfig } from "../types";
import ConfirmModal from "./ConfirmModal";

interface Props {
  config: AppConfig;
  onPersist: (config: AppConfig, message?: string) => Promise<void>;
  /** 存在进行中 / 暂停 / 失败的下载任务时，切到单线程前二次确认 */
  hasUnfinishedTasks?: boolean;
}

const THREAD_OPTIONS: Array<number | undefined> = [undefined, 1, 2, 4, 8];

/** 下载管理工具栏的线程数入口：纯图标按钮，当前值显示在原生 title 与展开菜单中 */
export default function DownloadThreadsMenu({ config, onPersist, hasUnfinishedTasks }: Props) {
  const { t } = useI18n();
  const [open, setOpen] = useState(false);
  const [confirmSingle, setConfirmSingle] = useState(false);
  const activeItemRef = useRef<HTMLButtonElement>(null);

  const raw = config.downloadThreads;
  const value = typeof raw === "number" && raw > 0 ? Math.min(raw, 8) : undefined;
  const label = value === undefined
    ? t("net.downloadThreadsAuto")
    : value === 1
      ? t("net.downloadThreadsSingle")
      : t("net.downloadThreadsCount", { count: value });

  useEffect(() => {
    if (!open) return;
    activeItemRef.current?.focus();
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") setOpen(false);
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open]);

  const persistedValue = (next: number | undefined) => {
    void onPersist({ ...config, downloadThreads: next }, t("net.threadsSaved"));
  };

  const choose = (next: number | undefined) => {
    setOpen(false);
    if (next === 1 && value !== 1 && hasUnfinishedTasks) {
      setConfirmSingle(true);
      return;
    }
    persistedValue(next);
  };

  return (
    <div className="download-threads-wrap">
      <button
        type="button"
        className="ghost-icon hf-icon-button"
        title={`${t("net.downloadThreads")}：${label}`}
        aria-label={`${t("net.downloadThreads")}：${label}`}
        aria-haspopup="menu"
        aria-expanded={open}
        onClick={() => setOpen((previous) => !previous)}
      >
        <Gauge size={16} />
      </button>
      {open && <div className="menu-backdrop" onClick={() => setOpen(false)} />}
      {open && (
        <div className="context-menu download-threads-menu" role="menu" aria-label={t("net.downloadThreads")}>
          {THREAD_OPTIONS.map((option) => {
            const selected = option === value;
            return (
              <button
                key={String(option)}
                ref={selected ? activeItemRef : undefined}
                type="button"
                role="menuitemradio"
                aria-checked={selected}
                className="download-threads-option"
                onClick={() => choose(option)}
              >
                <span>{option === undefined ? t("net.downloadThreadsAuto") : option === 1 ? t("net.downloadThreadsSingle") : t("net.downloadThreadsCount", { count: option })}</span>
                {selected && <Check size={14} className="download-threads-check" />}
              </button>
            );
          })}
        </div>
      )}
      {confirmSingle && (
        <ConfirmModal
          title={t("net.downloadThreadsSingleConfirmTitle")}
          description={t("net.downloadThreadsSingleConfirmDesc")}
          confirmLabel={t("net.downloadThreadsSingleConfirmOk")}
          onConfirm={() => {
            setConfirmSingle(false);
            persistedValue(1);
          }}
          onClose={() => setConfirmSingle(false)}
        />
      )}
    </div>
  );
}
