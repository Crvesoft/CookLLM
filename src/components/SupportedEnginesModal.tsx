import { useEffect, useMemo } from "react";
import { Check, Cpu, Download, ExternalLink, FolderOpen, Layers, Plus, Terminal, X } from "lucide-react";
import { useI18n, type MessageKey } from "../i18n";
import { openExternal } from "../tauri";
import type { EngineType, LlamaEngine, OfficialManagedEngineType } from "../types";
import { cn, getEngineTypeDisplay } from "../utils";

export type InstallableOfficialEngineType = OfficialManagedEngineType | "llamacpp";

export interface SupportedEngineSpec {
  type: EngineType;
  name: string;
  format: "GGUF" | "BASALT" | "NINFER";
  formatTone: "gguf" | "basalt" | "ninfer";
  entryBinary: string;
  backends: string[];
  descKey: MessageKey;
  repoUrl?: string;
}

/** CookLLM 当前原生支持的推理引擎目录（按常见度与架构清晰排序） */
export const SUPPORTED_ENGINES: SupportedEngineSpec[] = [
  {
    type: "llamacpp",
    name: "llama.cpp",
    format: "GGUF",
    formatTone: "gguf",
    entryBinary: "llama-server.exe",
    backends: ["CUDA", "Vulkan", "HIP", "CPU"],
    descKey: "llama.supportedDesc.llamacpp",
    repoUrl: "https://github.com/ggml-org/llama.cpp",
  },
  {
    type: "basalt",
    name: "Basalt",
    format: "BASALT",
    formatTone: "basalt",
    entryBinary: "basalt.exe + .venv",
    backends: ["CUDA"],
    descKey: "llama.supportedDesc.basalt",
    repoUrl: "https://github.com/jesdga95/basalt",
  },
  {
    type: "polystrata",
    name: "PolyStrata",
    format: "GGUF",
    formatTone: "gguf",
    entryBinary: "strata-poly.exe + .venv",
    backends: ["CUDA", "AMD HIP"],
    descKey: "llama.supportedDesc.polystrata",
    repoUrl: "https://github.com/simplexai-labs/PolyStrata",
  },
  {
    type: "polystrata_kvmem",
    name: "KVMem PolyStrata",
    format: "GGUF",
    formatTone: "gguf",
    entryBinary: "workers/polystrata/strata-poly.exe",
    backends: ["CUDA", "AMD HIP"],
    descKey: "llama.supportedDesc.polystrata_kvmem",
    repoUrl: "https://github.com/kvmem/kvmem",
  },
  {
    type: "ninfer",
    name: "NInfer",
    format: "NINFER",
    formatTone: "ninfer",
    entryBinary: "ninfer-serve.exe",
    backends: ["CUDA"],
    descKey: "llama.supportedDesc.ninfer",
  },
  {
    type: "ninfer_kvmem",
    name: "NInfer KVMem",
    format: "NINFER",
    formatTone: "ninfer",
    entryBinary: "ninfer-kvmem-server.exe",
    backends: ["CUDA"],
    descKey: "llama.supportedDesc.ninfer_kvmem",
  },
];

interface SupportedEnginesGridProps {
  engines: LlamaEngine[];
  onInstallOfficialEngine?: (engineType: InstallableOfficialEngineType) => void;
  onImportLocal?: () => void;
  onManageEngine?: (engineType: EngineType) => void;
}

/** 可复用的原生支持引擎目录网格（内嵌在引擎中心「获取与支持」Tab 中） */
export function SupportedEnginesGrid({
  engines,
  onInstallOfficialEngine,
  onImportLocal,
  onManageEngine,
}: SupportedEnginesGridProps) {
  const { t } = useI18n();

  const installedInfo = useMemo(() => {
    const map = new Map<EngineType, { count: number; version?: string }>();
    for (const eng of engines) {
      const key = getEngineTypeDisplay(eng.engineType, eng.path).key;
      const cur = map.get(key);
      if (!cur) {
        map.set(key, { count: 1, version: eng.version?.trim() || undefined });
      } else {
        cur.count += 1;
      }
    }
    return map;
  }, [engines]);

  return (
    <div className="supported-engines-grid">
      {SUPPORTED_ENGINES.map((spec) => {
        const info = installedInfo.get(spec.type);
        const count = info?.count ?? 0;
        const canOfficialInstall =
          spec.type === "llamacpp" || spec.type === "basalt" || spec.type === "polystrata";
        const clickableToManage = count > 0 && Boolean(onManageEngine);
        const statusText =
          count > 1
            ? t("llama.supportedConfigured", { count })
            : count === 1
              ? info?.version
                ? `${t("llama.supportedConfiguredOne")} · ${info.version}`
                : t("llama.supportedConfiguredOne")
              : t("llama.supportedNotConfigured");

        return (
          <article
            key={spec.type}
            className={cn(
              "supported-engine-card",
              count > 0 && "installed",
              clickableToManage && "clickable",
            )}
            onClick={clickableToManage ? () => onManageEngine?.(spec.type) : undefined}
            title={clickableToManage ? t("llama.clickToManageEngine") : undefined}
          >
            <div className="supported-engine-card-top">
              <div className="supported-engine-name-row">
                <Cpu size={14} className="supported-engine-icon" />
                <h3>{spec.name}</h3>
                <span className={cn("supported-engine-fmt", spec.formatTone)}>{spec.format}</span>
              </div>
              <span className={cn("supported-engine-status", count > 0 ? "ready" : "unconfigured")}>
                {count > 0 && <Check size={11} />}
                <span>{statusText}</span>
              </span>
            </div>

            <p className="supported-engine-desc">{t(spec.descKey)}</p>

            <div className="supported-engine-meta">
              <div className="supported-engine-meta-row" title={spec.entryBinary}>
                <Terminal size={12} />
                <code>{spec.entryBinary}</code>
              </div>
              <div className="supported-engine-footer-row">
                <div className="supported-engine-backends">
                  {spec.backends.map((b) => (
                    <span key={b} className="supported-engine-backend-pill">{b}</span>
                  ))}
                </div>
                <div className="supported-engine-card-actions">
                  {count === 0 &&
                    (canOfficialInstall && onInstallOfficialEngine ? (
                      <button
                        type="button"
                        className="supported-engine-install-btn"
                        onClick={(e) => {
                          e.stopPropagation();
                          onInstallOfficialEngine(spec.type as InstallableOfficialEngineType);
                        }}
                      >
                        <Download size={11} />
                        <span>{t("llama.officialInstallBtn")}</span>
                      </button>
                    ) : onImportLocal ? (
                      <button
                        type="button"
                        className="supported-engine-link-btn"
                        onClick={(e) => {
                          e.stopPropagation();
                          onImportLocal();
                        }}
                      >
                        <FolderOpen size={11} />
                        <span>{t("llama.importLocalBtn")}</span>
                      </button>
                    ) : null)}
                  {spec.repoUrl && (
                    <button
                      type="button"
                      className="supported-engine-link-btn"
                      onClick={(e) => {
                        e.stopPropagation();
                        void openExternal(spec.repoUrl!);
                      }}
                      title={spec.repoUrl}
                    >
                      <span>GitHub</span>
                      <ExternalLink size={11} />
                    </button>
                  )}
                </div>
              </div>
            </div>
          </article>
        );
      })}
    </div>
  );
}

interface SupportedEnginesModalProps {
  open: boolean;
  engines: LlamaEngine[];
  onClose: () => void;
  onAddBranch?: () => void;
  onInstallOfficialEngine?: (engineType: InstallableOfficialEngineType) => void;
}

export default function SupportedEnginesModal({
  open,
  engines,
  onClose,
  onAddBranch,
  onInstallOfficialEngine,
}: SupportedEnginesModalProps) {
  const { t } = useI18n();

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

  return (
    <div
      className="modal-backdrop engine-hub-backdrop supported-engines-backdrop"
      onMouseDown={(e) => {
        e.stopPropagation();
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="engine-hub-modal supported-engines-modal" role="dialog" aria-modal="true" aria-label={t("llama.supportedTitle")}>
        <header className="engine-hub-header supported-engines-header">
          <div className="engine-hub-title-icon">
            <Layers size={17} />
          </div>
          <div className="engine-hub-header-copy">
            <h2>{t("llama.supportedTitle")}</h2>
            <p className="supported-engines-subtitle">{t("llama.supportedSubtitle", { count: SUPPORTED_ENGINES.length })}</p>
          </div>
          <div className="engine-hub-header-actions">
            <button
              type="button"
              className="engine-hub-icon-button"
              aria-label={t("ariaClose")}
              title={t("ariaClose")}
              onClick={onClose}
            >
              <X size={16} />
            </button>
          </div>
        </header>

        <div className="supported-engines-body">
          <SupportedEnginesGrid
            engines={engines}
            onInstallOfficialEngine={
              onInstallOfficialEngine
                ? (engineType) => {
                    onClose();
                    onInstallOfficialEngine(engineType);
                  }
                : undefined
            }
            onImportLocal={
              onAddBranch
                ? () => {
                    onClose();
                    onAddBranch();
                  }
                : undefined
            }
          />
        </div>

        <footer className="supported-engines-footer">
          <span className="supported-engines-tip">{t("llama.supportedFooterTip")}</span>
          <div className="supported-engines-footer-actions">
            {onAddBranch && (
              <button
                type="button"
                className="engine-hub-action-btn supported-engines-add-btn"
                onClick={() => {
                  onClose();
                  onAddBranch();
                }}
              >
                <Plus size={13} />
                <span>{t("llama.addBranch")}</span>
              </button>
            )}
            <button type="button" className="engine-hub-save-btn" onClick={onClose}>
              <span>{t("close")}</span>
            </button>
          </div>
        </footer>
      </div>
    </div>
  );
}
