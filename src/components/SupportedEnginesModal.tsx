import { useEffect, useMemo } from "react";
import { Check, Cpu, ExternalLink, Layers, Plus, Terminal, X } from "lucide-react";
import { useI18n, type MessageKey } from "../i18n";
import { openExternal } from "../tauri";
import type { EngineType, LlamaEngine } from "../types";
import { cn, getEngineTypeDisplay } from "../utils";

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

interface SupportedEnginesModalProps {
  open: boolean;
  engines: LlamaEngine[];
  onClose: () => void;
  onAddBranch?: () => void;
}

export default function SupportedEnginesModal({
  open,
  engines,
  onClose,
  onAddBranch,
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

  const installedCounts = useMemo(() => {
    const map = new Map<EngineType, number>();
    for (const eng of engines) {
      const key = getEngineTypeDisplay(eng.engineType, eng.path).key;
      map.set(key, (map.get(key) ?? 0) + 1);
    }
    return map;
  }, [engines]);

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
          <div className="supported-engines-grid">
            {SUPPORTED_ENGINES.map((spec) => {
              const count = installedCounts.get(spec.type) ?? 0;
              return (
                <article key={spec.type} className={cn("supported-engine-card", count > 0 && "installed")}>
                  <div className="supported-engine-card-top">
                    <div className="supported-engine-name-row">
                      <Cpu size={14} className="supported-engine-icon" />
                      <h3>{spec.name}</h3>
                      <span className={cn("supported-engine-fmt", spec.formatTone)}>{spec.format}</span>
                    </div>
                    <span className={cn("supported-engine-status", count > 0 ? "ready" : "unconfigured")}>
                      {count > 0 && <Check size={11} />}
                      <span>
                        {count > 0
                          ? t("llama.supportedConfigured", { count })
                          : t("llama.supportedNotConfigured")}
                      </span>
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
                      {spec.repoUrl && (
                        <button
                          type="button"
                          className="supported-engine-link-btn"
                          onClick={() => void openExternal(spec.repoUrl!)}
                          title={spec.repoUrl}
                        >
                          <span>GitHub</span>
                          <ExternalLink size={11} />
                        </button>
                      )}
                    </div>
                  </div>
                </article>
              );
            })}
          </div>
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
