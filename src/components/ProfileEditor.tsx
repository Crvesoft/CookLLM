import { Check, Copy, Cpu, Eye, EyeOff, File as FileIcon, FolderOpen, HelpCircle, KeyRound, Save, SlidersHorizontal, Star, X, Zap } from "lucide-react";
import { useI18n } from "../i18n";
import { useRef, useState, type ChangeEvent, type MouseEvent as ReactMouseEvent, type ReactNode } from "react";
import { pickDirectory, pickFiles } from "../tauri";
import type { LlamaEngine, ModelAsset, Profile } from "../types";
import { fileName, cn, copyTextToClipboard, detectEngineType } from "../utils";

const CACHE_TYPES = ["f32", "f16", "q8_0", "q4_0"];
const LOAD_MODES = ["auto", "none", "mmap", "mlock", "mmap+mlock", "dio"];
/** 旧版下拉曾提供的值：direct 对应新版 dio，ragged/row 从未被 llama.cpp 支持 */
const LEGACY_LOAD_MODES: Record<string, string> = { direct: "dio", ragged: "auto", row: "auto" };
const normalizeLoadMode = (mode?: string) => {
  const value = (mode ?? "").trim().toLowerCase();
  const mapped = LEGACY_LOAD_MODES[value] ?? value;
  return LOAD_MODES.includes(mapped) ? mapped : "auto";
};
const REASONING_MODES = ["off", "auto", "on"];
const REASONING_EFFORTS = ["auto", "low", "medium", "high", "xhigh"];

const NINFER_KV_DTYPES = [
  "bf16",
  "int8",
  "fp8",
  "rk8v4",
  "rk4v4",
  "rk4v4-e8",
  "rk2v4-e8",
  "nvfp4",
  "k8v4",
];
const POLYSTRATA_KV_TYPES = ["f16", "q8_0", "q4_0", "nvfp4", "fp8", "int8", "int8k"];
const POLYSTRATA_DRAFT_VOCABS = ["auto", "cjk", "en", "latin", "fr", "cyrillic", "arabic"] as const;
const POLYSTRATA_KVMEM_KV_TYPES = ["f16", "q8_0", "fp8", "int8", "int8k"];
const POLYSTRATA_KVMEM_REASONING_EFFORTS = ["auto", "minimal", "low", "medium", "high", "xhigh", "max"];
const NINFER_CUDA_POLICIES = ["default", "mixed", "strict"];
const NINFER_REASONING_EFFORTS = ["high", "xhigh", "medium", "low", "minimal", "none"];
const BASALT_KV_TYPES = ["int8", "fp16", "fp8", "k8v5", "k8v4", "q4_0", "nvfp4"];
/** Muse Glimmer 1.5 官方支持的 --kv 取值（基座默认 fp16，推荐 int8 / fp8 / nvfp4；不接受 k8v4/k8v5/q4_0） */
const MUSE_BASALT_KV_TYPES = ["int8", "fp16", "fp8", "nvfp4"];
const BASALT_REASONING_EFFORTS = ["auto", "none", "low", "medium", "high", "xhigh", "max"];
/** Basalt v0.8.0+ 已在 Qwen4-35B-A3B 与 Flash-Next 上移除 --kv q4_0，统一改用等价的 nvfp4 */
function isBasaltQ4RemovedModel(model?: ModelAsset | null): boolean {
  const hint = `${model?.architecture ?? ""} ${model?.name ?? ""} ${model?.path ?? ""}`.toLowerCase();
  return (
    hint.includes("qwen4")
    || hint.includes("flash-next")
    || hint.includes("flash_next")
    || hint.includes("qwen3.8-flash")
    || hint.includes("qwen38")
  );
}
function isBasaltMuseModel(model?: ModelAsset | null): boolean {
  const arch = (model?.architecture ?? "").toLowerCase();
  const file = (model?.path ?? "").toLowerCase();
  return arch.includes("muse") || file.includes("muse-glimmer") || file.includes("muse_glimmer") || file.includes("museglimmer");
}
function normalizeBasaltKvType(raw: string | undefined, model?: ModelAsset | null): string {
  const lower = (raw || "int8").trim().toLowerCase();
  if (isBasaltMuseModel(model)) {
    if (lower === "q4_0") return "nvfp4";
    if (lower === "k8v4" || lower === "k8v5") return "int8";
    return MUSE_BASALT_KV_TYPES.includes(lower) ? lower : "int8";
  }
  const mapped = lower === "q4_0" && isBasaltQ4RemovedModel(model) ? "nvfp4" : lower;
  return BASALT_KV_TYPES.includes(mapped) ? mapped : "int8";
}

type ToggleBoxProps = {
  checked: boolean;
  onChange: (next: boolean) => void;
  disabled?: boolean;
  activeLabel?: string;
  inactiveLabel?: string;
  icon?: ReactNode;
};

function ToggleBox({
  checked,
  onChange,
  disabled,
  activeLabel,
  inactiveLabel,
  icon,
}: ToggleBoxProps) {
  return (
    <button
      type="button"
      className={cn("toggle-row field-toggle-box", checked && "enabled", disabled && "disabled")}
      aria-pressed={checked}
      disabled={disabled}
      onClick={() => !disabled && onChange(!checked)}
    >
      <span className="field-toggle-label">
        {icon}
        {checked ? (activeLabel || "已开启") : (inactiveLabel || "已关闭")}
      </span>
      <i><b /></i>
    </button>
  );
}

type PickerGroupProps = {
  value?: string;
  placeholder: string;
  browseLabel: string;
  replaceLabel: string;
  clearLabel: string;
  onPick: () => Promise<void> | void;
  onClear: () => void;
  disabled?: boolean;
};

/** 固定单行文件输入组：[状态点/图标 + 文本] [📁 浏览|替换] [✕ 清除]，挂载前后高度恒定 */
function PickerGroup({ value = "", placeholder, browseLabel, replaceLabel, clearLabel, onPick, onClear, disabled }: PickerGroupProps) {
  const hasValue = Boolean(value.trim());
  const opening = useRef(false);
  const handlePick = (event?: ReactMouseEvent<HTMLElement>) => {
    if (event) {
      event.preventDefault();
      event.stopPropagation();
    }
    if (disabled || opening.current) return;
    opening.current = true;
    Promise.resolve(onPick()).finally(() => { opening.current = false; });
  };
  return (
    <div className={cn("picker-shell", hasValue && "has-value", disabled && "disabled")} title={hasValue ? value : placeholder}>
      <div className="picker-slot" onClick={disabled ? undefined : handlePick}>
        {hasValue ? <i className="picker-ready-dot" /> : <FolderOpen className="picker-idle" size={15} />}
        <input readOnly disabled={disabled} value={hasValue ? fileName(value) : ""} placeholder={hasValue ? "" : placeholder} />
      </div>
      {!disabled && (
        <div className="picker-actions">
          <button type="button" className="picker-icon-btn" onClick={handlePick} title={hasValue ? replaceLabel : browseLabel} aria-label={hasValue ? replaceLabel : browseLabel}><FolderOpen size={15} /></button>
          {hasValue && <button type="button" className="picker-icon-btn" onClick={onClear} title={clearLabel} aria-label={clearLabel}><X size={15} /></button>}
        </div>
      )}
    </div>
  );
}

export default function ProfileEditor({
  model,
  profile,
  defaultProfileId,
  engines = [],
  activeEngineId,
  onClose,
  onSave,
}: {
  model?: ModelAsset;
  profile: Profile;
  defaultProfileId?: string;
  engines?: LlamaEngine[];
  activeEngineId?: string;
  onClose: () => void;
  onSave: (profile: Profile, isDefault: boolean) => void;
}) {
  const { t } = useI18n();
  const [draft, setDraft] = useState(() => ({
    ...profile,
    loadMode: normalizeLoadMode(profile.loadMode),
    visionResidency: profile.visionCpu ? "cpu" : profile.visionResidency,
  }));
  const [isDefault, setIsDefault] = useState(profile.id === defaultProfileId);
  const [visionError, setVisionError] = useState<string | null>(null);
  const [mtpDraftError, setMtpDraftError] = useState<string | null>(null);
  const [showApiKey, setShowApiKey] = useState(false);
  const [copiedApiKey, setCopiedApiKey] = useState(false);
  const [apiKeyEnabled, setApiKeyEnabled] = useState(() => Boolean(profile.apiKey?.trim()));

  const generateRandomApiKey = () => {
    // 使用 CSPRNG 生成 96-bit 密钥，避免 Math.random 的可预测性
    const bytes = new Uint8Array(12);
    crypto.getRandomValues(bytes);
    const randomHex = Array.from(bytes, (byte) => byte.toString(16).padStart(2, "0")).join("");
    update("apiKey", `sk-cookllm-${randomHex}`);
    setShowApiKey(true);
  };

  const toggleApiKey = (next: boolean) => {
    setApiKeyEnabled(next);
    if (!next) {
      update("apiKey", undefined);
      setShowApiKey(false);
      return;
    }
    if (!draft.apiKey?.trim()) generateRandomApiKey();
  };

  const selectedEngine = draft.engineId ? engines.find((e) => e.id === draft.engineId) : undefined;
  const activeEngine = engines.find((e) => e.id === activeEngineId) || engines[0];
  const targetEngine = selectedEngine || activeEngine;

  const engineType =
    targetEngine?.engineType ||
    detectEngineType(targetEngine?.path) ||
    (model?.path?.toLowerCase().endsWith(".basalt")
      ? "basalt"
      : model?.path?.toLowerCase().endsWith(".ninfer")
        ? "ninfer"
        : "llamacpp");
  const isBasalt = engineType === "basalt" || Boolean(model?.path?.toLowerCase().endsWith(".basalt"));
  const isMuseBasalt = isBasalt && isBasaltMuseModel(model);
  const isPolystrataKvmem = !isBasalt && engineType === "polystrata_kvmem";
  const isPolystrata = !isBasalt && (engineType === "polystrata" || isPolystrataKvmem);
  const isPolyHip = isPolystrata && String(targetEngine?.backend ?? "").toLowerCase() === "hip";
  const isNinfer = !isBasalt && !isPolystrata && (engineType === "ninfer" || engineType === "ninfer_kvmem" || Boolean(model?.path?.toLowerCase().endsWith(".ninfer")));
  const isNinferKvmem = !isBasalt && !isPolystrata && (engineType === "ninfer_kvmem" || (isNinfer && Boolean(targetEngine?.path?.toLowerCase().includes("kvmem"))));

  const activeEngineName = activeEngine?.name;

  const update = <K extends keyof Profile>(key: K, value: Profile[K]) => setDraft((current) => ({ ...current, [key]: value }));
  const number = (key: keyof Profile) => (event: ChangeEvent<HTMLInputElement>) => update(key, Number(event.target.value) as never);
  const select = (key: keyof Profile) => (event: ChangeEvent<HTMLSelectElement>) => update(key, event.target.value as never);
  const specMode: "none" | "mtp" | "dmtp" | "dflash" | "draft" = draft.specType ?? (
    draft.mtp ? "mtp" : draft.mtpDraftPath !== undefined && draft.mtpDraftPath !== null ? "draft" : "none"
  );
  const ninferSpecHint =
    !(draft.specMtp ?? true) ? "--spec"
      : draft.ninferSpecType === "dflash2" ? "--spec dflash2"
        : draft.ninferSpecType === "dflash" ? "--spec dflash"
          : "--spec mtp";

  const changeSpecMode = (next: "none" | "mtp" | "dmtp" | "dflash" | "draft") => {
    setMtpDraftError(null);
    if (next === "none") {
      setDraft((cur) => ({ ...cur, specType: "none", mtp: false, mtpDraftPath: undefined }));
    } else if (next === "mtp") {
      setDraft((cur) => ({
        ...cur,
        specType: "mtp",
        mtp: true,
        mtpDraftPath: undefined,
        ...(isPolystrataKvmem ? { draftTokens: Math.min(3, Math.max(1, cur.draftTokens ?? 3)) } : {}),
      }));
    } else if (next === "dmtp") {
      setDraft((cur) => ({
        ...cur,
        specType: "dmtp",
        mtp: false,
        mtpDraftPath: undefined,
        dmtpDir: cur.dmtpDir?.trim() || "auto",
        dmtpWeights: cur.dmtpWeights || "auto",
        ...(isPolystrataKvmem
          ? { draftTokens: cur.draftTokens && cur.draftTokens >= 1 && cur.draftTokens <= 7 ? cur.draftTokens : 7 }
          : { draftTokens: cur.draftTokens && cur.draftTokens >= 1 && cur.draftTokens <= 32 ? cur.draftTokens : 8 }),
      }));
    } else if (next === "dflash") {
      setDraft((cur) => ({
        ...cur,
        specType: "dflash",
        mtp: false,
        mtpDraftPath: cur.mtpDraftPath ?? "",
        specDraftNMax: cur.specDraftNMax && cur.specDraftNMax > 0 ? cur.specDraftNMax : 4,
      }));
    } else {
      setDraft((cur) => ({
        ...cur,
        specType: "draft",
        mtp: false,
        mtpDraftPath: cur.mtpDraftPath ?? "",
        specDraftNMax: cur.specDraftNMax && cur.specDraftNMax > 0 ? cur.specDraftNMax : 3,
        ...(isPolystrataKvmem ? { draftTokens: Math.min(3, Math.max(1, cur.draftTokens ?? 3)) } : {}),
      }));
    }
  };

  const pickDmtpDirectory = async () => {
    setMtpDraftError(null);
    try {
      const dir = await pickDirectory();
      if (dir) update("dmtpDir", dir);
    } catch (error) {
      setMtpDraftError(error instanceof Error ? error.message : String(error));
    }
  };

  const pickDflashDirectory = async () => {
    setMtpDraftError(null);
    try {
      const dir = await pickDirectory();
      if (dir) update("mtpDraftPath", dir);
    } catch (error) {
      setMtpDraftError(error instanceof Error ? error.message : String(error));
    }
  };

  const attachDflashFile = async () => {
    try {
      const picked = await pickFiles(["safetensors", "gguf"]);
      const file = picked[0];
      if (!file) return;
      update("mtpDraftPath", file.path);
      setMtpDraftError(null);
    } catch (error) {
      setMtpDraftError(t("mtpDraft.failed", { error: error instanceof Error ? error.message : String(error) }));
    }
  };

  const toggleVision = (next: boolean) => {
    setDraft((cur) => {
      const nextDraft = { ...cur, vision: next };
      if (!next) {
        nextDraft.visionCpu = false;
        if (nextDraft.visionResidency === "cpu") {
          nextDraft.visionResidency = "resident";
        }
      }
      return nextDraft;
    });
  };

  const toggleVisionCpu = (next: boolean) => {
    setDraft((cur) => {
      const nextDraft = { ...cur, visionCpu: next };
      if (next) {
        nextDraft.vision = true;
        nextDraft.visionResidency = "cpu";
        if (nextDraft.visionMaxMerged === undefined || nextDraft.visionMaxMerged === 16384) {
          nextDraft.visionMaxMerged = 256;
        }
      } else {
        if (nextDraft.visionResidency === "cpu") {
          nextDraft.visionResidency = "resident";
        }
        if (nextDraft.visionMaxMerged === 256) {
          nextDraft.visionMaxMerged = 16384;
        }
      }
      return nextDraft;
    });
  };

  const onVisionResidencyChange = (val: string) => {
    setDraft((cur) => {
      const isCpu = val === "cpu";
      const nextDraft = { ...cur, visionResidency: val };
      if (isCpu) {
        nextDraft.visionCpu = true;
        nextDraft.vision = true;
        if (nextDraft.visionMaxMerged === undefined || nextDraft.visionMaxMerged === 16384) {
          nextDraft.visionMaxMerged = 256;
        }
      } else {
        nextDraft.visionCpu = false;
        if (nextDraft.visionMaxMerged === 256) {
          nextDraft.visionMaxMerged = 16384;
        }
      }
      return nextDraft;
    });
  };


  const attachMmproj = async () => {
    setVisionError(null);
    try {
      const picked = await pickFiles(["gguf"]);
      const file = picked[0];
      if (!file) return;
      if (isPolystrata) {
        setDraft((cur) => {
          const hasPlacement = Boolean(cur.visionResidency || cur.noMmprojOffload || cur.visionCpu);
          const defaultResidency = isPolyHip ? (isPolystrataKvmem ? "cpu" : "resident") : "overlay";
          return {
            ...cur,
            mmprojPath: file.path,
            ...(hasPlacement
              ? {}
              : {
                visionResidency: defaultResidency,
                noMmprojOffload: defaultResidency === "cpu",
                visionCpu: defaultResidency === "cpu",
              }),
          };
        });
      } else {
        update("mmprojPath", file.path);
      }
    } catch (error) {
      setVisionError(t("mmproj.failed", { error: error instanceof Error ? error.message : String(error) }));
    }
  };

  const attachMtpDraft = async () => {
    try {
      const picked = await pickFiles(["gguf"]);
      const file = picked[0];
      if (!file) return;
      update("mtpDraftPath", file.path);
      setMtpDraftError(null);
    } catch (error) {
      setMtpDraftError(t("mtpDraft.failed", { error: error instanceof Error ? error.message : String(error) }));
    }
  };

  return (
    <div className="modal-backdrop" onMouseDown={(event) => event.target === event.currentTarget && onClose()}>
      <section className="profile-editor">
        <header>
          <div className="profile-header-title-group">
            <div className={cn("editor-icon", isBasalt ? "basalt" : isNinfer ? "ninfer" : "gguf")}>
              <SlidersHorizontal size={19} />
            </div>
            <div className="profile-header-title-text">
              <div className="profile-header-tag-line">
                <span>RUNTIME PROFILE</span>
                <span className={cn("hf-format-pill", isBasalt ? "basalt" : isNinfer ? "ninfer" : "gguf")}>
                  {isBasalt ? "BASALT" : isNinfer ? "NINFER" : "GGUF"}
                </span>
              </div>
              <h2 title={`${t("editorTitle")}${model ? ` · ${fileName(model.path)}` : ""}`}>
                {t("editorTitle")}{model ? ` · ${fileName(model.path)}` : ""}
              </h2>
            </div>
          </div>
          <div className="profile-header-actions">
            <button
              type="button"
              className={cn("ghost-icon", "header-favorite-btn", isDefault && "active")}
              onClick={() => setIsDefault(!isDefault)}
              title={isDefault ? t("f.defaultPresetBadge") : t("f.setAsDefault")}
              aria-label={isDefault ? t("f.defaultPresetBadge") : t("f.setAsDefault")}
            >
              <Star size={17} fill={isDefault ? "currentColor" : "none"} />
            </button>
            <button className="ghost-icon" onClick={onClose} title={t("close") || "关闭"}><X size={19} /></button>
          </div>
        </header>
        <div className="editor-body">
          <div className="form-section">
            <div className="form-section-title"><span>01</span><div><h3>{t("ed.s1Title")}</h3><p>{t("ed.s1Desc")}</p></div></div>
            <div className="form-grid profile-info-grid">
              {/* 第一行：预设名称、监听地址、监听端口（各占 2 列，共 6 列，均分） */}
              <Field label={t("f.name")} hint={t("f.nameHint")} colSpan={2}>
                <input
                  value={draft.name}
                  onChange={(e) => update("name", e.target.value)}
                  placeholder={t("f.name")}
                />
              </Field>
              <Field label={t("f.host")} hint="--host" colSpan={2}>
                <input value={draft.host} onChange={(e) => update("host", e.target.value)} />
              </Field>
              <Field label={t("f.port")} hint="--port" colSpan={2}>
                <input type="number" value={draft.port} onChange={number("port")} />
              </Field>

              {/* 第二行：API Key 开关、说明、推理引擎（各占 2 列） */}
              <Field label={t("f.apiKey")} hint="--api-key" colSpan={2}>
                <ToggleBox
                  icon={<KeyRound size={14} />}
                  checked={apiKeyEnabled}
                  onChange={toggleApiKey}
                  activeLabel={t("f.toggleEnabled")}
                  inactiveLabel={t("f.toggleDisabled")}
                />
              </Field>
              <Field label={t("f.description")} hint={t("f.descriptionHint")} colSpan={2}>
                <input value={draft.description} onChange={(e) => update("description", e.target.value)} />
              </Field>
              <Field
                label={(isNinfer || isBasalt) ? (t("ed.runtimeEngineLabel") || "推理引擎") : t("llama.presetEngineLabel")}
                hint={t("f.engineHint")}
                colSpan={2}
              >
                <select
                  value={draft.engineId || ""}
                  onChange={(e) => update("engineId", e.target.value || undefined)}
                >
                  <optgroup label={t("llama.optgroupInherit")}>
                    <option value="">
                      {t("llama.followGlobalWithActive", { name: activeEngineName || "llama.cpp" })}
                    </option>
                  </optgroup>
                  <optgroup label={t("llama.optgroupFixed")}>
                    {engines.map((eng) => (
                      <option key={eng.id} value={eng.id}>
                        {eng.name}
                      </option>
                    ))}
                  </optgroup>
                  {draft.engineId && !engines.some((e) => e.id === draft.engineId) && (
                    <option value={draft.engineId} disabled>
                      {t("profile.engineMissing")} (ID: {draft.engineId})
                    </option>
                  )}
                </select>
              </Field>

              {/* API Key 开启后密钥内容独占下方整行 */}
              {apiKeyEnabled && (
                <Field label={t("f.apiKeyContent")} hint="--api-key" colSpan={6}>
                  <div className="api-key-input-wrap">
                    <input
                      type={showApiKey ? "text" : "password"}
                      value={draft.apiKey || ""}
                      onChange={(e) => update("apiKey", e.target.value ? e.target.value.trim() : undefined)}
                      placeholder={t("f.apiKeyPlaceholder")}
                    />
                    <div className="api-key-actions">
                      <button
                        type="button"
                        className="ghost-icon compact"
                        onClick={() => setShowApiKey(!showApiKey)}
                        title={showApiKey ? t("hide") : t("show")}
                      >
                        {showApiKey ? <EyeOff size={15} /> : <Eye size={15} />}
                      </button>
                      <button
                        type="button"
                        className="ghost-icon compact"
                        onClick={generateRandomApiKey}
                        title={t("f.generateApiKey")}
                      >
                        <KeyRound size={15} />
                      </button>
                      {draft.apiKey && (
                        <button
                          type="button"
                          className="ghost-icon compact"
                          onClick={async () => {
                            await copyTextToClipboard(draft.apiKey || "");
                            setCopiedApiKey(true);
                            setTimeout(() => setCopiedApiKey(false), 2000);
                          }}
                          title={t("copy")}
                        >
                          {copiedApiKey ? <Check size={14} className="copied" /> : <Copy size={14} />}
                        </button>
                      )}
                    </div>
                  </div>
                </Field>
              )}
            </div>
          </div>
          <div className="form-section">
            <div className="form-section-title">
              <span>02</span>
              <div>
                <h3>{t("ed.s2Title")}</h3>
                <p>{isBasalt ? t("ed.s2DescBasalt") : isNinfer ? t("ed.s2DescNinfer") : t("ed.s2Desc")}</p>
              </div>
            </div>
            {isBasalt ? (
              <div className="form-grid four">
                <Field label={t("f.contextLength")} hint="--max-context">
                  <input type="number" min="1024" step="1024" value={draft.contextSize} onChange={number("contextSize")} />
                </Field>
                <Field label={t("f.basaltMaxRunning")} hint="--max-running">
                  <input type="number" min="1" max="64" step="1" value={draft.parallel} onChange={number("parallel")} />
                </Field>
                <Field label={t("f.deviceIndex")} hint="--gpu">
                  <input type="number" min="0" step="1" value={draft.deviceIndex ?? 0} onChange={number("deviceIndex")} />
                </Field>
                <Field label={t("f.basaltFitMaxTokens")} hint="--fit-max-tokens">
                  <ToggleBox
                    checked={draft.basaltFitMaxTokens ?? true}
                    onChange={(next) => update("basaltFitMaxTokens", next)}
                    activeLabel={t("f.toggleEnabled")}
                    inactiveLabel={t("f.toggleDisabled")}
                  />
                </Field>
              </div>
            ) : isPolystrata ? (
              <div className="form-grid three">
                <Field label={t("f.contextLength")} hint={isPolystrataKvmem ? "--context" : "--max-context"}>
                  <input type="number" min="512" step="512" value={draft.contextSize} onChange={number("contextSize")} />
                </Field>
                <Field label={t("f.parallelSlots")} hint={isPolystrataKvmem ? "--concurrency" : "--parallel"}>
                  <input type="number" min="1" max="8" value={draft.parallel} onChange={number("parallel")} />
                </Field>
                <Field label={t("f.prefillChunk")} hint={isPolystrataKvmem ? "--prefill" : "--prompt-batch"}>
                  <input type="number" min="64" step="64" value={draft.prefillChunk ?? 512} onChange={number("prefillChunk")} />
                </Field>
                <Field label={t("f.deviceIndex")} hint="--gpu">
                  <input type="number" min="0" step="1" value={draft.deviceIndex ?? 0} onChange={number("deviceIndex")} />
                </Field>
                {isPolystrataKvmem ? (
                  <>
                    <Field label={t("f.defaultMaxTokens")} hint="--max-tokens">
                      <input
                        type="number"
                        min="0"
                        step="256"
                        value={typeof draft.defaultMaxTokens === "number" && draft.defaultMaxTokens >= 0 ? draft.defaultMaxTokens : 0}
                        placeholder="0"
                        onChange={number("defaultMaxTokens")}
                      />
                    </Field>
                    <Field label={t("f.cpuThreads")} hint="--threads">
                      <input type="number" min="1" value={draft.threads} onChange={number("threads")} />
                    </Field>
                  </>
                ) : (
                  <Field label={t("f.cpuThreads")} hint="--threads">
                    <input type="number" min="1" value={draft.threads} onChange={number("threads")} />
                  </Field>
                )}
              </div>
            ) : isNinfer ? (
              <div className="section-grid-stack">
                <div className="form-grid four">
                  <Field label={t("f.contextLength")} hint="--max-context">
                    <input type="number" min="512" step="512" value={draft.contextSize} onChange={number("contextSize")} />
                  </Field>
                  <Field label={t("f.parallelSlots")} hint="--parallel">
                    <input type="number" min="1" max="8" value={draft.parallel} onChange={number("parallel")} />
                  </Field>
                  <Field label={t("f.prefillChunk")} hint="--prefill-chunk">
                    <input type="number" min="128" step="128" value={draft.prefillChunk ?? 512} onChange={number("prefillChunk")} />
                  </Field>
                  <Field label={t("f.fastPrefillKernel")} hint="--fast-prefill-kernel">
                    <ToggleBox
                      checked={Boolean(draft.fastPrefillKernel)}
                      onChange={(next) => update("fastPrefillKernel", next)}
                      activeLabel={t("f.toggleEnabled")}
                      inactiveLabel={t("f.toggleDisabled")}
                    />
                  </Field>
                </div>
                <div className="form-grid three">
                  <Field label={t("f.deviceIndex")} hint="--device">
                    <input type="number" min="0" step="1" value={draft.deviceIndex ?? 0} onChange={number("deviceIndex")} />
                  </Field>
                  {!isNinferKvmem ? (
                    <Field label={t("f.cudaMemoryPolicy")} hint="--cuda-memory-policy">
                      <select value={draft.cudaMemoryPolicy || "default"} onChange={select("cudaMemoryPolicy")}>
                        {NINFER_CUDA_POLICIES.map((v) => <option key={v} value={v}>{v}</option>)}
                      </select>
                    </Field>
                  ) : (
                    <Field label={t("f.cudaMemoryPolicy")} hint="KVMem 专属托管">
                      <input type="text" value="KVMem 独占托管 (自动)" disabled readOnly style={{ opacity: 0.75, cursor: "not-allowed" }} />
                    </Field>
                  )}
                  <Field label={t("f.cudaGraph")} hint="--cuda-graph-allowance-mib">
                    <input
                      type="number"
                      min="0"
                      step="8"
                      value={draft.cudaGraphAllowanceMib ?? ""}
                      placeholder="72"
                      onChange={(e) => {
                        const val = e.target.value.trim();
                        if (val === "") { update("cudaGraphAllowanceMib", undefined); return; }
                        const num = Number(val);
                        if (Number.isFinite(num)) update("cudaGraphAllowanceMib", Math.max(0, Math.trunc(num)));
                      }}
                    />
                  </Field>
                </div>
              </div>
            ) : (
              <div className="form-grid three">
                <Field label={t("f.gpuLayers")} hint="-ngl"><input type="number" min="0" value={draft.gpuLayers} onChange={number("gpuLayers")} /></Field>
                <Field label={t("f.contextLength")} hint="-c"><input type="number" min="512" step="512" value={draft.contextSize} onChange={number("contextSize")} /></Field>
                <Field label={t("f.cpuThreads")} hint="-t"><input type="number" min="1" value={draft.threads} onChange={number("threads")} /></Field>
                <Field label={t("f.parallelSlots")} hint="-np"><input type="number" min="1" value={draft.parallel} onChange={number("parallel")} /></Field>
                <Field label="Batch Size" hint="-b"><input type="number" min="32" step="32" value={draft.batchSize} onChange={number("batchSize")} /></Field>
                <Field label="Ubatch Size" hint="-ub"><input type="number" min="32" step="32" value={draft.ubatchSize} onChange={number("ubatchSize")} /></Field>
              </div>
            )}
          </div>
          <div className="form-section">
            <div className="form-section-title">
              <span>03</span>
              <div>
                <h3>{t("ed.s3Title")}</h3>
                <p>{isBasalt ? t("ed.s3DescBasalt") : isNinfer ? t("ed.s3DescNinfer") : t("ed.s3Desc")}</p>
              </div>
            </div>
            {isBasalt ? (
              <div className="form-grid three">
                <Field label={t("f.kvDtype")} hint="--kv">
                  {(() => {
                    const hideQ4 = isBasaltQ4RemovedModel(model);
                    const kvOptions = isMuseBasalt
                      ? MUSE_BASALT_KV_TYPES
                      : hideQ4
                        ? BASALT_KV_TYPES.filter((v) => v !== "q4_0")
                        : BASALT_KV_TYPES;
                    const normalized = normalizeBasaltKvType(draft.kvDtype, model);
                    return (
                      <select value={normalized} onChange={select("kvDtype")}>
                        {kvOptions.map((v) => (
                          <option key={v} value={v}>
                            {v}
                          </option>
                        ))}
                      </select>
                    );
                  })()}
                </Field>
                <Field label={t("f.vramReserveMib")} hint="--vram-reserve-mib (auto)">
                  <input
                    type="number"
                    min="0"
                    max="8192"
                    step="50"
                    value={draft.vramReserveMib ?? ""}
                    placeholder="auto (1050)"
                    onChange={(e) => {
                      const val = e.target.value.trim();
                      if (val === "") { update("vramReserveMib", undefined); return; }
                      const num = Number(val);
                      if (Number.isFinite(num)) update("vramReserveMib", Math.max(0, Math.trunc(num)));
                    }}
                  />
                </Field>
                {!isMuseBasalt && (
                  <Field label={t("f.basaltKvResident")} hint="--kv-resident (0 = 弹性)">
                    <input
                      type="number"
                      min="0"
                      step="4096"
                      value={draft.basaltKvResident ?? 0}
                      placeholder="49152"
                      onChange={(e) => {
                        const val = e.target.value.trim();
                        if (val === "") { update("basaltKvResident", undefined); return; }
                        const num = Number(val);
                        if (Number.isFinite(num)) update("basaltKvResident", Math.max(0, Math.trunc(num)));
                      }}
                    />
                  </Field>
                )}
                {!isMuseBasalt && (
                <Field label={t("f.basaltPleIo")} hint="--ple-io" tooltip={t("f.basaltPleIoTooltip")}>
                  <select
                    value={draft.basaltPleIo ?? "auto"}
                    onChange={(e) => update("basaltPleIo", e.target.value as Profile["basaltPleIo"])}
                  >
                    <option value="auto">{t("f.basaltPleIoAuto")}</option>
                    <option value="ram">{t("f.basaltPleIoRam")}</option>
                    <option value="direct">{t("f.basaltPleIoDirect")}</option>
                  </select>
                </Field>
                )}
                {!isMuseBasalt && (
                <Field label={t("f.basaltResidentBudgetGib")} hint="--resident-budget-gib (0 = auto)" tooltip={t("f.basaltResidentBudgetGibTooltip")}>
                  <input
                    type="number"
                    min="0"
                    max="256"
                    step="1"
                    value={draft.basaltResidentBudgetGib ?? ""}
                    placeholder="auto (48G → 12)"
                    onChange={(e) => {
                      const val = e.target.value.trim();
                      if (val === "") { update("basaltResidentBudgetGib", undefined); return; }
                      const num = Number(val);
                      if (Number.isFinite(num)) update("basaltResidentBudgetGib", Math.max(0, Math.trunc(num)));
                    }}
                  />
                </Field>
                )}
                {!isMuseBasalt && (
                <Field label={t("f.basaltPoolWorkers")} hint="--pool-workers (0 = auto)" tooltip={t("f.basaltPoolWorkersTooltip")}>
                  <input
                    type="number"
                    min="0"
                    max="128"
                    step="1"
                    value={draft.basaltPoolWorkers ?? ""}
                    placeholder="auto"
                    onChange={(e) => {
                      const val = e.target.value.trim();
                      if (val === "") { update("basaltPoolWorkers", undefined); return; }
                      const num = Number(val);
                      if (Number.isFinite(num)) update("basaltPoolWorkers", Math.max(0, Math.trunc(num)));
                    }}
                  />
                </Field>
                )}
                {!isMuseBasalt && (
                <Field label={t("f.basaltResidentExperts")} hint="--resident-experts" tooltip={t("f.basaltResidentExpertsTooltip")}>
                  <ToggleBox
                    checked={draft.basaltResidentExperts ?? false}
                    onChange={(next) => update("basaltResidentExperts", next)}
                    activeLabel={t("f.toggleEnabled")}
                    inactiveLabel={t("f.toggleDisabled")}
                  />
                </Field>
                )}
                {!isMuseBasalt && (
                <Field label={t("f.basaltPleRowCache")} hint="--ple-row-cache (0 = 默认)" tooltip={t("f.basaltPleRowCacheTooltip")}>
                  <input
                    type="number"
                    min="0"
                    step="1048576"
                    value={draft.basaltPleRowCache ?? 0}
                    placeholder="0 (引擎默认)"
                    onChange={(e) => {
                      const val = e.target.value.trim();
                      if (val === "") { update("basaltPleRowCache", undefined); return; }
                      const num = Number(val);
                      if (Number.isFinite(num)) update("basaltPleRowCache", Math.max(0, Math.trunc(num)));
                    }}
                  />
                </Field>
                )}
                {!isMuseBasalt && (
                <Field label={t("f.basaltExpertProfileSave")} hint="--expert-profile-save">
                  <input
                    type="text"
                    value={draft.expertProfilePath ?? ""}
                    placeholder={t("filePicker.expertProfilePlaceholder")}
                    onChange={(e) => update("expertProfilePath", e.target.value || undefined)}
                  />
                </Field>
                )}
              </div>
            ) : isPolystrata ? (
              isPolystrataKvmem ? (
                <div className="form-grid four">
                  <Field label={t("f.kvDtype")} hint="--kv-type">
                    {(() => {
                      const currentKv = (draft.kvDtype || "q8_0").toLowerCase();
                      const normalized = POLYSTRATA_KVMEM_KV_TYPES.includes(currentKv) ? currentKv : "q8_0";
                      return (
                        <select value={normalized} onChange={select("kvDtype")}>
                          {POLYSTRATA_KVMEM_KV_TYPES.map((v) => (
                            <option key={v} value={v}>
                              {v}
                            </option>
                          ))}
                        </select>
                      );
                    })()}
                  </Field>
                  <Field label={t("f.vramReserveMib")} hint="--vram-reserve-mib">
                    <input
                      type="number"
                      min="256"
                      step="64"
                      value={draft.vramReserveMib ?? 256}
                      onChange={number("vramReserveMib")}
                    />
                  </Field>
                  <Field label={t("f.kvmemBudget")} hint="--budget">
                    <input type="number" min="1024" step="1024" value={draft.kvmemBudget ?? 16384} onChange={number("kvmemBudget")} />
                  </Field>
                  <Field label={t("f.kvmemGenReserve")} hint="--reserve">
                    <input type="number" min="256" step="256" value={draft.kvmemGenReserve ?? 2048} onChange={number("kvmemGenReserve")} />
                  </Field>
                  <Field label={t("f.kvmemSinkTokens")} hint="--sink" tooltip={t("f.kvmemSinkTokensTooltip")}>
                    <input
                      type="number"
                      min="0"
                      step="1024"
                      value={draft.kvmemSinkTokens && draft.kvmemSinkTokens > 0 ? draft.kvmemSinkTokens : ""}
                      placeholder="auto"
                      onChange={(e) => {
                        const val = e.target.value.trim();
                        if (val === "") { update("kvmemSinkTokens", undefined); return; }
                        const num = Number(val);
                        if (Number.isFinite(num)) update("kvmemSinkTokens", num > 0 ? Math.trunc(num) : undefined);
                      }}
                    />
                  </Field>
                  <Field label={t("f.kvmemRecentTokens")} hint="--recent" tooltip={t("f.kvmemRecentTokensTooltip")}>
                    <input
                      type="number"
                      min="0"
                      step="1024"
                      value={draft.kvmemRecentTokens && draft.kvmemRecentTokens > 0 ? draft.kvmemRecentTokens : ""}
                      placeholder="auto"
                      onChange={(e) => {
                        const val = e.target.value.trim();
                        if (val === "") { update("kvmemRecentTokens", undefined); return; }
                        const num = Number(val);
                        if (Number.isFinite(num)) update("kvmemRecentTokens", num > 0 ? Math.trunc(num) : undefined);
                      }}
                    />
                  </Field>
                  <Field label={t("f.kvmemCacheMinTokens")} hint="--cache-min-tokens" tooltip={t("f.kvmemCacheMinTokensTooltip")}>
                    <input
                      type="number"
                      min="0"
                      step="512"
                      value={draft.kvmemCacheMinTokens && draft.kvmemCacheMinTokens > 0 ? draft.kvmemCacheMinTokens : ""}
                      placeholder="0"
                      onChange={(e) => {
                        const val = e.target.value.trim();
                        if (val === "") { update("kvmemCacheMinTokens", undefined); return; }
                        const num = Number(val);
                        if (Number.isFinite(num)) update("kvmemCacheMinTokens", num > 0 ? Math.trunc(num) : undefined);
                      }}
                    />
                  </Field>
                  <Field label={t("f.kvmemHostMib")} hint="--host-mib">
                    <input type="number" min="1024" step="1024" value={draft.kvmemHostMib ?? 12288} onChange={number("kvmemHostMib")} />
                  </Field>
                  <Field label={t("f.kvmemSessions")} hint="--retained-sessions">
                    <input type="number" min="1" max="16" step="1" value={draft.kvmemSessions ?? 2} onChange={number("kvmemSessions")} />
                  </Field>
                  <Field label={t("f.ramExpertsMib")} hint="--ram-experts-mib" tooltip={t("f.ramExpertsMibTooltip")}>
                    <input
                      type="number"
                      min="-2"
                      step="1"
                      value={draft.ramExpertsMib ?? -1}
                      onChange={number("ramExpertsMib")}
                    />
                  </Field>
                  <Field label={t("f.polyCacheBias")} hint="--cache-bias" tooltip={t("f.polyCacheBiasTooltip")}>
                    <input
                      type="number"
                      min="0"
                      max="5"
                      step="0.1"
                      value={draft.polyCacheBias ?? 0}
                      onChange={number("polyCacheBias")}
                    />
                  </Field>
                  <Field label={t("f.polyTailSkip")} hint="--tail-skip" tooltip={t("f.polyTailSkipTooltip")}>
                    <input
                      type="number"
                      min="0"
                      max="16"
                      step="1"
                      value={draft.polyTailSkip ?? 0}
                      onChange={number("polyTailSkip")}
                    />
                  </Field>
                  <Field label={t("f.polyDeferRank")} hint="--defer-rank" tooltip={t("f.polyDeferRankTooltip")}>
                    <input
                      type="number"
                      min="-1"
                      max="16"
                      step="1"
                      value={draft.polyDeferRank ?? -1}
                      onChange={number("polyDeferRank")}
                    />
                  </Field>
                </div>
              ) : (
                (() => {
                  const kvOffload = draft.polyKvOffload ?? "off";
                  const currentKv = (draft.kvDtype || "q8_0").toLowerCase();
                  const normalizedKv = POLYSTRATA_KV_TYPES.includes(currentKv) ? currentKv : "q8_0";
                  return (
                    <div className="form-grid four">
                      <Field label={t("f.kvDtype")} hint={kvOffload === "basinkv" ? "BasinKV 托管" : "--kv"}>
                        <select
                          disabled={kvOffload === "basinkv"}
                          value={isPolyHip && normalizedKv === "nvfp4" ? "q8_0" : normalizedKv}
                          onChange={select("kvDtype")}
                        >
                          {POLYSTRATA_KV_TYPES.map((v) => (
                            <option key={v} value={v} disabled={isPolyHip && v === "nvfp4"}>
                              {v === "nvfp4" && isPolyHip
                                ? t("f.polyNvfp4HipUnsupported")
                                : v}
                            </option>
                          ))}
                        </select>
                      </Field>
                      <Field label={t("f.vramReserveMib")} hint="--vram-reserve-mib">
                        <input
                          type="number"
                          min="0"
                          step="64"
                          value={draft.vramReserveMib ?? 768}
                          onChange={number("vramReserveMib")}
                        />
                      </Field>
                      <Field
                        label={t("f.polyKvOffload")}
                        hint="--kv-resident / --basinkv"
                        colSpan={kvOffload === "off" ? 2 : 1}
                      >
                        <select
                          value={kvOffload}
                          onChange={(e) => {
                            const next = e.target.value as "off" | "resident" | "basinkv";
                            setDraft((cur) => ({
                              ...cur,
                              polyKvOffload: next,
                              polyKvResident:
                                next === "basinkv"
                                  ? 2048
                                  : next === "resident"
                                    ? 16384
                                    : undefined,
                            }));
                          }}
                        >
                          <option value="off">{t("f.polyKvOffloadOff")}</option>
                          <option value="resident">{t("f.polyKvOffloadResident")}</option>
                          <option value="basinkv">{t("f.polyKvOffloadBasinkv")}</option>
                        </select>
                      </Field>
                      {kvOffload !== "off" && (
                        <Field
                          label={kvOffload === "basinkv" ? t("f.polyBasinkvResidentTokens") : t("f.polyKvResidentTokens")}
                          hint={kvOffload === "basinkv" ? "--basinkv-resident" : "--kv-resident"}
                        >
                          <input
                            type="number"
                            min="256"
                            step={kvOffload === "basinkv" ? "256" : "1024"}
                            value={draft.polyKvResident ?? (kvOffload === "basinkv" ? 2048 : 16384)}
                            onChange={number("polyKvResident")}
                          />
                        </Field>
                      )}
                      <Field label={t("f.ramExpertsMib")} hint="--ram-experts-mib" tooltip={t("f.ramExpertsMibTooltip")}>
                        <input
                          type="number"
                          min="-2"
                          step="1"
                          value={draft.ramExpertsMib ?? -1}
                          onChange={number("ramExpertsMib")}
                        />
                      </Field>
                      <Field label={t("f.polyCacheBias")} hint="--cache-bias" tooltip={t("f.polyCacheBiasTooltip")}>
                        <input
                          type="number"
                          min="0"
                          max="5"
                          step="0.1"
                          value={draft.polyCacheBias ?? 0}
                          onChange={number("polyCacheBias")}
                        />
                      </Field>
                      <Field label={t("f.polyTailSkip")} hint="--tail-skip" tooltip={t("f.polyTailSkipTooltip")}>
                        <input
                          type="number"
                          min="0"
                          max="16"
                          step="1"
                          value={draft.polyTailSkip ?? 0}
                          onChange={number("polyTailSkip")}
                        />
                      </Field>
                      <Field label={t("f.polyDeferRank")} hint="--defer-rank" tooltip={t("f.polyDeferRankTooltip")}>
                        <input
                          type="number"
                          min="-1"
                          max="16"
                          step="1"
                          value={draft.polyDeferRank ?? -1}
                          onChange={number("polyDeferRank")}
                        />
                      </Field>
                    </div>
                  );
                })()
              )
            ) : isNinfer ? (
              <div className="form-grid three">
                <Field label={t("f.kvDtype")} hint="--kv-dtype" tooltip={t("f.kvDtypeTooltip")}>
                  {(() => {
                    const currentKv = (draft.kvDtype || "k8v4").toLowerCase();
                    const hasCustom = !NINFER_KV_DTYPES.includes(currentKv);
                    return (
                      <select value={currentKv} onChange={select("kvDtype")}>
                        {hasCustom && draft.kvDtype && (
                          <option value={draft.kvDtype}>{draft.kvDtype}</option>
                        )}
                        {NINFER_KV_DTYPES.map((v) => (
                          <option key={v} value={v}>
                            {v}
                          </option>
                        ))}
                      </select>
                    );
                  })()}
                </Field>
                {isNinferKvmem ? (
                  <>
                    <Field label={t("f.kvmemBudget")} hint="--kvmem-budget">
                      <input type="number" min="1024" step="1024" value={draft.kvmemBudget ?? 36864} onChange={number("kvmemBudget")} />
                    </Field>
                    <Field label={t("f.kvmemGenReserve")} hint="--kvmem-gen-reserve">
                      <input type="number" min="512" step="512" value={draft.kvmemGenReserve ?? 16384} onChange={number("kvmemGenReserve")} />
                    </Field>
                    <Field label={t("f.kvmemHostMib")} hint="--kvmem-host-mib">
                      <input type="number" min="1024" step="1024" value={draft.kvmemHostMib ?? 16384} onChange={number("kvmemHostMib")} />
                    </Field>
                    <Field label={t("f.kvmemSessions")} hint="--kvmem-sessions">
                      <input type="number" min="1" max="16" step="1" value={draft.kvmemSessions ?? 1} onChange={number("kvmemSessions")} />
                    </Field>
                    <Field label={t("f.gdnStateFp16")} hint="--gdn-state-fp16" tooltip={t("f.gdnStateFp16Tooltip")}>
                      <ToggleBox
                        checked={draft.gdnStateFp16 ?? true}
                        onChange={(next) => update("gdnStateFp16", next)}
                        activeLabel={t("f.toggleEnabled")}
                        inactiveLabel={t("f.toggleDisabled")}
                      />
                    </Field>
                  </>
                ) : (
                  <>
                    <Field label={t("f.hostCacheMib")} hint="--host-cache-mib">
                      <input type="number" min="0" step="512" value={draft.hostCacheMib ?? 8192} onChange={number("hostCacheMib")} />
                    </Field>
                    <Field label={t("f.kvCapacity")} hint="--kv-capacity">
                      <input type="number" min="1024" step="1024" value={draft.kvCapacity ?? 32768} onChange={number("kvCapacity")} />
                    </Field>
                    <Field label={t("f.deviceSnapshotSlots")} hint="--device-snapshot-slots" tooltip={t("f.deviceSnapshotSlotsTooltip")}>
                      <input
                        type="number"
                        min="0"
                        step="1"
                        value={draft.deviceSnapshotSlots ?? ""}
                        placeholder="1"
                        onChange={(e) => {
                          const val = e.target.value.trim();
                          if (val === "") { update("deviceSnapshotSlots", undefined); return; }
                          const num = Number(val);
                          if (Number.isFinite(num)) update("deviceSnapshotSlots", Math.max(0, Math.trunc(num)));
                        }}
                      />
                    </Field>
                    <Field label={t("f.gdnStateFp16")} hint="--gdn-state-fp16" tooltip={t("f.gdnStateFp16Tooltip")}>
                      <ToggleBox
                        checked={draft.gdnStateFp16 ?? true}
                        onChange={(next) => update("gdnStateFp16", next)}
                        activeLabel={t("f.toggleEnabled")}
                        inactiveLabel={t("f.toggleDisabled")}
                      />
                    </Field>
                    <Field label={t("f.useAltPrefixCaching")} hint="--use-alt-prefix-caching" tooltip={t("f.useAltPrefixCachingTooltip")}>
                      <ToggleBox
                        checked={draft.useAltPrefixCaching ?? true}
                        onChange={(next) => update("useAltPrefixCaching", next)}
                        activeLabel={t("f.toggleEnabled")}
                        inactiveLabel={t("f.toggleDisabled")}
                      />
                    </Field>
                  </>
                )}
              </div>
            ) : (
              <div className="form-grid three">
                <Field label={t("f.faToggle")} hint="-fa on">
                  <ToggleBox
                    icon={<Zap size={14} />}
                    checked={draft.flashAttention}
                    onChange={(next) => update("flashAttention", next)}
                    activeLabel={t("f.toggleEnabled")}
                    inactiveLabel={t("f.toggleDisabled")}
                  />
                </Field>
                <Field label={t("f.jinjaToggle")} hint="--jinja">
                  <ToggleBox
                    checked={draft.jinja}
                    onChange={(next) => update("jinja", next)}
                    activeLabel={t("f.toggleEnabled")}
                    inactiveLabel={t("f.toggleDisabled")}
                  />
                </Field>
                <Field label={t("f.ncmoe")} hint="-ncmoe"><input type="number" min="0" step="1" value={draft.ncmoeLayers} onChange={number("ncmoeLayers")} /></Field>
                <Field label={t("f.loadMode")} hint="--load-mode"><select value={draft.loadMode} onChange={select("loadMode")}>{LOAD_MODES.map((value) => <option key={value} value={value}>{value}</option>)}</select></Field>
                <Field label={t("f.kvCacheK")} hint="--cache-type-k"><select value={draft.cacheTypeK} onChange={select("cacheTypeK")}>{CACHE_TYPES.map((value) => <option key={value} value={value}>{value}</option>)}</select></Field>
                <Field label={t("f.kvCacheV")} hint="--cache-type-v"><select value={draft.cacheTypeV} onChange={select("cacheTypeV")}>{CACHE_TYPES.map((value) => <option key={value} value={value}>{value}</option>)}</select></Field>
              </div>
            )}
          </div>
          <div className="form-section">
            <div className="form-section-title"><span>04</span><div><h3>{t("ed.s4Title")}</h3><p>{isPolystrata ? t("ed.s4DescPolystrata") : t("ed.s4Desc")}</p></div></div>
            {isBasalt ? (
              <div className="form-grid three">
                <Field label={t("f.reasoningEffort")} hint="reasoning-effort">
                  <select
                    value={BASALT_REASONING_EFFORTS.includes((draft.reasoningEffort || "auto").toLowerCase()) ? (draft.reasoningEffort || "auto").toLowerCase() : "auto"}
                    onChange={select("reasoningEffort")}
                  >
                    {BASALT_REASONING_EFFORTS.map((value) => (
                      <option key={value} value={value}>
                        {value}
                      </option>
                    ))}
                  </select>
                </Field>
                <Field label={t("f.reasoningBudget")} hint="reasoning-budget-tokens">
                  <input
                    type="number"
                    min="0"
                    step="256"
                    value={typeof draft.reasoningBudget === "number" && draft.reasoningBudget > 0 ? draft.reasoningBudget : ""}
                    onChange={(e) => {
                      const val = e.target.value.trim();
                      if (val === "") {
                        update("reasoningBudget", undefined);
                        return;
                      }
                      const num = Number(val);
                      if (Number.isFinite(num)) {
                        update("reasoningBudget", Math.max(0, Math.trunc(num)));
                      }
                    }}
                    placeholder={t("f.reasoningBudgetPlaceholder")}
                  />
                </Field>
                <Field
                  label={t("f.basaltThinkingMaxCodeblocks")}
                  hint="--thinking-max-codeblocks (0 = 关闭)"
                  tooltip={t("f.basaltThinkingMaxCodeblocksTooltip")}
                >
                  <input
                    type="number"
                    min="0"
                    max="64"
                    step="1"
                    value={typeof draft.basaltThinkingMaxCodeblocks === "number" && draft.basaltThinkingMaxCodeblocks > 0 ? draft.basaltThinkingMaxCodeblocks : ""}
                    onChange={(e) => {
                      const val = e.target.value.trim();
                      if (val === "") {
                        update("basaltThinkingMaxCodeblocks", undefined);
                        return;
                      }
                      const num = Number(val);
                      if (Number.isFinite(num)) {
                        update("basaltThinkingMaxCodeblocks", Math.min(64, Math.max(0, Math.trunc(num))));
                      }
                    }}
                    placeholder={t("f.basaltThinkingMaxCodeblocksPlaceholder")}
                  />
                </Field>
              </div>
            ) : isNinfer ? (
              <div className="form-grid three">
                <Field label={t("f.reasoningEffort")} hint="--default-reasoning-effort">
                  <select value={draft.reasoningEffort || "high"} onChange={select("reasoningEffort")}>
                    {NINFER_REASONING_EFFORTS.map((value) => (
                      <option key={value} value={value}>
                        {value}
                      </option>
                    ))}
                  </select>
                </Field>
                <Field label={t("f.defaultMaxTokens")} hint="--default-max-tokens">
                  <input
                    type="number"
                    min="0"
                    step="512"
                    value={draft.defaultMaxTokens ?? 0}
                    onChange={number("defaultMaxTokens")}
                  />
                </Field>
                <Field label={t("f.preserveThinking")} hint="--preserve-thinking" tooltip={t("f.preserveThinkingTooltip")}>
                  <ToggleBox
                    checked={draft.preserveThinking ?? true}
                    onChange={(next) => update("preserveThinking", next)}
                    activeLabel={t("f.toggleEnabled")}
                    inactiveLabel={t("f.toggleDisabled")}
                  />
                </Field>
              </div>
            ) : isPolystrataKvmem ? (
              <div className="section-grid-stack">
                <div className="form-grid three">
                  <Field label={t("f.reasoningMode")} hint="--thinking-mode">
                    <select value={draft.reasoning === "none" ? "off" : draft.reasoning || "auto"} onChange={select("reasoning")}>
                      {REASONING_MODES.map((value) => (
                        <option key={value} value={value}>
                          {value}
                        </option>
                      ))}
                    </select>
                  </Field>
                  <Field label={t("f.reasoningEffort")} hint="--reasoning-effort">
                    <select
                      disabled={draft.reasoning === "off" || draft.reasoning === "none"}
                      value={POLYSTRATA_KVMEM_REASONING_EFFORTS.includes((draft.reasoningEffort || "auto").toLowerCase()) ? (draft.reasoningEffort || "auto").toLowerCase() : "auto"}
                      onChange={select("reasoningEffort")}
                    >
                      {POLYSTRATA_KVMEM_REASONING_EFFORTS.map((value) => (
                        <option key={value} value={value}>
                          {value}
                        </option>
                      ))}
                    </select>
                  </Field>
                  <Field label={t("f.reasoningBudget")} hint="--thinking-budget">
                    <input
                      type="number"
                      min="0"
                      step="256"
                      disabled={draft.reasoning === "off" || draft.reasoning === "none"}
                      value={typeof draft.reasoningBudget === "number" && draft.reasoningBudget >= 0 ? draft.reasoningBudget : ""}
                      onChange={(e) => {
                        const val = e.target.value.trim();
                        if (val === "" || val === "-") {
                          update("reasoningBudget", undefined);
                          return;
                        }
                        const num = Number(val);
                        if (Number.isFinite(num)) {
                          update("reasoningBudget", Math.max(0, Math.trunc(num)));
                        }
                      }}
                      placeholder={t("f.reasoningBudgetPlaceholder")}
                    />
                  </Field>
                </div>
                <div className="form-grid two">
                  <Field label={t("f.preserveThinking")} hint="--preserve-thinking" tooltip={t("f.preserveThinkingTooltip")}>
                    <ToggleBox
                      checked={draft.preserveThinking ?? true}
                      disabled={draft.reasoning === "off" || draft.reasoning === "none"}
                      onChange={(next) => update("preserveThinking", next)}
                      activeLabel={t("f.toggleEnabled")}
                      inactiveLabel={t("f.toggleDisabled")}
                    />
                  </Field>
                  <Field label={t("f.reasoningCloseRetry")} hint="--reasoning-close-retry" tooltip={t("f.reasoningCloseRetryTooltip")}>
                    <ToggleBox
                      checked={draft.reasoningCloseRetry ?? true}
                      disabled={draft.reasoning === "off" || draft.reasoning === "none"}
                      onChange={(next) => update("reasoningCloseRetry", next)}
                      activeLabel={t("f.toggleEnabled")}
                      inactiveLabel={t("f.toggleDisabled")}
                    />
                  </Field>
                </div>
              </div>
            ) : (
              <div className="form-grid three">
                <Field label={t("f.reasoningMode")} hint="--reasoning">
                  <select value={draft.reasoning === "none" ? "off" : draft.reasoning || "off"} onChange={select("reasoning")}>
                    {REASONING_MODES.map((value) => (
                      <option key={value} value={value}>
                        {value}
                      </option>
                    ))}
                  </select>
                </Field>
                <Field label={t("f.reasoningEffort")} hint="--reasoning-effort">
                  <select
                    disabled={draft.reasoning === "off" || draft.reasoning === "none"}
                    value={draft.reasoningEffort}
                    onChange={select("reasoningEffort")}
                  >
                    {REASONING_EFFORTS.map((value) => (
                      <option key={value} value={value}>
                        {value}
                      </option>
                    ))}
                  </select>
                </Field>
                <Field label={t("f.reasoningBudget")} hint="--reasoning-budget">
                  <input
                    type="number"
                    min="-1"
                    step="1"
                    disabled={draft.reasoning === "off" || draft.reasoning === "none"}
                    value={draft.reasoningBudget ?? ""}
                    onChange={(e) => {
                      const val = e.target.value.trim();
                      if (val === "" || val === "-") {
                        update("reasoningBudget", undefined);
                        return;
                      }
                      const num = Number(val);
                      if (Number.isFinite(num)) {
                        update("reasoningBudget", Math.max(-1, Math.trunc(num)));
                      }
                    }}
                    placeholder={t("f.reasoningBudgetPlaceholder")}
                  />
                </Field>
              </div>
            )}
          </div>
          <div className="form-section">
            <div className="form-section-title"><span>05</span><div><h3>{t("ed.s5Title")}</h3><p>{t("ed.s5Desc")}</p></div></div>
            <div className="form-grid profile-sampling-grid">
              <Field label="Temperature" hint={(isNinfer || isBasalt) ? "--temperature" : "--temp"}>
                <input type="number" min="0" max="2" step="0.05" value={draft.temperature} onChange={number("temperature")} />
              </Field>
              <Field label="Top-P" hint="--top-p">
                <input type="number" min="0" max="1" step="0.01" value={draft.topP} onChange={number("topP")} />
              </Field>
              <Field label="Min-P" hint="--min-p">
                <input type="number" min="0" max="1" step="0.01" value={draft.minP} onChange={number("minP")} />
              </Field>
              {isNinfer ? (
                <>
                  <Field label="Top-K" hint="--top-k">
                    <input
                      type="number"
                      min="0"
                      max="20"
                      step="1"
                      value={draft.topK ?? ""}
                      placeholder="20"
                      onChange={(e) => {
                        const val = e.target.value.trim();
                        if (val === "") { update("topK", undefined); return; }
                        const num = Number(val);
                        if (Number.isFinite(num)) update("topK", Math.min(20, Math.max(0, Math.trunc(num))));
                      }}
                    />
                  </Field>
                  <Field label="Seed" hint="--seed">
                    <input
                      type="number"
                      min="0"
                      step="1"
                      value={draft.seed ?? ""}
                      placeholder="42"
                      onChange={(e) => {
                        const val = e.target.value.trim();
                        if (val === "" || val === "-") { update("seed", undefined); return; }
                        const num = Number(val);
                        if (Number.isFinite(num)) update("seed", Math.max(0, Math.trunc(num)));
                      }}
                    />
                  </Field>
                </>
              ) : (
                <>
                  <Field label="Top-K" hint="--top-k">
                    <input
                      type="number"
                      min="0"
                      step="1"
                      value={draft.topK ?? ""}
                      placeholder="40"
                      onChange={(e) => {
                        const val = e.target.value.trim();
                        if (val === "" || val === "-") { update("topK", undefined); return; }
                        const num = Number(val);
                        if (Number.isFinite(num)) update("topK", Math.max(0, Math.trunc(num)));
                      }}
                    />
                  </Field>
                  <Field label="Seed" hint="--seed">
                    <input
                      type="number"
                      min="-1"
                      step="1"
                      value={draft.seed ?? ""}
                      placeholder="-1"
                      onChange={(e) => {
                        const val = e.target.value.trim();
                        if (val === "" || val === "-") { update("seed", undefined); return; }
                        const num = Number(val);
                        if (Number.isFinite(num)) update("seed", Math.max(-1, Math.trunc(num)));
                      }}
                    />
                  </Field>
                </>
              )}
            </div>
          </div>
          <div className="form-section">
            <div className="form-section-title">
              <span>06</span>
              <div>
                <h3>{(isNinfer || isBasalt) ? t("ed.s6TitleNinfer") : t("ed.s6Title")}</h3>
                <p>{isBasalt ? t("ed.s6DescBasalt") : isNinfer ? t("ed.s6DescNinfer") : isPolystrataKvmem ? t("ed.s6DescPolystrataKvmem") : t("ed.s6Desc")}</p>
              </div>
            </div>
            {isBasalt ? (
              <div className="form-grid two">
                <Field label={t("f.basaltVision")} hint="--vision" tooltip={t("f.basaltVisionTooltip")}>
                  <select
                    value={
                      draft.basaltVision === "off"
                        ? "off"
                        : draft.basaltVision === "cpu" && !isMuseBasalt
                          ? "cpu"
                          : "dynamic"
                    }
                    onChange={(e) => update("basaltVision", e.target.value as "dynamic" | "off" | "cpu")}
                  >
                    <option value="dynamic">{t("f.basaltVisionDynamic")}</option>
                    <option value="off">{t("f.basaltVisionOff")}</option>
                    {!isMuseBasalt && <option value="cpu">{t("f.basaltVisionCpu")}</option>}
                  </select>
                </Field>
                <Field label={t("f.basaltMediaCache")} hint="--media-cache" tooltip={t("f.basaltMediaCacheTooltip")}>
                  <ToggleBox
                    checked={(draft.basaltVision ?? "dynamic") === "dynamic" && (draft.basaltMediaCache ?? true)}
                    disabled={(draft.basaltVision ?? "dynamic") !== "dynamic"}
                    onChange={(next) => update("basaltMediaCache", next)}
                    activeLabel={t("f.toggleEnabled")}
                    inactiveLabel={t("f.toggleDisabled")}
                  />
                </Field>
              </div>
            ) : isNinfer ? (
              <div className="form-grid three">
                {/* 第 1 行：启用图片与视频输入、快捷开启 CPU 视觉、视觉组件放置位置 */}
                <Field label={t("f.vision")} hint="--vision" tooltip={t("f.visionTooltip")}>
                  <ToggleBox
                    checked={Boolean(draft.vision)}
                    onChange={toggleVision}
                    activeLabel={t("f.toggleEnabled")}
                    inactiveLabel={t("f.toggleDisabled")}
                  />
                </Field>
                <Field label={t("f.visionCpu")} hint="--vision-cpu" tooltip={t("f.visionCpuTooltip")}>
                  <ToggleBox
                    checked={Boolean(draft.visionCpu || draft.visionResidency === "cpu")}
                    onChange={toggleVisionCpu}
                    activeLabel={t("f.toggleEnabled")}
                    inactiveLabel={t("f.toggleDisabled")}
                  />
                </Field>
                <Field label={t("f.visionResidency")} hint="--vision-residency" tooltip={t("f.visionResidencyTooltip")}>
                  <select
                    value={(draft.visionCpu || draft.visionResidency === "cpu") ? "cpu" : (!draft.visionResidency || draft.visionResidency === "resident") ? "resident" : draft.visionResidency}
                    onChange={(e) => onVisionResidencyChange(e.target.value)}
                  >
                    <option value="resident">{t("f.visionResidencyResident")}</option>
                    <option value="overlay">{t("f.visionResidencyOverlay")}</option>
                    <option value="cpu">{t("f.visionResidencyCpu")}</option>
                  </select>
                </Field>

                {/* 第 2 行：视觉 Token 上限、媒体缓存 MiB、活跃媒体预算 MiB */}
                <Field label={t("f.visionMaxMerged")} hint="--vision-max-merged" tooltip={t("f.visionMaxMergedTooltip")}>
                  <input
                    type="number"
                    min="64"
                    step="64"
                    value={draft.visionMaxMerged ?? ""}
                    placeholder={(draft.visionCpu || draft.visionResidency === "cpu") ? "256" : "16384"}
                    onChange={(e) => {
                      const val = e.target.value.trim();
                      if (val === "") { update("visionMaxMerged", undefined); return; }
                      const num = Number(val);
                      if (Number.isFinite(num)) update("visionMaxMerged", Math.max(1, Math.trunc(num)));
                    }}
                  />
                </Field>
                <Field label={t("f.mediaCacheMib")} hint="--media-cache-mib" tooltip={t("f.mediaCacheMibTooltip")}>
                  <input
                    type="number"
                    min="0"
                    step="128"
                    value={draft.mediaCacheMib ?? ""}
                    placeholder="1024"
                    onChange={(e) => {
                      const val = e.target.value.trim();
                      if (val === "") { update("mediaCacheMib", undefined); return; }
                      const num = Number(val);
                      if (Number.isFinite(num)) update("mediaCacheMib", Math.max(0, Math.trunc(num)));
                    }}
                  />
                </Field>
                <Field label={t("f.mediaLiveMib")} hint="--media-live-mib" tooltip={t("f.mediaLiveMibTooltip")}>
                  <input
                    type="number"
                    min="128"
                    step="128"
                    value={draft.mediaLiveMib ?? ""}
                    placeholder="2048"
                    onChange={(e) => {
                      const val = e.target.value.trim();
                      if (val === "") { update("mediaLiveMib", undefined); return; }
                      const num = Number(val);
                      if (Number.isFinite(num)) update("mediaLiveMib", Math.max(1, Math.trunc(num)));
                    }}
                  />
                </Field>
              </div>
            ) : isPolystrata ? (
              <div className="section-grid-stack">
                <div className="form-grid">
                  <Field label={t("f.visionModel")} hint="--mmproj">
                    <PickerGroup
                      value={draft.mmprojPath ?? ""}
                      placeholder={t("mmproj.placeholder")}
                      browseLabel={t("browse")}
                      replaceLabel={t("filePicker.replace")}
                      clearLabel={t("filePicker.clear")}
                      onPick={attachMmproj}
                      onClear={() => {
                        setDraft((cur) => ({
                          ...cur,
                          mmprojPath: undefined,
                          noMmprojOffload: false,
                          visionCpu: false,
                          visionResidency: undefined,
                        }));
                        setVisionError(null);
                      }}
                    />
                    {visionError && <p className="import-error">{visionError}</p>}
                  </Field>
                </div>
                <div className="form-grid three">
                  <Field
                    label={t("f.visionResidency")}
                    hint={isPolystrataKvmem ? "--vision-device / --vision-elastic" : "vision.elastic / gpu"}
                    tooltip={isPolystrataKvmem ? t("f.polyVisionResidencyTooltip") : t("f.polyElasticVisionResidencyTooltip")}
                  >
                    {(() => {
                      const rawPlacement = (draft.noMmprojOffload || draft.visionCpu || draft.visionResidency === "cpu")
                        ? "cpu"
                        : draft.visionResidency === "resident"
                          ? "resident"
                          : draft.visionResidency === "overlay"
                            ? (isPolyHip ? (isPolystrataKvmem ? "cpu" : "resident") : "overlay")
                            : isPolystrataKvmem
                              ? "resident"
                              : (isPolyHip ? "resident" : "overlay");
                      return (
                        <select
                          disabled={!draft.mmprojPath?.trim()}
                          value={rawPlacement}
                          onChange={(e) => {
                            const val = e.target.value;
                            setDraft((cur) => ({
                              ...cur,
                              visionResidency: val,
                              noMmprojOffload: val === "cpu",
                              visionCpu: val === "cpu",
                            }));
                          }}
                        >
                          <option value="overlay" disabled={isPolyHip}>
                            {isPolyHip
                              ? t("f.polyVisionResidencyOverlayHip")
                              : isPolystrataKvmem
                                ? t("f.polyVisionResidencyOverlay")
                                : t("f.polyElasticVisionOverlay")}
                          </option>
                          <option value="resident">{t("f.visionResidencyResident")}</option>
                          <option value="cpu">{t("f.visionResidencyCpu")}</option>
                        </select>
                      );
                    })()}
                  </Field>
                  <Field
                    label={t("f.visionMaxMerged")}
                    hint={isPolystrataKvmem ? "--vision-tokens" : "vision.max_tokens"}
                    tooltip={t("f.polyVisionTokensTooltip")}
                  >
                    <input
                      type="number"
                      min="64"
                      max="16384"
                      step="64"
                      disabled={!draft.mmprojPath?.trim()}
                      value={draft.visionMaxMerged ?? ""}
                      placeholder="1024"
                      onChange={(e) => {
                        const val = e.target.value.trim();
                        if (val === "") { update("visionMaxMerged", undefined); return; }
                        const num = Number(val);
                        if (Number.isFinite(num)) update("visionMaxMerged", Math.min(16384, Math.max(1, Math.trunc(num))));
                      }}
                    />
                  </Field>
                  <Field
                    label={t("f.visionIdleSeconds")}
                    hint={isPolystrataKvmem ? "--vision-idle-s" : "vision.elastic_idle_s"}
                    tooltip={t("f.visionIdleSecondsTooltip")}
                  >
                    <input
                      type="number"
                      min="0"
                      max="3600"
                      step="15"
                      disabled={
                        !draft.mmprojPath?.trim()
                        || draft.visionResidency === "resident"
                        || (!isPolystrataKvmem && (draft.noMmprojOffload || draft.visionCpu || draft.visionResidency === "cpu" || isPolyHip))
                      }
                      value={draft.visionIdleSeconds && draft.visionIdleSeconds > 0 ? draft.visionIdleSeconds : ""}
                      placeholder="120"
                      onChange={(e) => {
                        const val = e.target.value.trim();
                        if (val === "") { update("visionIdleSeconds", undefined); return; }
                        const num = Number(val);
                        if (Number.isFinite(num)) update("visionIdleSeconds", num > 0 ? Math.min(3600, Math.trunc(num)) : undefined);
                      }}
                    />
                  </Field>
                </div>
              </div>
            ) : (
              <div className="form-grid">
                <Field label={t("f.visionModel")} hint="--mmproj">
                  <div className="vision-input-row">
                    <PickerGroup
                      value={draft.mmprojPath ?? ""}
                      placeholder={t("mmproj.placeholder")}
                      browseLabel={t("browse")}
                      replaceLabel={t("filePicker.replace")}
                      clearLabel={t("filePicker.clear")}
                      onPick={attachMmproj}
                      onClear={() => {
                        update("mmprojPath", undefined);
                        update("noMmprojOffload", false);
                        setVisionError(null);
                      }}
                    />
                    <ToggleBox
                      icon={<Cpu size={14} />}
                      checked={Boolean(draft.noMmprojOffload)}
                      onChange={(next) => update("noMmprojOffload", next)}
                      disabled={!draft.mmprojPath?.trim()}
                      activeLabel={t("f.noMmprojOffload")}
                      inactiveLabel={t("f.noMmprojOffload")}
                    />
                  </div>
                  {visionError && <p className="import-error">{visionError}</p>}
                </Field>
              </div>
            )}
          </div>
          <div className="form-section">
            <div className="form-section-title">
              <span>07</span>
              <div>
                <h3>{t("ed.s8Title")}</h3>
                <p>{isBasalt ? t("ed.s8DescBasalt") : isNinfer ? t("ed.s8DescNinfer") : t("ed.s8Desc")}</p>
              </div>
            </div>
            {isBasalt ? (
              <div className="form-grid two">
                <Field label={t("f.basaltDrafter")} hint="--drafter">
                  <select
                    value={isMuseBasalt
                      ? (draft.basaltDrafter === "off" ? "off" : "auto")
                      : (draft.basaltDrafter ?? "auto")}
                    onChange={(e) => update("basaltDrafter", e.target.value as "auto" | "dflash2" | "mtp" | "dmtp" | "off")}
                  >
                    <option value="auto">{isMuseBasalt ? t("f.basaltDrafterOn") : t("f.basaltDrafterAuto")}</option>
                    {!isMuseBasalt && <option value="dflash2">DFlash 2 (dflash2)</option>}
                    {!isMuseBasalt && <option value="mtp">MTP (mtp)</option>}
                    {!isMuseBasalt && <option value="dmtp">DMTP (dmtp)</option>}
                    <option value="off">{t("f.basaltDrafterOff")}</option>
                  </select>
                </Field>
                <Field label={t("f.basaltSpec")} hint="--spec">
                  <input
                    type="number"
                    min="0"
                    max="64"
                    step="1"
                    disabled={(draft.basaltDrafter ?? "auto") === "off"}
                    value={draft.basaltSpec ?? ""}
                    placeholder="auto"
                    onChange={(e) => {
                      const val = e.target.value.trim();
                      if (val === "") { update("basaltSpec", undefined); return; }
                      const num = Number(val);
                      if (Number.isFinite(num)) update("basaltSpec", Math.min(64, Math.max(0, Math.trunc(num))));
                    }}
                  />
                </Field>
              </div>
            ) : isPolystrata ? (
              <div className="section-grid-stack">
                {(() => {
                  const polySpec: "none" | "mtp" | "dflash" | "dmtp" | "draft" =
                    specMode === "dmtp"
                      ? "dmtp"
                      : specMode === "dflash"
                        ? (isPolystrataKvmem ? "draft" : "dflash")
                        : specMode === "draft"
                          ? "draft"
                          : specMode === "mtp"
                            ? "mtp"
                            : "none";
                  const maxKvmemDrafts = polySpec === "dmtp" ? 7 : 3;
                  const defaultKvmemDrafts = polySpec === "dmtp" ? 7 : 3;
                  return (
                    <>
                      <div className={polySpec !== "none" ? (isPolystrataKvmem ? "form-grid two" : "form-grid three") : "form-grid"}>
                        <Field
                          label={t("f.specMode")}
                          hint={isPolystrataKvmem ? "--draft-method / --mtp-drafts" : "--dflash2 / --dmtp / --draft-model"}
                        >
                          <select
                            value={polySpec}
                            onChange={(e) => {
                              const next = e.target.value as "none" | "mtp" | "dflash" | "dmtp" | "draft";
                              changeSpecMode(next);
                              update("specMtp", next !== "none");
                            }}
                          >
                            <option value="none">{t("spec.off")}</option>
                            <option value="mtp">{t("spec.builtin")}</option>
                            {!isPolystrataKvmem && <option value="dflash">{t("spec.dflash2Native")}</option>}
                            <option value="dmtp">{isPolystrataKvmem ? t("spec.dmtp") : t("spec.dmtpNative")}</option>
                            <option value="draft">{isPolystrataKvmem ? t("spec.externalOrMtp") : t("spec.external")}</option>
                          </select>
                        </Field>
                        {isPolystrataKvmem && polySpec !== "none" && (
                          <Field label={t("f.draftTokens")} hint={`--mtp-drafts (1-${maxKvmemDrafts})`}>
                            <input
                              type="number"
                              min="1"
                              max={maxKvmemDrafts}
                              step="1"
                              value={Math.min(maxKvmemDrafts, Math.max(1, draft.draftTokens ?? defaultKvmemDrafts))}
                              onChange={number("draftTokens")}
                            />
                          </Field>
                        )}
                        {!isPolystrataKvmem && polySpec !== "none" && (
                          <>
                            <Field label={t("f.polyWindow")} hint="--window (默认 8)">
                              <input
                                type="number"
                                min="1"
                                max="32"
                                step="1"
                                value={Math.min(32, Math.max(1, draft.draftTokens ?? 8))}
                                onChange={number("draftTokens")}
                              />
                            </Field>
                            <Field label={t("f.polyLookup")} hint="--lookup (默认 3, 0 关)">
                              <input
                                type="number"
                                min="0"
                                max="32"
                                step="1"
                                value={Math.min(32, Math.max(0, draft.ngramDraftTokens ?? 3))}
                                onChange={number("ngramDraftTokens")}
                              />
                            </Field>
                          </>
                        )}
                      </div>
                      {!isPolystrataKvmem && polySpec === "dflash" && (
                        <div className="form-grid">
                          <Field label={t("f.polyDflash2Path")} hint="--dflash2">
                            <div className="file-path-input-shell" title={draft.mtpDraftPath || ""}>
                              <input
                                type="text"
                                value={draft.mtpDraftPath ?? ""}
                                placeholder={t("f.polyDflash2Placeholder")}
                                onChange={(e) => update("mtpDraftPath", e.target.value)}
                              />
                              <div className="path-btns">
                                <button
                                  type="button"
                                  className="path-btn"
                                  onClick={() => void pickDflashDirectory()}
                                  title={t("f.polyDflash2PickDir")}
                                  aria-label={t("f.polyDflash2PickDir")}
                                >
                                  <FolderOpen size={15} />
                                </button>
                                <button
                                  type="button"
                                  className="path-btn"
                                  onClick={() => void attachDflashFile()}
                                  title={t("f.polyDflash2PickFile")}
                                  aria-label={t("f.polyDflash2PickFile")}
                                >
                                  <FileIcon size={15} />
                                </button>
                                {draft.mtpDraftPath?.trim() && (
                                  <button
                                    type="button"
                                    className="path-btn"
                                    onClick={() => {
                                      update("mtpDraftPath", undefined);
                                      setMtpDraftError(null);
                                    }}
                                    title={t("filePicker.clear")}
                                    aria-label={t("filePicker.clear")}
                                  >
                                    <X size={15} />
                                  </button>
                                )}
                              </div>
                            </div>
                            {mtpDraftError && <p className="import-error">{mtpDraftError}</p>}
                          </Field>
                        </div>
                      )}
                      {polySpec === "dmtp" && (
                        <>
                          <div className="form-grid">
                            <Field
                              label={t("f.dmtpDir")}
                              hint={isPolystrataKvmem ? "--dmtp-dir" : "--dmtp"}
                              tooltip={isPolystrataKvmem ? t("f.dmtpDirTooltip") : t("f.polyDmtpDirTooltip")}
                            >
                              <div className="file-path-input-shell" title={draft.dmtpDir || "auto"}>
                                <input
                                  type="text"
                                  value={draft.dmtpDir ?? "auto"}
                                  placeholder="auto"
                                  onChange={(e) => update("dmtpDir", e.target.value)}
                                />
                                <div className="path-btns">
                                  <button
                                    type="button"
                                    className="path-btn"
                                    onClick={() => void pickDmtpDirectory()}
                                    title={t("browse")}
                                    aria-label={t("browse")}
                                  >
                                    <FolderOpen size={15} />
                                  </button>
                                  {draft.dmtpDir && draft.dmtpDir.trim().toLowerCase() !== "auto" && (
                                    <button
                                      type="button"
                                      className="path-btn"
                                      onClick={() => update("dmtpDir", "auto")}
                                      title={t("f.dmtpDirResetAuto")}
                                      aria-label={t("f.dmtpDirResetAuto")}
                                    >
                                      <X size={15} />
                                    </button>
                                  )}
                                </div>
                              </div>
                              {mtpDraftError && <p className="import-error">{mtpDraftError}</p>}
                            </Field>
                          </div>
                          <div className="form-grid two">
                            <Field label={t("f.dmtpWeights")} hint="--dmtp-weights" tooltip={t("f.dmtpWeightsTooltip")}>
                              <select
                                value={draft.dmtpWeights || "auto"}
                                onChange={(e) => update("dmtpWeights", e.target.value as Profile["dmtpWeights"])}
                              >
                                <option value="auto">{t("f.dmtpWeightsAuto")}</option>
                                <option value="nvfp4">nvfp4 (RTX 50 / Blackwell)</option>
                                <option value="q8">q8 (RTX 30/40 · AMD HIP)</option>
                                <option value="bf16">bf16</option>
                              </select>
                            </Field>
                            <Field label={t("f.dmtpFullWindow")} hint="--dmtp-full-window" tooltip={t("f.dmtpFullWindowTooltip")}>
                              <input
                                type="text"
                                value={draft.dmtpFullWindow ?? ""}
                                placeholder="auto"
                                onChange={(e) => update("dmtpFullWindow", e.target.value.trim() || undefined)}
                              />
                            </Field>
                          </div>
                        </>
                      )}
                      {polySpec === "draft" && (
                        <div className="form-grid">
                          <Field label={isPolystrataKvmem ? t("f.externalMtpOrDraftPath") : t("f.draftModelPath")} hint="--draft-model">
                            <PickerGroup
                              value={draft.mtpDraftPath ?? ""}
                              placeholder={t("filePicker.externalPlaceholder")}
                              browseLabel={t("browse")}
                              replaceLabel={t("filePicker.replace")}
                              clearLabel={t("filePicker.clear")}
                              onPick={attachMtpDraft}
                              onClear={() => {
                                update("mtpDraftPath", undefined);
                                setMtpDraftError(null);
                              }}
                            />
                            {mtpDraftError && <p className="import-error">{mtpDraftError}</p>}
                          </Field>
                        </div>
                      )}
                      {!isPolystrataKvmem && (polySpec === "mtp" || polySpec === "dflash") && (
                        <div className="form-grid two">
                          <Field label={t("f.polyDraftVocab")} hint="--draft-vocab-file" tooltip={t("f.polyDraftVocabTooltip")}>
                            <select
                              value={
                                POLYSTRATA_DRAFT_VOCABS.includes((draft.polyDraftVocab || "auto").toLowerCase() as (typeof POLYSTRATA_DRAFT_VOCABS)[number])
                                  ? (draft.polyDraftVocab || "auto").toLowerCase()
                                  : "auto"
                              }
                              onChange={(e) => update("polyDraftVocab", e.target.value === "auto" ? undefined : e.target.value)}
                            >
                              <option value="auto">{t("f.polyDraftVocabAuto")}</option>
                              <option value="cjk">{t("f.polyDraftVocabCjk")}</option>
                              <option value="en">{t("f.polyDraftVocabEn")}</option>
                              <option value="latin">{t("f.polyDraftVocabLatin")}</option>
                              <option value="fr">{t("f.polyDraftVocabFr")}</option>
                              <option value="cyrillic">{t("f.polyDraftVocabCyrillic")}</option>
                              <option value="arabic">{t("f.polyDraftVocabArabic")}</option>
                            </select>
                          </Field>
                          <Field label={t("f.polyDraftHeadQ4")} hint="--draft-head-q4" tooltip={t("f.polyDraftHeadQ4Tooltip")}>
                            <ToggleBox
                              checked={Boolean(draft.polyDraftHeadQ4)}
                              onChange={(next) => update("polyDraftHeadQ4", next)}
                              activeLabel={t("f.toggleEnabled")}
                              inactiveLabel={t("f.toggleDisabled")}
                            />
                          </Field>
                        </div>
                      )}
                      {isPolystrataKvmem && polySpec !== "none" && (
                        <div className="form-grid two">
                          <Field label={t("f.draftScreen")} hint="--draft-screen" tooltip={t("f.draftScreenTooltip")}>
                            <ToggleBox
                              checked={Boolean(draft.draftScreen)}
                              onChange={(next) => update("draftScreen", next)}
                              activeLabel={t("f.toggleEnabled")}
                              inactiveLabel={t("f.toggleDisabled")}
                            />
                          </Field>
                          <Field label={t("f.leviathan")} hint="--leviathan" tooltip={t("f.leviathanTooltip")}>
                            <ToggleBox
                              checked={Boolean(draft.leviathan)}
                              onChange={(next) => update("leviathan", next)}
                              activeLabel={t("f.toggleEnabled")}
                              inactiveLabel={t("f.toggleDisabled")}
                            />
                          </Field>
                        </div>
                      )}
                    </>
                  );
                })()}
              </div>
            ) : isNinfer ? (
              <div className="section-grid-stack">
                <div className="form-grid two">
                  <Field label={t("f.specMtp")} hint={ninferSpecHint}>
                    <ToggleBox
                      icon={<Zap size={14} />}
                      checked={draft.specMtp ?? true}
                      onChange={(next) => update("specMtp", next)}
                      activeLabel={t("f.toggleEnabled")}
                      inactiveLabel={t("f.toggleDisabled")}
                    />
                  </Field>
                  <Field label={t("f.ninferSpecAlgorithm")} hint="--spec">
                    <select
                      disabled={!(draft.specMtp ?? true)}
                      value={draft.ninferSpecType ?? "mtp"}
                      onChange={(e) => {
                        const next = e.target.value as "mtp" | "dflash" | "dflash2";
                        setDraft((cur) => ({
                          ...cur,
                          ninferSpecType: next,
                          // DFlash 家族不依赖 ngram 复制加速，切换过去时回到关闭态；切回 MTP 回到其默认宽度
                          ngramDraftTokens: next === "mtp" ? (cur.ngramDraftTokens || 31) : 0,
                          // 草稿步长同步回到各算法默认：DFlash 家族 5，MTP 4
                          draftTokens: next === "mtp" ? 4 : 5,
                        }));
                      }}
                    >
                      <option value="mtp">{t("ninfer.specMtp")}</option>
                      <option value="dflash2">{t("ninfer.specDflash2")}</option>
                      <option value="dflash">{t("ninfer.specDflash")}</option>
                    </select>
                  </Field>
                </div>
                {(draft.specMtp ?? true) && (
                  (draft.ninferSpecType === "dflash2" || draft.ninferSpecType === "dflash") ? (
                    <div className="form-grid two">
                      <Field label={t("f.draftTokens")} hint="--draft-tokens">
                        <input
                          type="number"
                          min="1"
                          max="15"
                          step="1"
                          value={draft.draftTokens ?? 5}
                          onChange={number("draftTokens")}
                        />
                      </Field>
                      <Field label={t("f.ngramDraftTokens")} hint="--ngram-draft-tokens">
                        <input
                          type="number"
                          min="0"
                          max="63"
                          step="1"
                          value={draft.ngramDraftTokens ?? 0}
                          onChange={number("ngramDraftTokens")}
                        />
                      </Field>
                    </div>
                  ) : (
                    <div className="form-grid three">
                      <Field label={t("f.draftTokens")} hint="--draft-tokens">
                        <input
                          type="number"
                          min="1"
                          max="15"
                          step="1"
                          value={draft.draftTokens ?? 4}
                          onChange={number("draftTokens")}
                        />
                      </Field>
                      <Field label={t("f.ngramDraftTokens")} hint="--ngram-draft-tokens">
                        <input
                          type="number"
                          min="0"
                          max="63"
                          step="1"
                          value={draft.ngramDraftTokens ?? 31}
                          onChange={number("ngramDraftTokens")}
                        />
                      </Field>
                      <Field label={t("f.adaptiveMtp")} hint="--adaptive-mtp">
                        <ToggleBox
                          checked={draft.adaptiveMtp ?? true}
                          onChange={(next) => update("adaptiveMtp", next)}
                          activeLabel={t("f.toggleEnabled")}
                          inactiveLabel={t("f.toggleDisabled")}
                        />
                      </Field>
                    </div>
                  )
                )}
              </div>
            ) : (
              <div className="form-grid">
                {specMode === "none" && (
                  <Field label={t("f.specMode")} hint="--spec-type">
                    <select value={specMode} onChange={(e) => changeSpecMode(e.target.value as "none" | "mtp" | "dflash" | "draft")}>
                      <option value="none">{t("spec.off")}</option>
                      <option value="mtp">{t("spec.builtin")}</option>
                      <option value="dflash">{t("spec.dflash")}</option>
                      <option value="draft">{t("spec.external")}</option>
                    </select>
                  </Field>
                )}
                {specMode !== "none" && (
                  <>
                    <div className="form-grid two spec-two">
                      <Field label={t("f.specMode")} hint="--spec-type">
                        <select value={specMode} onChange={(e) => changeSpecMode(e.target.value as "none" | "mtp" | "dflash" | "draft")}>
                          <option value="none">{t("spec.off")}</option>
                          <option value="mtp">{t("spec.builtin")}</option>
                          <option value="dflash">{t("spec.dflash")}</option>
                          <option value="draft">{t("spec.external")}</option>
                        </select>
                      </Field>
                      <Field
                        label={t("f.specDraftNMax")}
                        hint={specMode === "dflash" ? "--spec-draft-n-max (建议 4~8)" : "--spec-draft-n-max"}
                      >
                        <input type="number" min="1" step="1" value={draft.specDraftNMax} onChange={number("specDraftNMax")} />
                      </Field>
                    </div>
                    {(specMode === "dflash" || specMode === "draft") && (
                      <Field
                        label={specMode === "dflash" ? t("f.dflashModelPath") : t("f.draftModelPath")}
                        hint={specMode === "dflash" ? "-md (DFlash/DFlash2 GGUF)" : "-md"}
                      >
                        <PickerGroup
                          value={draft.mtpDraftPath ?? ""}
                          placeholder={specMode === "dflash" ? t("filePicker.dflashPlaceholder") : t("filePicker.externalPlaceholder")}
                          browseLabel={t("browse")}
                          replaceLabel={t("filePicker.replace")}
                          clearLabel={t("filePicker.clear")}
                          onPick={attachMtpDraft}
                          onClear={() => { update("mtpDraftPath", undefined); setMtpDraftError(null); }}
                        />
                      </Field>
                    )}
                  </>
                )}
                {mtpDraftError && <p className="import-error">{mtpDraftError}</p>}
              </div>
            )}
          </div>
          <div className="form-section">
            <div className="form-section-title"><span>08</span><div><h3>{t("ed.s7Title")}</h3><p>{t("ed.s7Desc")}</p></div></div>
            <Field label="Extra Arguments" hint={t("f.extraHint")}>
              <textarea value={draft.extraArgs} onChange={(e) => update("extraArgs", e.target.value)} placeholder="--no-warmup --cont-batching" />
              {/(?:^|\s)--reasoning-budget(?:=|\s|$)/i.test(draft.extraArgs) && (
                <p className="field-hint-warn">{t("ed.extraBudgetConflictWarn")}</p>
              )}
            </Field>
          </div>
        </div>
        <footer>
          <button className="secondary-button" onClick={onClose}>{t("cancel")}</button>
          <button
            className="primary-button"
              onClick={() => {
                const sanitizedBudget =
                  typeof draft.reasoningBudget === "number" && Number.isFinite(draft.reasoningBudget)
                    ? Math.max(-1, Math.trunc(draft.reasoningBudget))
                    : -1;
                onSave(
                  {
                    ...draft,
                    mtpDraftPath: draft.mtpDraftPath?.trim() || undefined,
                    reasoningBudget: sanitizedBudget,
                    noMmprojOffload: Boolean(draft.noMmprojOffload),
                    ...(isBasalt
                      ? {
                        kvDtype: normalizeBasaltKvType(draft.kvDtype, model),
                        cacheTypeK: normalizeBasaltKvType(draft.kvDtype, model),
                        cacheTypeV: normalizeBasaltKvType(draft.kvDtype, model),
                        parallel: Math.min(64, Math.max(1, Math.trunc(draft.parallel || 1))),
                        deviceIndex: draft.deviceIndex ?? 0,
                        vramReserveMib:
                          typeof draft.vramReserveMib === "number" && Number.isFinite(draft.vramReserveMib) && draft.vramReserveMib > 0
                            ? Math.min(8192, Math.max(256, Math.trunc(draft.vramReserveMib)))
                            : undefined,
                        basaltKvResident:
                          !isMuseBasalt && typeof draft.basaltKvResident === "number" && Number.isFinite(draft.basaltKvResident) && draft.basaltKvResident >= 20480
                            ? Math.trunc(draft.basaltKvResident)
                            : undefined,
                        basaltFitMaxTokens: draft.basaltFitMaxTokens ?? true,
                        basaltResidentExperts: isMuseBasalt ? false : Boolean(draft.basaltResidentExperts),
                        basaltDrafter: isMuseBasalt
                          ? (draft.basaltDrafter === "off" ? "off" : "auto")
                          : (draft.basaltDrafter ?? "auto"),
                        basaltSpec:
                          (draft.basaltDrafter ?? "auto") === "off"
                            ? undefined
                            : typeof draft.basaltSpec === "number" && Number.isFinite(draft.basaltSpec) && draft.basaltSpec > 0
                              ? Math.min(64, Math.trunc(draft.basaltSpec))
                              : undefined,
                        basaltVision:
                          draft.basaltVision === "off"
                            ? "off"
                            : draft.basaltVision === "cpu" && !isMuseBasalt
                              ? "cpu"
                              : "dynamic",
                        basaltMediaCache: (isMuseBasalt ? (draft.basaltVision === "off" ? false : true) : (draft.basaltMediaCache ?? true)),
                        basaltThinkingMaxCodeblocks:
                          typeof draft.basaltThinkingMaxCodeblocks === "number" && Number.isFinite(draft.basaltThinkingMaxCodeblocks) && draft.basaltThinkingMaxCodeblocks > 0
                            ? Math.min(64, Math.trunc(draft.basaltThinkingMaxCodeblocks))
                            : undefined,
                        basaltPleIo: isMuseBasalt ? "auto" : (draft.basaltPleIo ?? "auto"),
                        basaltResidentBudgetGib:
                          !isMuseBasalt && typeof draft.basaltResidentBudgetGib === "number" && Number.isFinite(draft.basaltResidentBudgetGib) && draft.basaltResidentBudgetGib > 0
                            ? Math.min(256, Math.trunc(draft.basaltResidentBudgetGib))
                            : undefined,
                        basaltPoolWorkers:
                          !isMuseBasalt && typeof draft.basaltPoolWorkers === "number" && Number.isFinite(draft.basaltPoolWorkers) && draft.basaltPoolWorkers > 0
                            ? Math.min(128, Math.trunc(draft.basaltPoolWorkers))
                            : undefined,
                        basaltPleRowCache:
                          !isMuseBasalt && typeof draft.basaltPleRowCache === "number" && Number.isFinite(draft.basaltPleRowCache) && draft.basaltPleRowCache > 0
                            ? Math.trunc(draft.basaltPleRowCache)
                            : 0,
                        expertProfilePath: draft.expertProfilePath?.trim() || undefined,
                        reasoningEffort: BASALT_REASONING_EFFORTS.includes((draft.reasoningEffort || "auto").toLowerCase())
                          ? (draft.reasoningEffort || "auto").toLowerCase()
                          : "auto",
                        reasoningBudget:
                          typeof draft.reasoningBudget === "number" && Number.isFinite(draft.reasoningBudget) && draft.reasoningBudget > 0
                            ? Math.trunc(draft.reasoningBudget)
                            : undefined,
                      }
                      : isPolystrata
                      ? {
                        kvDtype: (() => {
                          const raw = (draft.kvDtype || "q8_0").toLowerCase();
                          const list = isPolystrataKvmem ? POLYSTRATA_KVMEM_KV_TYPES : POLYSTRATA_KV_TYPES;
                          if (!list.includes(raw)) return "q8_0";
                          if (isPolyHip && raw === "nvfp4") return "q8_0";
                          return raw;
                        })(),
                        prefillChunk: draft.prefillChunk ?? (isPolystrataKvmem ? 1024 : 512),
                        deviceIndex: draft.deviceIndex ?? 0,
                        vramReserveMib: typeof draft.vramReserveMib === "number" && Number.isFinite(draft.vramReserveMib)
                          ? Math.max(isPolystrataKvmem ? 256 : 0, Math.trunc(draft.vramReserveMib))
                          : (isPolystrataKvmem ? 256 : 768),
                        ramExpertsMib: typeof draft.ramExpertsMib === "number" && Number.isFinite(draft.ramExpertsMib) ? Math.max(-2, Math.trunc(draft.ramExpertsMib)) : -1,
                        expertProfilePath: draft.expertProfilePath?.trim() || undefined,
                        polyCacheBias: typeof draft.polyCacheBias === "number" && Number.isFinite(draft.polyCacheBias) ? Math.max(0, draft.polyCacheBias) : 0,
                        polyTailSkip: typeof draft.polyTailSkip === "number" && Number.isFinite(draft.polyTailSkip) ? Math.max(0, Math.trunc(draft.polyTailSkip)) : 0,
                        polyDeferRank: typeof draft.polyDeferRank === "number" && Number.isFinite(draft.polyDeferRank) ? Math.max(-1, Math.trunc(draft.polyDeferRank)) : -1,
                        polyKvOffload: draft.polyKvOffload ?? "off",
                        polyKvResident:
                          (draft.polyKvOffload ?? "off") === "off"
                            ? undefined
                            : typeof draft.polyKvResident === "number" && Number.isFinite(draft.polyKvResident)
                              ? Math.max(256, Math.trunc(draft.polyKvResident))
                              : draft.polyKvOffload === "basinkv" ? 2048 : 16384,
                        kvmemBudget: draft.kvmemBudget ?? 16384,
                        kvmemGenReserve: draft.kvmemGenReserve ?? 2048,
                        kvmemSinkTokens: typeof draft.kvmemSinkTokens === "number" && Number.isFinite(draft.kvmemSinkTokens) && draft.kvmemSinkTokens > 0
                          ? Math.trunc(draft.kvmemSinkTokens)
                          : undefined,
                        kvmemRecentTokens: isPolystrataKvmem && typeof draft.kvmemRecentTokens === "number" && Number.isFinite(draft.kvmemRecentTokens) && draft.kvmemRecentTokens > 0
                          ? Math.trunc(draft.kvmemRecentTokens)
                          : undefined,
                        kvmemCacheMinTokens: isPolystrataKvmem && typeof draft.kvmemCacheMinTokens === "number" && Number.isFinite(draft.kvmemCacheMinTokens) && draft.kvmemCacheMinTokens > 0
                          ? Math.trunc(draft.kvmemCacheMinTokens)
                          : undefined,
                        kvmemHostMib: draft.kvmemHostMib ?? 12288,
                        kvmemSessions: Math.min(16, Math.max(1, Math.trunc(draft.kvmemSessions ?? 2))),
                        specType:
                          specMode === "dmtp"
                            ? "dmtp"
                            : specMode === "dflash"
                              ? (isPolystrataKvmem ? "draft" : "dflash")
                              : specMode === "draft"
                                ? "draft"
                                : specMode === "mtp"
                                  ? "mtp"
                                  : "none",
                        specMtp: specMode !== "none",
                        mtp: specMode === "mtp",
                        draftTokens: isPolystrataKvmem
                          ? (specMode === "dmtp"
                            ? Math.min(7, Math.max(1, Math.trunc(draft.draftTokens ?? 7)))
                            : Math.min(3, Math.max(1, Math.trunc(draft.draftTokens ?? 3))))
                          : Math.min(32, Math.max(1, Math.trunc(draft.draftTokens ?? 8))),
                        dmtpDir: specMode === "dmtp"
                          ? (draft.dmtpDir?.trim() || "auto")
                          : undefined,
                        dmtpWeights: specMode === "dmtp"
                          ? (draft.dmtpWeights || "auto")
                          : undefined,
                        dmtpFullWindow: specMode === "dmtp"
                          ? (draft.dmtpFullWindow?.trim() || undefined)
                          : undefined,
                        polyDraftVocab: !isPolystrataKvmem && (specMode === "mtp" || specMode === "dflash")
                          ? (draft.polyDraftVocab?.trim() && draft.polyDraftVocab.trim().toLowerCase() !== "auto"
                            ? draft.polyDraftVocab.trim()
                            : undefined)
                          : undefined,
                        polyDraftHeadQ4: !isPolystrataKvmem && (specMode === "mtp" || specMode === "dflash")
                          ? Boolean(draft.polyDraftHeadQ4)
                          : undefined,
                        draftScreen: isPolystrataKvmem && specMode !== "none" ? Boolean(draft.draftScreen) : undefined,
                        leviathan: isPolystrataKvmem && specMode !== "none" ? Boolean(draft.leviathan) : undefined,
                        ngramDraftTokens: isPolystrataKvmem
                          ? undefined
                          : Math.min(32, Math.max(0, Math.trunc(draft.ngramDraftTokens ?? 3))),
                        defaultMaxTokens: isPolystrataKvmem
                          ? (typeof draft.defaultMaxTokens === "number" && Number.isFinite(draft.defaultMaxTokens) && draft.defaultMaxTokens >= 0
                            ? Math.trunc(draft.defaultMaxTokens)
                            : 0)
                          : (draft.defaultMaxTokens && draft.defaultMaxTokens > 0 ? Math.trunc(draft.defaultMaxTokens) : 4096),
                        preserveThinking: draft.preserveThinking ?? true,
                        reasoningCloseRetry: isPolystrataKvmem ? (draft.reasoningCloseRetry ?? true) : undefined,
                        ...(() => {
                          const residency = !draft.mmprojPath?.trim()
                            ? undefined
                            : (draft.noMmprojOffload || draft.visionCpu || draft.visionResidency === "cpu")
                              ? "cpu"
                              : draft.visionResidency === "resident"
                                ? "resident"
                                : draft.visionResidency === "overlay"
                                  ? (isPolyHip ? (isPolystrataKvmem ? "cpu" : "resident") : "overlay")
                                  : isPolystrataKvmem
                                    ? "resident"
                                    : (isPolyHip ? "resident" : "overlay");
                          const canIdleUnload = isPolystrataKvmem
                            ? residency !== "resident"
                            : residency === "overlay";
                          return {
                            visionResidency: residency,
                            noMmprojOffload: residency === "cpu",
                            visionCpu: residency === "cpu",
                            visionMaxMerged:
                              draft.mmprojPath?.trim() && typeof draft.visionMaxMerged === "number" && Number.isFinite(draft.visionMaxMerged) && draft.visionMaxMerged > 0
                                ? Math.min(16384, Math.trunc(draft.visionMaxMerged))
                                : undefined,
                            visionIdleSeconds:
                              draft.mmprojPath?.trim() && canIdleUnload && typeof draft.visionIdleSeconds === "number" && Number.isFinite(draft.visionIdleSeconds) && draft.visionIdleSeconds > 0
                                ? Math.min(3600, Math.trunc(draft.visionIdleSeconds))
                                : undefined,
                          };
                        })(),
                      }
                      : isNinfer
                      ? {
                        kvDtype: draft.kvDtype || "k8v4",
                        prefillChunk: draft.prefillChunk ?? 512,
                        fastPrefillKernel: Boolean(draft.fastPrefillKernel),
                        cudaMemoryPolicy: draft.cudaMemoryPolicy || "default",
                        deviceIndex: draft.deviceIndex ?? 0,
                        deviceProfile: "auto",
                        deviceProfilePath: undefined,
                        gdnStateFp16: draft.gdnStateFp16 ?? true,
                        preserveThinking: draft.preserveThinking ?? true,
                        useAltPrefixCaching: draft.useAltPrefixCaching ?? true,
                        deviceSnapshotSlots: typeof draft.deviceSnapshotSlots === "number" && draft.deviceSnapshotSlots > 0 ? Math.trunc(draft.deviceSnapshotSlots) : undefined,
                        specMtp: draft.specMtp ?? true,
                        draftTokens: draft.draftTokens ?? ((draft.ninferSpecType ?? "mtp") === "mtp" ? 4 : 5),
                        adaptiveMtp: draft.adaptiveMtp ?? true,
                        ngramDraftTokens: draft.ngramDraftTokens ?? ((draft.ninferSpecType ?? "mtp") === "mtp" ? 31 : 0),
                        defaultMaxTokens: Math.max(0, Math.trunc(draft.defaultMaxTokens ?? 0)),
                        topK: typeof draft.topK === "number" && draft.topK > 0 ? Math.min(20, Math.trunc(draft.topK)) : undefined,
                        seed: typeof draft.seed === "number" && draft.seed >= 0 ? Math.trunc(draft.seed) : undefined,
                        cudaGraphAllowanceMib: typeof draft.cudaGraphAllowanceMib === "number" && draft.cudaGraphAllowanceMib >= 0 ? Math.trunc(draft.cudaGraphAllowanceMib) : undefined,
                        vision: Boolean(draft.vision || draft.visionCpu || draft.visionResidency === "cpu"),
                        visionCpu: Boolean(draft.visionCpu || draft.visionResidency === "cpu"),
                        visionResidency: (draft.visionCpu || draft.visionResidency === "cpu") ? "cpu" : (draft.visionResidency?.trim() || undefined),
                        visionMaxMerged: typeof draft.visionMaxMerged === "number" && draft.visionMaxMerged > 0 ? Math.trunc(draft.visionMaxMerged) : undefined,
                        mediaCacheMib: typeof draft.mediaCacheMib === "number" && draft.mediaCacheMib >= 0 ? Math.trunc(draft.mediaCacheMib) : undefined,
                        mediaLiveMib: typeof draft.mediaLiveMib === "number" && draft.mediaLiveMib > 0 ? Math.trunc(draft.mediaLiveMib) : undefined,
                        mediaPreprocessThreads: typeof draft.mediaPreprocessThreads === "number" && draft.mediaPreprocessThreads >= 0 ? Math.trunc(draft.mediaPreprocessThreads) : undefined,
                        ...(isNinferKvmem
                          ? {
                            kvmemBudget: draft.kvmemBudget ?? 36864,
                            kvmemGenReserve: draft.kvmemGenReserve ?? 16384,
                            kvmemHostMib: draft.kvmemHostMib ?? 16384,
                            kvmemSessions: draft.kvmemSessions ?? 1,
                          }
                          : {
                            hostCacheMib: draft.hostCacheMib ?? 8192,
                            kvCapacity: draft.kvCapacity ?? 32768,
                          }),
                      }
                      : {}),
                  },
                  isDefault
                );
              }}
            >
              <Save size={16} />
              {t("saveProfile")}
            </button>
        </footer>
      </section>
    </div>
  );
}

function Field({
  label,
  hint,
  fullHint,
  tooltip,
  subHint,
  wide,
  colSpan,
  action,
  children,
}: {
  label: string;
  hint?: string;
  fullHint?: string;
  tooltip?: string;
  subHint?: string;
  wide?: boolean;
  colSpan?: number;
  action?: ReactNode;
  children: ReactNode;
}) {
  const displayHint = fullHint || hint;
  return (
    <div
      className={cn("field", wide && "wide")}
      style={colSpan ? { gridColumn: `span ${colSpan}` } : undefined}
    >
      <div className="field-header">
        <div className="field-title-line">
          <span className="field-label" title={label}>{label}</span>
          {tooltip && (
            <span
              className="field-tooltip-icon"
              title={tooltip}
              style={{
                marginLeft: 4,
                cursor: "help",
                display: "inline-flex",
                alignItems: "center",
              }}
            >
              <HelpCircle size={13} />
            </span>
          )}
          {action}
        </div>
        <div className="field-hint-line">
          {displayHint ? (
            <code className="field-cli-param" title={displayHint}>{displayHint}</code>
          ) : (
            <span className="field-cli-placeholder">&nbsp;</span>
          )}
        </div>
      </div>
      {children}
      {subHint && (
        <div className="field-subhint">
          {subHint}
        </div>
      )}
    </div>
  );
}
