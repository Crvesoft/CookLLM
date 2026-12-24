import { AlertTriangle, Check, Copy, Cpu, Gauge, LayoutGrid, List, ListChecks, MemoryStick, MoreHorizontal, Pencil, Plus, Sparkles, Star, Trash2, X } from "lucide-react";
import { useEffect, useState } from "react";
import { useI18n } from "../i18n";
import { usePointerReorder } from "../hooks/usePointerReorder";
import { DEFAULT_BASALT_PROFILES, DEFAULT_NINFER_PROFILES, DEFAULT_PROFILES, uid } from "../data";
import { pickBasaltEngine } from "../autoProfiles";
import type { EngineType, LlamaEngine, ModelAsset, Profile } from "../types";
import { ACCENTS, cn, fileName, getEngineTypeDisplay, modelTitle } from "../utils";
import AutoProfileModal from "./AutoProfileModal";
import ConfirmModal from "./ConfirmModal";
import { ModelFormatBadge } from "./ModelFormatBadge";

const ALL_MODELS = "all";
/** 预设卡片的全局唯一键：预设归属各自的模型，跨组操作都靠这个键定位 */
const profileKey = (ownerId: string, profileId: string) => `${ownerId}:${profileId}`;

const isModelBasalt = (m?: ModelAsset) =>
  Boolean(m?.path?.toLowerCase().endsWith(".basalt") || m?.metadataSource === "basalt");

const isModelNinfer = (m?: ModelAsset) =>
  !isModelBasalt(m) && Boolean(m?.path?.toLowerCase().endsWith(".ninfer") || m?.metadataSource === "ninfer" || m?.architecture?.toUpperCase() === "NINFER");

export default function ProfilesPage({
  models,
  engines = [],
  activeEngineId,
  onEdit,
  onDelete,
  onDuplicate,
  onSetDefault,
  onReorderProfile,
  onDeleteProfiles,
  onCreateProfiles,
}: {
  models: ModelAsset[];
  engines?: LlamaEngine[];
  activeEngineId?: string;
  onEdit: (modelId: string, profile: Profile) => void;
  onDelete: (modelId: string, profileId: string) => void;
  onDuplicate: (modelId: string, profile: Profile) => void;
  onSetDefault: (modelId: string, profileId: string) => void;
  onReorderProfile: (modelId: string, profileIds: string[]) => void;
  onDeleteProfiles: (items: { modelId: string; profileId: string }[]) => Promise<void>;
  onCreateProfiles: (modelId: string, profiles: Profile[], options?: { defaultProfileId?: string }) => void;
}) {
  const { t } = useI18n();
  const [formatFilter, setFormatFilter] = useState<"all" | "gguf" | "ninfer" | "basalt">(() => {
    try {
      const saved = localStorage.getItem("cookllm_profiles_format_filter");
      if (saved === "gguf" || saved === "ninfer" || saved === "basalt" || saved === "all") return saved;
    } catch { }
    return "all";
  });
  const handleFormatFilterChange = (next: "all" | "gguf" | "ninfer" | "basalt") => {
    setFormatFilter(next);
    try {
      localStorage.setItem("cookllm_profiles_format_filter", next);
    } catch { }
  };

  const [selectedModelId, setSelectedModelId] = useState<string>(ALL_MODELS);
  const [menuProfileId, setMenuProfileId] = useState<string | null>(null);
  /** 新建预设弹窗：选择目标模型，可勾选智能推荐 */
  const [pickOpen, setPickOpen] = useState(false);
  /** 弹窗内的创建方式，记忆上次选择：只用智能推荐或只用手动配置的用户不必每次切换 */
  const [pickMode, setPickMode] = useState<"manual" | "smart">(() => {
    try {
      return localStorage.getItem("cookllm_profiles_pick_mode") === "smart" ? "smart" : "manual";
    } catch {
      return "manual";
    }
  });
  const handlePickModeChange = (mode: "manual" | "smart") => {
    setPickMode(mode);
    try {
      localStorage.setItem("cookllm_profiles_pick_mode", mode);
    } catch { }
  };
  /** 智能推荐目标模型 id（渲染时从最新 models 取对象，避免读到旧快照） */
  const [autoTargetId, setAutoTargetId] = useState<string | null>(null);
  const autoModel = autoTargetId ? models.find((item) => item.id === autoTargetId) ?? null : null;
  /** 批量选择模式与拖拽排序状态 */
  const [selectMode, setSelectMode] = useState(false);
  const [selectedKeys, setSelectedKeys] = useState<Set<string>>(new Set());
  const [confirmDelete, setConfirmDelete] = useState(false);
  /** 视图模式：卡片网格 / 紧凑列表（本地持久化） */
  const [viewMode, setViewMode] = useState<"grid" | "list">(() => {
    try {
      const saved = localStorage.getItem("cookllm_profiles_view_mode");
      if (saved === "list" || saved === "grid") return saved;
    } catch { }
    return "grid";
  });
  const handleViewModeChange = (mode: "grid" | "list") => {
    setViewMode(mode);
    try {
      localStorage.setItem("cookllm_profiles_view_mode", mode);
    } catch { }
  };

  const filteredModels = models.filter((item) => {
    if (formatFilter === "gguf") return !isModelNinfer(item) && !isModelBasalt(item);
    if (formatFilter === "ninfer") return isModelNinfer(item);
    if (formatFilter === "basalt") return isModelBasalt(item);
    return true;
  });

  const allMode = selectedModelId === ALL_MODELS;
  const model: ModelAsset | undefined = allMode ? undefined : filteredModels.find((item) => item.id === selectedModelId) || filteredModels[0];
  const groups = filteredModels.filter((item) => item.profiles.length > 0);
  const totalProfiles = filteredModels.reduce((sum, item) => sum + item.profiles.length, 0);
  /** 当前视图可见的预设所属模型（全部模式按组，否则单模型） */
  const visibleOwners: ModelAsset[] = allMode ? groups : model ? [model] : [];

  // 卡片排序：指针事件 + 实时重排（原生 HTML5 DnD 在 WebView2 打包版被 Tauri 文件拖放 handler 接管，无法工作）；每个模型组是独立容器，跨组落点不响应；拖动中只改本地预览，松手提交一次
  const reorder = usePointerReorder({ groups: visibleOwners.map((owner) => ({ id: owner.id, items: owner.profiles.map((profile) => profile.id) })), enabled: !selectMode, onDrop: (ownerId, ids) => onReorderProfile(ownerId, [...ids]) });

  useEffect(() => {
    if (!menuProfileId) return;
    const onDocClick = (e: MouseEvent) => {
      if ((e.target as HTMLElement | null)?.closest(".model-menu-wrap")) return;
      setMenuProfileId(null);
    };
    window.addEventListener("click", onDocClick, true);
    return () => window.removeEventListener("click", onDocClick, true);
  }, [menuProfileId]);

  const toggleSelectMode = () => { setSelectMode((value) => !value); setSelectedKeys(new Set()); };
  const selectAll = () => setSelectedKeys(new Set(visibleOwners.flatMap((owner) => owner.profiles.map((profile) => profileKey(owner.id, profile.id)))));
  const toggleSelectedKey = (key: string) => setSelectedKeys((previous) => { const next = new Set(previous); if (next.has(key)) next.delete(key); else next.add(key); return next; });

  /** 选中键还原为 (modelId, profileId) 对，丢弃已不存在的悬空项 */
  const toDeleteItems = () => {
    const items: { modelId: string; profileId: string }[] = [];
    for (const key of selectedKeys) {
      const [ownerId, profileId] = key.split(":");
      if (!models.some((owner) => owner.id === ownerId && owner.profiles.some((profile) => profile.id === profileId))) continue;
      items.push({ modelId: ownerId, profileId });
    }
    return items;
  };

  const handleBulkDelete = () => {
    setConfirmDelete(false);
    void onDeleteProfiles(toDeleteItems());
    setSelectedKeys(new Set());
    setSelectMode(false);
  };

  const freshProfile = (target?: ModelAsset): Profile => {
    if (target && isModelBasalt(target)) {
      const basaltEng = pickBasaltEngine(engines);
      return {
        ...DEFAULT_BASALT_PROFILES[0],
        id: uid("profile"),
        name: t("profile.newName"),
        description: t("profile.newDesc"),
        ...(basaltEng ? { engineId: basaltEng.id } : {}),
      };
    }
    return {
      ...(target && isModelNinfer(target) ? DEFAULT_NINFER_PROFILES[0] : DEFAULT_PROFILES[0]),
      id: uid("profile"),
      name: t("profile.newName"),
      description: t("profile.newDesc"),
    };
  };
  const startCreate = () => {
    setMenuProfileId(null);
    setPickOpen(true);
  };

  /** 智能推荐支持 GGUF 与 NINFER，弹窗内部按格式切换估算模型 */
  const autoModels = models;
  /** 记忆的选择在无模型时退回手动配置，避免记住的智能推荐因列表为空而卡住 */
  const smartPick = pickMode === "smart" && autoModels.length > 0;

  const formatContextShort = (ctx: number) => {
    if (!ctx || ctx <= 0) return "—";
    if (ctx >= 1024 && ctx % 1024 === 0) return `${ctx / 1024}K`;
    if (ctx >= 1024) return `${(ctx / 1024).toFixed(1).replace(/\.0$/, "")}K`;
    return ctx.toLocaleString();
  };

  /** 统一提取各引擎预设的 6 项核心展示信息：KV 精度、上下文、端口、引擎、视觉、投机解码 */
  const resolveProfileSummary = (owner: ModelAsset, profile: Profile) => {
    const boundEngine = profile.engineId ? engines.find((e) => e.id === profile.engineId) : undefined;
    const effectiveEngine = boundEngine ?? engines.find((e) => e.id === activeEngineId);
    const engineType: EngineType = isModelBasalt(owner)
      ? "basalt"
      : isModelNinfer(owner)
        ? (effectiveEngine ? getEngineTypeDisplay(effectiveEngine.engineType, effectiveEngine.path).key : "ninfer")
        : (effectiveEngine ? getEngineTypeDisplay(effectiveEngine.engineType, effectiveEngine.path).key : "llamacpp");

    const isBasalt = engineType === "basalt";
    const isNinfer = engineType === "ninfer" || engineType === "ninfer_kvmem";
    const isPolystrata = engineType === "polystrata" || engineType === "polystrata_kvmem";

    // 1. KV 精度（全引擎统一）
    let kvPrecision: string;
    if (isBasalt) {
      kvPrecision = (profile.kvDtype || "int8").toUpperCase();
    } else if (isNinfer) {
      kvPrecision = (profile.kvDtype || "k8v4").toUpperCase();
    } else if (isPolystrata) {
      kvPrecision = (profile.kvDtype || profile.cacheTypeK || "q8_0").toUpperCase();
    } else {
      const k = (profile.cacheTypeK || "f16").toUpperCase();
      const v = (profile.cacheTypeV || k).toUpperCase();
      kvPrecision = k === v ? k : `${k}/${v}`;
    }

    // 2. 引擎徽章
    let enginePill: { label: string; title: string; warn?: boolean } | null = null;
    if (profile.engineId) {
      enginePill = boundEngine
        ? { label: boundEngine.name, title: t("profile.tipEngine", { name: boundEngine.name }) }
        : { label: t("profile.engineMissing"), title: t("profile.engineMissing"), warn: true };
    } else if (effectiveEngine) {
      enginePill = {
        label: effectiveEngine.name,
        title: t("profile.tipEngine", { name: effectiveEngine.name }),
      };
    }

    // 3. 视觉（仅开启时展示，全引擎统一命名为 Vision / Vision·CPU）
    let visionPill: { label: string; title: string; className?: string } | null = null;
    if (isBasalt) {
      const mode = profile.basaltVision ?? "dynamic";
      if (mode !== "off") {
        const isCpu = mode === "cpu";
        const isGpu = mode === "gpu";
        visionPill = {
          label: isCpu ? "Vision·CPU" : isGpu ? "Vision·GPU" : "Vision",
          title: t("profile.tipVision", {
            value: isCpu ? t("profile.tipVisionCpu") : isGpu ? t("profile.tipVisionGpu") : t("profile.tipVisionDynamic"),
          }),
          className: isCpu ? "cpu-vision-pill" : undefined,
        };
      }
    } else if (isNinfer) {
      if (profile.vision || profile.visionCpu || profile.visionResidency === "cpu") {
        const isCpu = Boolean(profile.visionCpu || profile.visionResidency === "cpu");
        visionPill = {
          label: isCpu ? "Vision·CPU" : "Vision",
          title: t("profile.tipVision", {
            value: isCpu ? t("profile.tipVisionCpu") : t("profile.tipVisionEnabled"),
          }),
          className: isCpu ? "cpu-vision-pill" : undefined,
        };
      }
    } else if (profile.mmprojPath?.trim()) {
      const isCpu = Boolean(profile.noMmprojOffload || profile.visionResidency === "cpu" || profile.visionCpu);
      const mmFile = fileName(profile.mmprojPath);
      visionPill = {
        label: isCpu ? "Vision·CPU" : "Vision",
        title: t("profile.tipVision", {
          value: isCpu ? t("profile.tipVisionFileCpu", { file: mmFile }) : mmFile,
        }),
        className: isCpu ? "cpu-vision-pill" : undefined,
      };
    }

    // 4. 投机解码（仅开启时展示，全引擎统一口径）
    let specPill: { label: string; title: string } | null = null;
    if (isBasalt) {
      const drafter = profile.basaltDrafter ?? "auto";
      if (drafter !== "off") {
        const label =
          drafter === "auto" ? "Spec"
            : drafter === "dflash2" ? "DFlash2"
              : drafter.toUpperCase();
        specPill = {
          label,
          title: t("profile.tipSpec", {
            value: drafter === "auto" ? t("profile.tipSpecAuto") : label,
          }),
        };
      }
    } else if (isNinfer) {
      if (profile.specMtp ?? true) {
        const kind = profile.ninferSpecType ?? "mtp";
        const label = kind === "dflash2" ? "DFlash2" : kind === "dflash" ? "DFlash" : "MTP";
        specPill = { label, title: t("profile.tipSpec", { value: label }) };
      }
    } else {
      const specMode = profile.specType ?? (profile.mtp ? (profile.mtpDraftPath?.trim() ? "draft" : "mtp") : "none");
      if (specMode !== "none") {
        const label =
          specMode === "mtp" ? "MTP"
            : specMode === "dmtp" ? "DMTP"
              : specMode === "dflash" ? "DFlash"
                : "Draft";
        const specValue =
          specMode === "draft"
            ? (profile.mtpDraftPath?.trim()
                ? t("profile.tipSpecDraftFile", { file: fileName(profile.mtpDraftPath) })
                : t("profile.tipSpecDraft"))
            : label;
        specPill = {
          label,
          title: t("profile.tipSpec", { value: specValue }),
        };
      }
    }

    return {
      kvPrecision,
      contextShort: formatContextShort(profile.contextSize),
      contextFull: profile.contextSize.toLocaleString(),
      port: String(profile.port),
      endpoint: `${profile.host}:${profile.port}`,
      enginePill,
      visionPill,
      specPill,
    };
  };

  const renderProfileFlags = (summary: ReturnType<typeof resolveProfileSummary>, compact = false) => (
    <div className={cn("profile-flags", compact && "compact")}>
      {summary.enginePill ? (
        <span
          className={cn("feature-pill engine-pill", summary.enginePill.warn && "warn")}
          title={summary.enginePill.title}
        >
          {summary.enginePill.warn ? <AlertTriangle size={10} /> : <Cpu size={10} />}
          {summary.enginePill.label}
        </span>
      ) : null}
      {summary.visionPill ? (
        <span className={cn("feature-pill", summary.visionPill.className)} title={summary.visionPill.title}>
          {summary.visionPill.label}
        </span>
      ) : null}
      {summary.specPill ? (
        <span className="feature-pill" title={summary.specPill.title}>
          {summary.specPill.label}
        </span>
      ) : null}
    </div>
  );

  const profileCard = (owner: ModelAsset, profile: Profile, index: number) => {
    const isDefault = owner.defaultProfileId === profile.id;
    const key = profileKey(owner.id, profile.id);
    const isSelected = selectedKeys.has(key);
    const isDragging = reorder.dragId?.itemId === profile.id && reorder.dragId.groupId === owner.id;
    const isMenuOpen = menuProfileId === profile.id;
    const summary = resolveProfileSummary(owner, profile);
    return (
      <article
        key={key}
        {...reorder.cardProps(owner.id, profile.id)}
        className={cn(
          "profile-card",
          isDefault && "default",
          selectMode && "selecting",
          isSelected && "selected",
          isDragging && "dragging",
          isMenuOpen && "menu-open"
        )}
        onClick={selectMode ? () => toggleSelectedKey(key) : undefined}
      >
        {isDefault && (
          <span className="corner-flag">
            <Star size={10} fill="currentColor" />
          </span>
        )}
        <span className={cn("card-select-check", isSelected && "checked")} aria-hidden="true">
          <Check size={13} strokeWidth={2.5} />
        </span>
        <div className="profile-card-head">
          <div>
            <h3>{profile.name}</h3>
            <p title={profile.description}>{profile.description}</p>
          </div>
          <div className="model-menu-wrap" onClick={(event) => event.stopPropagation()}>
            <button className="ghost-icon" onClick={() => setMenuProfileId(menuProfileId === profile.id ? null : profile.id)}>
              <MoreHorizontal size={18} />
            </button>
            {menuProfileId === profile.id && (
              <div className="context-menu">
                <button onClick={() => { onSetDefault(owner.id, profile.id); setMenuProfileId(null); }}>
                  <Star size={14} />{isDefault ? t("card.unsetDefault") : t("card.setDefault")}
                </button>
                <button className="danger" onClick={() => { onDelete(owner.id, profile.id); setMenuProfileId(null); }}>
                  <Trash2 size={14} />{t("confirmDeleteLabel")}
                </button>
              </div>
            )}
          </div>
        </div>
        <div className="profile-stat-grid">
          <div title={`${t("statKvPrecision")}: ${summary.kvPrecision}`}>
            <span>{t("statKvPrecision")}</span>
            <strong>{summary.kvPrecision}</strong>
          </div>
          <div title={`${t("statContext")}: ${summary.contextFull}`}>
            <span>{t("statContext")}</span>
            <strong>{summary.contextShort}</strong>
          </div>
          <div title={summary.endpoint}>
            <span>{t("statPort")}</span>
            <strong>{summary.port}</strong>
          </div>
        </div>
        {renderProfileFlags(summary, false)}
        <div className="profile-card-actions" onClick={(event) => event.stopPropagation()}>
          <button className="secondary-button settings-action-btn" onClick={() => { setMenuProfileId(null); onEdit(owner.id, profile); }}>
            <Pencil size={14} />{t("editProfileAction")}
          </button>
          <button className="secondary-button settings-action-btn" onClick={() => { setMenuProfileId(null); onDuplicate(owner.id, profile); }}>
            <Copy size={14} />{t("duplicate")}
          </button>
        </div>
      </article>
    );
  };

  const profileRow = (owner: ModelAsset, profile: Profile, index: number) => {
    const isDefault = owner.defaultProfileId === profile.id;
    const key = profileKey(owner.id, profile.id);
    const isSelected = selectedKeys.has(key);
    const isDragging = reorder.dragId?.itemId === profile.id && reorder.dragId.groupId === owner.id;
    const isMenuOpen = menuProfileId === profile.id;
    const summary = resolveProfileSummary(owner, profile);
    return (
      <article
        key={key}
        {...reorder.cardProps(owner.id, profile.id)}
        className={cn(
          "profile-row",
          isDefault && "default",
          selectMode && "selecting",
          isSelected && "selected",
          isDragging && "dragging",
          isMenuOpen && "menu-open"
        )}
        onClick={selectMode ? () => toggleSelectedKey(key) : undefined}
      >
        <span className={cn("card-select-check", isSelected && "checked")} aria-hidden="true">
          <Check size={13} strokeWidth={2.5} />
        </span>
        <div className="profile-row-identity">
          <div className={cn("profile-row-num", ACCENTS[index % ACCENTS.length])}>
            {isDefault && (
              <span className="model-symbol-star" title={t("card.defaultBadge")}>
                <Star size={8} fill="currentColor" />
              </span>
            )}
            {String(index + 1).padStart(2, "0")}
          </div>
          <div className="profile-row-text">
            <div className="profile-row-name-line">
              <h3>{profile.name}</h3>
            </div>
            {profile.description && <p title={profile.description}>{profile.description}</p>}
          </div>
        </div>
        <div className="profile-row-specs">
          <div className="profile-row-stat-pills">
            <span title={`${t("statKvPrecision")}: ${summary.kvPrecision}`}>
              <MemoryStick size={12} />
              <strong>{summary.kvPrecision}</strong>
            </span>
            <span title={`${t("statContext")}: ${summary.contextFull}`}>
              <Gauge size={12} />
              <strong>{summary.contextShort}</strong>
            </span>
            <span className="profile-host-pill" title={summary.endpoint}>
              <i className="host-dot" />
              <strong>{summary.port}</strong>
            </span>
          </div>
          {renderProfileFlags(summary, true)}
        </div>
        <div className="profile-row-actions" onClick={(event) => event.stopPropagation()}>
          <button className="secondary-button compact settings-action-btn" onClick={() => { setMenuProfileId(null); onEdit(owner.id, profile); }}>
            <Pencil size={13} />{t("editProfileAction")}
          </button>
          <button className="secondary-button compact settings-action-btn icon-only" onClick={() => { setMenuProfileId(null); onDuplicate(owner.id, profile); }} title={t("duplicate")}>
            <Copy size={13} />
          </button>
          <div className="model-menu-wrap">
            <button className="ghost-icon" onClick={() => setMenuProfileId(menuProfileId === profile.id ? null : profile.id)}>
              <MoreHorizontal size={18} />
            </button>
            {menuProfileId === profile.id && (
              <div className="context-menu">
                <button onClick={() => { onSetDefault(owner.id, profile.id); setMenuProfileId(null); }}>
                  <Star size={14} />{isDefault ? t("card.unsetDefault") : t("card.setDefault")}
                </button>
                <button className="danger" onClick={() => { onDelete(owner.id, profile.id); setMenuProfileId(null); }}>
                  <Trash2 size={14} />{t("confirmDeleteLabel")}
                </button>
              </div>
            )}
          </div>
        </div>
      </article>
    );
  };

  /** 渲染某模型的预设卡：顺序跟随拖动中的实时预览；编号随当前位置走 */
  const renderProfiles = (owner: ModelAsset) => {
    const byId = new Map(owner.profiles.map((profile) => [profile.id, profile]));
    const ids = reorder.groups.find((group) => group.id === owner.id)?.items ?? [];
    return (
      <>
        {ids.map((id, index) => {
          const profile = byId.get(id);
          return profile ? (viewMode === "list" ? profileRow(owner, profile, index) : profileCard(owner, profile, index)) : null;
        })}
      </>
    );
  };

  return (
    <>
      <div className="profile-model-bar">
        <div className="profile-bar-filters">
          <div className="profile-bar-filter">
            <label>{t("explore.formatFilterTitle") || "格式"}</label>
            <select
              className={cn("explore-format-select", formatFilter)}
              value={formatFilter}
              onChange={(event) => {
                setMenuProfileId(null);
                setSelectedKeys(new Set());
                handleFormatFilterChange(event.target.value as "all" | "gguf" | "ninfer" | "basalt");
                setSelectedModelId(ALL_MODELS);
              }}
            >
              <option value="all">{t("explore.formatAll") || "全部"}</option>
              <option value="gguf">GGUF</option>
              <option value="ninfer">NINFER</option>
              <option value="basalt">BASALT</option>
            </select>
          </div>
          <div className="profile-bar-filter">
            <label>{t("filterLabel")}</label>
            <select
              value={allMode ? ALL_MODELS : model?.id || ""}
              onChange={(event) => {
                setMenuProfileId(null);
                setSelectedKeys(new Set());
                setSelectedModelId(event.target.value);
              }}
              disabled={!filteredModels.length}
            >
              <option key="all" value={ALL_MODELS}>
                {t("allModels")} ({filteredModels.length})
              </option>
              {filteredModels.map((item) => {
                const basalt = isModelBasalt(item);
                const ninfer = isModelNinfer(item);
                return (
                  <option key={item.id} value={item.id}>
                    [{basalt ? "BASALT" : ninfer ? "NINFER" : "GGUF"}] {modelTitle(item)}
                  </option>
                );
              })}
            </select>
          </div>
        </div>
        <div className="profile-bar-actions">
          <div className="view-mode-toggle" role="group" aria-label="View mode">
            <button
              type="button"
              className={cn("view-mode-btn", viewMode === "grid" && "active")}
              title={t("viewMode.grid")}
              aria-label={t("viewMode.grid")}
              onClick={() => handleViewModeChange("grid")}
            >
              <LayoutGrid size={15} />
            </button>
            <button
              type="button"
              className={cn("view-mode-btn", viewMode === "list" && "active")}
              title={t("viewMode.list")}
              aria-label={t("viewMode.list")}
              onClick={() => handleViewModeChange("list")}
            >
              <List size={15} />
            </button>
          </div>
          <button className={cn("secondary-button settings-action-btn", selectMode && "active")} onClick={toggleSelectMode}>
            <ListChecks size={15} />{selectMode ? t("exitBulk") : t("bulkManage")}
          </button>
          <button className="primary-button settings-action-btn" onClick={startCreate} disabled={!models.length} title={!models.length ? t("needModelFirst") : undefined}>
            <Plus size={16} />{t("newProfile")}
          </button>
        </div>
      </div>

      {selectMode && selectedKeys.size > 0 && (
        <div className="bulk-bar">
          <span>{t("bulkSelectedPrefix")}<strong>{selectedKeys.size}</strong>{t("profiles.unit")}</span>
          <button className="text-button" onClick={selectAll}>{t("selectAll")}</button>
          <div className="bulk-spacer" />
          <button className="secondary-button compact settings-action-btn" disabled={!selectedKeys.size} onClick={() => setSelectedKeys(new Set())}>{t("clearSelection")}</button>
          <button className="danger-button settings-action-btn" disabled={!selectedKeys.size} onClick={() => setConfirmDelete(true)}><Trash2 size={14} />{t("deleteSelected", { count: selectedKeys.size })}</button>
        </div>
      )}

      {allMode ? (
        totalProfiles ? (
          <div className="profile-groups">
            {groups.map((owner) => {
              const ownerIsBasalt = isModelBasalt(owner);
              const ownerIsNinfer = !ownerIsBasalt && isModelNinfer(owner);
              const ownerFmt = ownerIsBasalt ? "basalt" : ownerIsNinfer ? "ninfer" : "gguf";
              const ownerFmtLabel = ownerIsBasalt ? "BASALT" : ownerIsNinfer ? "NINFER" : "GGUF";
              return (
                <section key={owner.id} className="profile-group">
                  <div className={cn("profile-group-head", ownerFmt)}>
                    <div className="profile-group-title-row">
                      <h3>{modelTitle(owner)}</h3>
                      <span className={cn("hf-format-pill", ownerFmt)}>
                        {ownerFmtLabel}
                      </span>
                    </div>
                    <span className="profile-group-count">{owner.profiles.length} {t("profiles.unit")}</span>
                  </div>
                  <section className={viewMode === "list" ? "profiles-list" : "profiles-grid"}>
                    {renderProfiles(owner)}
                  </section>
                </section>
              );
            })}
          </div>
        ) : (
          <div className="empty-state">
            <div><Plus size={26} /></div>
            <h3>{t("emptyAllTitle")}</h3>
            <p>{filteredModels.length ? t("emptyAllDescHasModels") : t("emptyAllDescNoModels")}</p>
          </div>
        )
      ) : model ? (
        (() => {
          const singleIsBasalt = isModelBasalt(model);
          const singleIsNinfer = !singleIsBasalt && isModelNinfer(model);
          const singleFmt = singleIsBasalt ? "basalt" : singleIsNinfer ? "ninfer" : "gguf";
          const singleFmtLabel = singleIsBasalt ? "BASALT" : singleIsNinfer ? "NINFER" : "GGUF";
          return (
        <>
          <div className={cn("profile-group-head", singleFmt)}>
            <div className="profile-group-title-row">
              <h3>{modelTitle(model)}</h3>
              <span className={cn("hf-format-pill", singleFmt)}>
                {singleFmtLabel}
              </span>
            </div>
            <span className="profile-group-count">{model.profiles.length} {t("profiles.unit")}</span>
          </div>
          {model.profiles.length ? (
            <section className={viewMode === "list" ? "profiles-list" : "profiles-grid"}>
              {renderProfiles(model)}
            </section>
          ) : (
            <div className="empty-state">
              <div><Plus size={26} /></div>
              <h3>{t("emptyModelTitle")}</h3>
              <p>{t("emptyModelDesc", { name: modelTitle(model) })}</p>
              <button className="secondary-button settings-action-btn" onClick={startCreate}>
                <Plus size={16} />{t("newProfile")}
              </button>
            </div>
          )}
        </>
          );
        })()
      ) : (
        <div className="empty-state">
          <div><Plus size={26} /></div>
          <h3>{t("emptyAllTitle")}</h3>
          <p>{t("emptyAllDescNoModels")}</p>
        </div>
      )}

      {pickOpen && (
        <div className="modal-backdrop" onClick={(event) => event.target === event.currentTarget && setPickOpen(false)}>
          <div className="confirm-modal pick-model-modal">
            <header>
              <h2>{t("pickModalTitle")}</h2>
              <button className="ghost-icon" aria-label={t("ariaClose")} onClick={() => setPickOpen(false)}>
                <X size={18} />
              </button>
            </header>
            <div className="pick-modes" role="radiogroup" aria-label={t("pickModalTitle")}>
              <button
                type="button"
                role="radio"
                aria-checked={!smartPick}
                className={cn("pick-mode", !smartPick && "active")}
                onClick={() => handlePickModeChange("manual")}
              >
                <span className="pick-mode-head">
                  <Pencil size={13} />{t("autoProfile.tabManual")}
                </span>
                <span className="pick-mode-desc">{t("autoProfile.pickManualDesc")}</span>
              </button>
              <button
                type="button"
                role="radio"
                aria-checked={smartPick}
                className={cn("pick-mode", smartPick && "active", !autoModels.length && "disabled")}
                disabled={!autoModels.length}
                title={autoModels.length ? undefined : t("autoProfile.needModels")}
                onClick={() => handlePickModeChange("smart")}
              >
                <span className="pick-mode-head">
                  <Sparkles size={13} />{t("autoProfile.button")}
                </span>
                <span className="pick-mode-desc">{t("autoProfile.pickSmartDesc")}</span>
              </button>
            </div>
            <div className="pick-model-list">
              {(smartPick ? autoModels : filteredModels.length ? filteredModels : models).map((item) => {
                const basalt = isModelBasalt(item);
                const ninfer = isModelNinfer(item);
                const fmt = basalt ? "basalt" : ninfer ? "ninfer" : "gguf";
                const fmtLabel = basalt ? "BASALT" : ninfer ? "NINFER" : "GGUF";
                return (
                  <button
                    key={item.id}
                    className={cn("pick-model-item", fmt)}
                    onClick={() => {
                      setPickOpen(false);
                      if (smartPick) setAutoTargetId(item.id);
                      else onEdit(item.id, freshProfile(item));
                    }}
                  >
                    <div className="pick-model-item-left">
                      <ModelFormatBadge format={fmt} compact />
                      <div className="pick-model-item-info">
                        <strong>{modelTitle(item)}</strong>
                        <small title={item.path}>{fileName(item.path)}</small>
                      </div>
                    </div>
                    <div className="pick-model-item-right">
                      <span className={cn("hf-format-pill", fmt)}>
                        {fmtLabel}
                      </span>
                      <span>{item.quantization || item.architecture?.toUpperCase() || fmtLabel}</span>
                    </div>
                  </button>
                );
              })}
            </div>
            <footer>
              <button className="secondary-button" onClick={() => setPickOpen(false)}>
                {t("cancel")}
              </button>
            </footer>
          </div>
        </div>
      )}

      {autoModel && (
        <AutoProfileModal
          model={autoModel}
          baseProfile={autoModel.profiles[0] ?? (isModelBasalt(autoModel) ? DEFAULT_BASALT_PROFILES[0] : isModelNinfer(autoModel) ? DEFAULT_NINFER_PROFILES[0] : DEFAULT_PROFILES[0])}
          engines={engines}
          hasDefaultProfile={Boolean(autoModel.defaultProfileId)}
          onClose={() => setAutoTargetId(null)}
          onGenerate={(profiles, defaultProfileId) => {
            onCreateProfiles(autoModel.id, profiles, { defaultProfileId });
            setAutoTargetId(null);
          }}
        />
      )}

      {confirmDelete && (
        <ConfirmModal
          title={t("confirm.deleteProfilesTitle")}
          description={<>{t("confirm.deleteProfilesPre")}<strong>{selectedKeys.size}</strong>{t("confirm.deleteProfilesMid")}</>}
          onConfirm={handleBulkDelete}
          onClose={() => setConfirmDelete(false)}
        />
      )}
    </>
  );
}
