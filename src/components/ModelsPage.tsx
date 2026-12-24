import { AlertTriangle, Box, Check, ChevronDown, Database, Gauge, Globe, HardDrive, Layers3, LayoutGrid, Link2, List, ListChecks, Loader2, MemoryStick, MoreHorizontal, PenLine, Pencil, Play, Plus, Power, Search, SlidersHorizontal, Star, Tag, Trash2, Zap } from "lucide-react";
import { memo, useEffect, useRef, useState } from "react";
import { useI18n } from "../i18n";
import { usePointerReorder, type CardHandlers } from "../hooks/usePointerReorder";
import type { LinkSplitShardResult, UnlinkSplitShardResult } from "../tauri";
import type { AppConfig, EngineType, LlamaEngine, ModelAsset, Profile, ServerStatus } from "../types";
import { cn, fileName, formatBytes, getEngineTypeDisplay, modelTitle } from "../utils";
import ConfirmModal from "./ConfirmModal";
import ModelTagModal from "./ModelTagModal";
import LanAccessModal from "./LanAccessModal";
import SplitShardModal from "./SplitShardModal";
import { ModelFormatBadge } from "./ModelFormatBadge";

interface Props {
  config: AppConfig; models: ModelAsset[]; status: ServerStatus; selectedProfiles: Record<string, string>; busy: boolean; serviceStarting?: boolean; startingModelId?: string | null; query: string; onQuery: (value: string) => void;
  onAddModel: () => void; onSelectProfile: (modelId: string, profileId: string) => void; onStart: (model: ModelAsset) => void; onStop: () => void;
  onEditProfile: (model: ModelAsset, profile: Profile) => void; onAddProfile: (model: ModelAsset) => void; onRenameModel: (modelId: string, displayName: string) => void;
  onUpdateModelTags: (modelId: string, quantization: string, tags: string[], nextPool?: string[]) => void;
  onSetDefaultModel: (modelId: string) => void;
  onLinkSplitShard: (modelId: string, partIndex: number, sourcePath: string, options?: { overwrite?: boolean; allowCopyFallback?: boolean }) => Promise<LinkSplitShardResult>;
  onUnlinkSplitShard: (modelId: string, partIndex: number) => Promise<UnlinkSplitShardResult>;
  onSetModelPlePath: (modelId: string, plePath: string | null) => Promise<void>;
  onReorderModel: (orderedIds: string[]) => void; onDeleteMultipleModels: (ids: string[], deleteFiles?: boolean) => Promise<boolean>;
  onOpenProfiles: () => void; menuModelId: string | null; onMenuModel: (id: string | null) => void; onRemoveModel: (id: string, deleteFiles?: boolean) => Promise<boolean>;
  /** 下载完成后刚导入的模型 id（卡片显示「刚刚导入」Badge） */
  justImportedIds: Set<string>;
  onToast?: (msg: string) => void;
}

const ModelsPage = memo(function ModelsPage(props: Props) {
  const { t } = useI18n();
  const totalBytes = props.config.models.reduce((sum, model) => sum + model.sizeBytes, 0);
  const profileCount = props.config.models.reduce((sum, model) => sum + model.profiles.length, 0);
  /** 批量选择模式与拖拽排序状态 */
  const [selectMode, setSelectMode] = useState(false);
  const [selectedIds, setSelectedIds] = useState<Set<string>>(new Set());
  const [removeConfirm, setRemoveConfirm] = useState<{
    models: ModelAsset[];
    bulk: boolean;
    deleteFiles: boolean;
  } | null>(null);
  const [removing, setRemoving] = useState(false);
  const [tagModalModel, setTagModalModel] = useState<ModelAsset | null>(null);
  const [splitModalModelId, setSplitModalModelId] = useState<string | null>(null);
  const [lanModalTarget, setLanModalTarget] = useState<{ model: ModelAsset; profile?: Profile } | null>(null);
  /** 视图模式：卡片网格 / 紧凑列表（本地持久化） */
  const [viewMode, setViewMode] = useState<"grid" | "list">(() => {
    try {
      const saved = localStorage.getItem("cookllm_models_view_mode");
      if (saved === "list" || saved === "grid") return saved;
    } catch { }
    return "grid";
  });
  const handleViewModeChange = (mode: "grid" | "list") => {
    setViewMode(mode);
    try {
      localStorage.setItem("cookllm_models_view_mode", mode);
    } catch { }
  };
  /** Ctrl+K 聚焦搜索框（Windows/通用快捷键，替代 macOS 的 ⌘K） */
  const searchRef = useRef<HTMLInputElement>(null);
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "k") {
        event.preventDefault();
        searchRef.current?.focus();
        searchRef.current?.select();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);
  // 卡片排序：指针事件 + 实时重排（原生 HTML5 DnD 在 WebView2 打包版被 Tauri 文件拖放 handler 接管，无法工作）；拖动中只改本地预览，松手提交一次
  const reorder = usePointerReorder({ groups: [{ id: "models", items: props.models.map((item) => item.id) }], enabled: !selectMode, onDrop: (_groupId, ids) => props.onReorderModel([...ids]) });
  /** 渲染顺序：拖动中为实时预览，空闲时即数据源顺序 */
  const modelOrder = reorder.groups[0].items;
  const modelById = new Map(props.models.map((item) => [item.id, item]));
  /** 有模型但被搜索过滤清空 → 空态文案区别于「仓库为空」 */
  const searching = props.query.trim().length > 0 && props.config.models.length > 0;

  useEffect(() => {
    if (!props.menuModelId) return;
    const onDocClick = (e: MouseEvent) => {
      if ((e.target as HTMLElement | null)?.closest(".model-menu-wrap")) return;
      props.onMenuModel(null);
    };
    window.addEventListener("click", onDocClick, true);
    return () => window.removeEventListener("click", onDocClick, true);
  }, [props.menuModelId, props.onMenuModel]);

  const toggleSelectMode = () => { setSelectMode((value) => !value); setSelectedIds(new Set()); };
  const selectAll = () => setSelectedIds(new Set(props.models.map((model) => model.id)));
  const toggleSelected = (id: string) => setSelectedIds((previous) => { const next = new Set(previous); if (next.has(id)) next.delete(id); else next.add(id); return next; });

  const requestRemoveModels = (modelsToRemove: ModelAsset[], bulk: boolean) => {
    if (!modelsToRemove.length) return;
    const hasRunning = modelsToRemove.some((m) => props.status.modelId === m.id);
    if (hasRunning) {
      props.onToast?.(t(bulk ? "toast.runningSelectedModels" : "toast.stopFirst"));
      return;
    }
    setRemoveConfirm({ models: modelsToRemove, bulk, deleteFiles: false });
  };

  const handleConfirmRemove = async () => {
    if (!removeConfirm || removing) return;
    setRemoving(true);
    try {
      const ids = removeConfirm.models.map((m) => m.id);
      const ok = removeConfirm.models.length === 1 && !removeConfirm.bulk
        ? await props.onRemoveModel(ids[0], removeConfirm.deleteFiles)
        : await props.onDeleteMultipleModels(ids, removeConfirm.deleteFiles);
      if (ok) {
        if (removeConfirm.bulk) {
          setSelectedIds(new Set());
          setSelectMode(false);
        }
        setRemoveConfirm(null);
      }
    } finally {
      setRemoving(false);
    }
  };

  /** 打开局域网接入弹窗：运行中优先展示实际生效的运行预设，而非卡片上选中的预设 */
  const handleOpenLanAccess = (model: ModelAsset, selectedProfile?: Profile) => {
    const isCurrentRunning = props.status.running && props.status.modelId === model.id;
    const runningProfile = isCurrentRunning && props.status.profileId
      ? model.profiles.find((profile) => profile.id === props.status.profileId)
      : undefined;
    setLanModalTarget({ model, profile: runningProfile || selectedProfile });
  };

  return <>
    <div className="models-toolbar">
      <div className="models-toolbar-left">
        <label className="search-box" title={t("searchShortcutHint")}><Search size={14} /><input ref={searchRef} value={props.query} onChange={(e) => props.onQuery(e.target.value)} placeholder={t("searchPlaceholder")} /><kbd>Ctrl+K</kbd></label>
        {searching ? (
          <span className="models-filter-badge">{t("resultsCount", { count: props.models.length })}</span>
        ) : (
          <div className="models-toolbar-stats">
            <span title={t("models.tooltipAssets")}><Database size={13} /><strong>{props.config.models.length}</strong>{t("models.unitModels")}</span>
            <span className="stat-sep" aria-hidden="true">·</span>
            <span title={t("tooltipDiskUsage")}><HardDrive size={13} /><strong>{formatBytes(totalBytes)}</strong></span>
            <span className="stat-sep" aria-hidden="true">·</span>
            <span className="stat-clickable" title={t("manageProfiles")} onClick={props.onOpenProfiles}><SlidersHorizontal size={13} /><strong>{profileCount}</strong>{t("profiles.unit")}</span>
          </div>
        )}
      </div>
      <div className="models-toolbar-actions">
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
        <button className={cn("secondary-button", selectMode && "active")} onClick={toggleSelectMode}><ListChecks size={15} />{selectMode ? t("exitBulk") : t("bulkManage")}</button>
        <button className="primary-button" onClick={props.onAddModel}><Plus size={16} />{t("addModel")}</button>
      </div>
    </div>
    {selectMode && selectedIds.size > 0 && <div className="bulk-bar"><span>{t("bulkSelectedPrefix")}<strong>{selectedIds.size}</strong>{t("models.unitModels")}</span><button className="text-button" onClick={selectAll}>{t("selectAll")}</button><div className="bulk-spacer" /><button className="secondary-button compact" disabled={!selectedIds.size} onClick={() => setSelectedIds(new Set())}>{t("clearSelection")}</button><button className="danger-button" disabled={!selectedIds.size} onClick={() => requestRemoveModels(props.config.models.filter((m) => selectedIds.has(m.id)), true)}><Trash2 size={14} />{t("deleteSelected", { count: selectedIds.size })}</button></div>}
    {props.models.length ? <section className={viewMode === "list" ? "model-list" : "model-grid"}>{modelOrder.map((id) => {
      const model = modelById.get(id);
      if (!model) return null;
      const selectedProf = model.profiles.find((p) => p.id === props.selectedProfiles[model.id]) || model.profiles[0];
      const isThisModelRunning = props.status.running && props.status.modelId === model.id;
      const isThisModelStarting = Boolean(
        (props.serviceStarting || (props.busy && props.startingModelId === model.id)) &&
        (props.startingModelId ? props.startingModelId === model.id : isThisModelRunning)
      );
      const itemProps: ModelItemProps = {
        model,
        profiles: model.profiles,
        engines: props.config.engines ?? [],
        activeEngineId: props.config.activeEngineId,
        selectedProfileId: props.selectedProfiles[model.id],
        isDefaultModel: model.id === props.config.preferredModelId,
        isRunning: isThisModelRunning,
        isStarting: isThisModelStarting,
        busy: props.busy || Boolean(props.serviceStarting),
        menuOpen: props.menuModelId === model.id,
        onMenu: () => props.onMenuModel(props.menuModelId === model.id ? null : model.id),
        onSelectProfile: (profileId) => props.onSelectProfile(model.id, profileId),
        onStart: () => props.onStart(model),
        onStop: props.onStop,
        onEditProfile: props.onEditProfile,
        onAddProfile: props.onAddProfile,
        onRenameModel: props.onRenameModel,
        onOpenTagModal: () => setTagModalModel(model),
        onOpenSplitModal: () => setSplitModalModelId(model.id),
        onSetDefaultModel: props.onSetDefaultModel,
        onRemove: () => requestRemoveModels([model], false),
        selectMode,
        isSelected: selectedIds.has(model.id),
        isJustImported: props.justImportedIds.has(model.id),
        isDragging: reorder.dragId?.itemId === model.id,
        cardHandlers: reorder.cardProps("models", id),
        onToggleSelect: () => toggleSelected(model.id),
        onOpenApiAccess: () => handleOpenLanAccess(model, selectedProf)
      };
      return viewMode === "list" ? <ModelRow key={id} {...itemProps} /> : <ModelCard key={id} {...itemProps} />;
    })}</section> : <div className="empty-state">{searching ? <><div><Search size={28} /></div><h3>{t("noMatchTitle")}</h3><p>{t("noMatchDesc", { query: props.query.trim() })}</p><div className="empty-actions"><button className="secondary-button" onClick={() => props.onQuery("")}>{t("clearSearch")}</button></div></> : <><div><Box size={28} /></div><h3>{t("emptyModelsTitle")}</h3><p>{t("emptyModelsDesc")}</p><div className="empty-actions"><button className="secondary-button" onClick={props.onAddModel}><Plus size={16} />{t("addModel")}</button></div></>}</div>}
    {removeConfirm && (() => {
      const isSingle = removeConfirm.models.length === 1 && !removeConfirm.bulk;
      const single = removeConfirm.models[0];
      const totalRemoveBytes = removeConfirm.models.reduce((sum, item) => sum + item.sizeBytes, 0);
      const totalPartsCount = removeConfirm.models.reduce(
        (sum, item) => sum + (item.splitInfo?.found ? item.splitInfo.found : 1),
        0,
      );
      return (
        <ConfirmModal
          title={isSingle ? t("confirm.removeModelTitle") : t("confirm.removeModelsTitle")}
          confirmLabel={
            removing
              ? t("confirm.removing")
              : removeConfirm.deleteFiles
                ? t("confirm.removeAndDeleteFiles")
                : t("confirm.removeOnly")
          }
          confirmDisabled={removing}
          description={
            <>
              <div>
                {isSingle ? (
                  <>
                    {t("confirm.removeModelPre")}
                    <strong>{modelTitle(single)}</strong>
                    {t("confirm.removeModelPost")}
                  </>
                ) : (
                  <>
                    {t("confirm.removeModelsPre")}
                    <strong>{removeConfirm.models.length}</strong>
                    {t("confirm.removeModelsMid")}
                  </>
                )}
              </div>
              <label className={cn("confirm-delete-files-opt", removeConfirm.deleteFiles && "checked")}>
                <input
                  type="checkbox"
                  checked={removeConfirm.deleteFiles}
                  disabled={removing}
                  onChange={(e) =>
                    setRemoveConfirm((prev) =>
                      prev ? { ...prev, deleteFiles: e.target.checked } : prev,
                    )
                  }
                />
                <div>
                  <strong>{t("confirm.deleteFilesLabel")}</strong>
                  <span>
                    {t("confirm.deleteFilesHint", {
                      size: formatBytes(totalRemoveBytes),
                    })}
                  </span>
                </div>
              </label>
              {removeConfirm.deleteFiles && (
                <p className="confirm-delete-files-warn">
                  {isSingle
                    ? single.splitInfo && single.splitInfo.found > 1
                      ? t("confirm.deleteFilesWarnSplit", {
                          file: fileName(single.path),
                          count: single.splitInfo.found,
                        })
                      : t("confirm.deleteFilesWarnSingle", {
                          file: fileName(single.path),
                        })
                    : t("confirm.deleteFilesWarnMulti", {
                        models: removeConfirm.models.length,
                        files: totalPartsCount,
                      })}
                </p>
              )}
            </>
          }
          onConfirm={() => void handleConfirmRemove()}
          onClose={() => setRemoveConfirm(null)}
        />
      );
    })()}
    {tagModalModel && (
      <ModelTagModal
        model={tagModalModel}
        tagPool={props.config.customTags}
        onClose={() => setTagModalModel(null)}
        onSave={(quant, tags, nextPool) => {
          props.onUpdateModelTags(tagModalModel.id, quant, tags, nextPool);
          setTagModalModel(null);
        }}
      />
    )}
    {splitModalModelId && (() => {
      const targetModel = props.config.models.find((item) => item.id === splitModalModelId);
      if (!targetModel) return null;
      return (
        <SplitShardModal
          model={targetModel}
          modelsDir={props.config.modelsDir}
          isRunning={props.status.running && props.status.modelId === targetModel.id}
          onSetPlePath={props.onSetModelPlePath}
          onLinkShard={props.onLinkSplitShard}
          onUnlinkShard={props.onUnlinkSplitShard}
          onClose={() => setSplitModalModelId(null)}
        />
      );
    })()}
    {lanModalTarget && (
      <LanAccessModal
        isOpen={Boolean(lanModalTarget)}
        onClose={() => setLanModalTarget(null)}
        model={lanModalTarget.model}
        profile={lanModalTarget.profile}
        port={props.status.running && props.status.modelId === lanModalTarget.model.id ? (props.status.port || lanModalTarget.profile?.port || 9931) : (lanModalTarget.profile?.port || 9931)}
        isRunning={props.status.running && props.status.modelId === lanModalTarget.model.id}
        onToast={props.onToast}
      />
    )}
  </>;
});

export default ModelsPage;

interface ModelItemProps {
  model: ModelAsset; profiles: Profile[]; engines: LlamaEngine[]; activeEngineId?: string; selectedProfileId?: string; isDefaultModel: boolean; isRunning: boolean; isStarting: boolean; busy: boolean; menuOpen: boolean;
  onMenu: () => void; onSelectProfile: (id: string) => void; onStart: () => void; onStop: () => void; onEditProfile: (model: ModelAsset, profile: Profile) => void; onAddProfile: (model: ModelAsset) => void;
  onRenameModel: (modelId: string, displayName: string) => void; onOpenTagModal: () => void; onOpenSplitModal: () => void; onSetDefaultModel: (modelId: string) => void; onRemove: () => void;
  selectMode: boolean; isSelected: boolean; isJustImported: boolean; isDragging: boolean; cardHandlers: CardHandlers;
  onToggleSelect: () => void;
  onOpenApiAccess: () => void;
}

function resolveModelPreviewPills(
  isBasalt: boolean,
  isNinfer: boolean,
  selected: Profile | undefined,
  engines: LlamaEngine[],
  activeEngineId: string | undefined,
  t: ReturnType<typeof useI18n>["t"],
) {
  if (!selected) return null;
  const boundEngine = selected.engineId ? engines.find((e) => e.id === selected.engineId) : undefined;
  const effectiveEngine = boundEngine ?? engines.find((e) => e.id === activeEngineId);
  const engineType: EngineType = isBasalt
    ? "basalt"
    : isNinfer
      ? (effectiveEngine ? getEngineTypeDisplay(effectiveEngine.engineType, effectiveEngine.path).key : "ninfer")
      : (effectiveEngine ? getEngineTypeDisplay(effectiveEngine.engineType, effectiveEngine.path).key : "llamacpp");
  const isPoly = engineType === "polystrata" || engineType === "polystrata_kvmem";

  let kvPrecision: string;
  if (engineType === "basalt") {
    kvPrecision = (selected.kvDtype || "int8").toUpperCase();
  } else if (engineType === "ninfer" || engineType === "ninfer_kvmem") {
    kvPrecision = (selected.kvDtype || "k8v4").toUpperCase();
  } else if (isPoly) {
    kvPrecision = (selected.kvDtype || selected.cacheTypeK || "q8_0").toUpperCase();
  } else {
    const k = (selected.cacheTypeK || "f16").toUpperCase();
    const v = (selected.cacheTypeV || k).toUpperCase();
    kvPrecision = k === v ? k : `${k}/${v}`;
  }

  let specPill: { label: string; title: string } | null = null;
  if (engineType === "basalt") {
    const drafter = selected.basaltDrafter ?? "auto";
    if (drafter !== "off") {
      const label = drafter === "auto" ? "Spec" : drafter === "dflash2" ? "DFlash2" : drafter.toUpperCase();
      specPill = {
        label,
        title: t("profile.tipSpec", { value: drafter === "auto" ? t("profile.tipSpecAuto") : label }),
      };
    }
  } else if (engineType === "ninfer" || engineType === "ninfer_kvmem") {
    if (selected.specMtp ?? true) {
      const kind = selected.ninferSpecType ?? "mtp";
      const label = kind === "dflash2" ? "DFlash2" : kind === "dflash" ? "DFlash" : "MTP";
      specPill = { label, title: t("profile.tipSpec", { value: label }) };
    }
  } else {
    const specMode = selected.specType ?? (selected.mtp ? (selected.mtpDraftPath?.trim() ? "draft" : "mtp") : "none");
    if (specMode !== "none") {
      const label = specMode === "mtp" ? "MTP" : specMode === "dmtp" ? "DMTP" : specMode === "dflash" ? "DFlash" : "Draft";
      const specValue =
        specMode === "draft"
          ? (selected.mtpDraftPath?.trim()
              ? t("profile.tipSpecDraftFile", { file: fileName(selected.mtpDraftPath) })
              : t("profile.tipSpecDraft"))
          : label;
      specPill = { label, title: t("profile.tipSpec", { value: specValue }) };
    }
  }

  const ctxShort = selected.contextSize >= 1024 && selected.contextSize % 1024 === 0
    ? `${selected.contextSize / 1024}K`
    : selected.contextSize >= 1024
      ? `${(selected.contextSize / 1024).toFixed(1).replace(/\.0$/, "")}K`
      : selected.contextSize.toLocaleString();

  return {
    kvPrecision,
    kvTitle: `${t("statKvPrecision")}：${kvPrecision}`,
    ctxShort,
    ctxTitle: `${t("statContext")}：${selected.contextSize.toLocaleString()}`,
    specPill,
  };
}

function ProfilePicker({
  profiles,
  selectedId,
  disabled,
  title,
  onSelect,
}: {
  profiles: Profile[];
  selectedId?: string;
  disabled?: boolean;
  title: string;
  onSelect: (id: string) => void;
}) {
  const [open, setOpen] = useState(false);
  const [openUp, setOpenUp] = useState(false);
  const wrapRef = useRef<HTMLDivElement | null>(null);
  const selected = profiles.find((item) => item.id === selectedId) || profiles[0];
  const isDisabled = Boolean(disabled || !profiles.length);

  useEffect(() => {
    if (!open) return;
    const closeOnOutside = (event: PointerEvent) => {
      if (!wrapRef.current?.contains(event.target as Node)) setOpen(false);
    };
    const closeOnEscape = (event: KeyboardEvent) => {
      if (event.key === "Escape") setOpen(false);
    };
    document.addEventListener("pointerdown", closeOnOutside);
    document.addEventListener("keydown", closeOnEscape);
    return () => {
      document.removeEventListener("pointerdown", closeOnOutside);
      document.removeEventListener("keydown", closeOnEscape);
    };
  }, [open]);

  const toggleOpen = () => {
    if (isDisabled) return;
    setOpen((prev) => {
      const next = !prev;
      if (next && wrapRef.current) {
        const rect = wrapRef.current.getBoundingClientRect();
        const estHeight = Math.min(240, profiles.length * 32 + 16);
        setOpenUp(window.innerHeight - rect.bottom < estHeight + 16 && rect.top > estHeight);
      }
      return next;
    });
  };

  return (
    <div className={cn("profile-select profile-picker", open && "open")} ref={wrapRef}>
      <button
        type="button"
        className="profile-picker-trigger"
        title={selected ? `${title}：${selected.name}` : title}
        aria-haspopup="listbox"
        aria-expanded={open}
        disabled={isDisabled}
        onPointerDown={(event) => {
          if (event.button !== 0 || isDisabled) return;
          event.preventDefault();
          toggleOpen();
        }}
        onKeyDown={(event) => {
          if (event.key === "Enter" || event.key === " " || event.key === "ArrowDown") {
            event.preventDefault();
            toggleOpen();
          }
        }}
      >
        <span className="profile-picker-label">{selected?.name || "—"}</span>
        <ChevronDown size={13} className={cn("capsule-chevron", open && "open")} aria-hidden="true" />
      </button>
      {open && (
        <div
          className={cn("model-picker-menu profile-picker-menu", openUp && "open-up")}
          role="listbox"
          aria-label={title}
        >
          {profiles.map((profile) => {
            const isSelected = profile.id === selected?.id;
            return (
              <button
                type="button"
                key={profile.id}
                role="option"
                aria-selected={isSelected}
                className={cn("model-picker-item", isSelected && "selected")}
                onPointerDown={(event) => {
                  if (event.button !== 0) return;
                  event.preventDefault();
                  onSelect(profile.id);
                  setOpen(false);
                }}
                onKeyDown={(event) => {
                  if (event.key === "Enter" || event.key === " ") {
                    event.preventDefault();
                    onSelect(profile.id);
                    setOpen(false);
                  }
                }}
              >
                <span className="model-picker-name">{profile.name}</span>
                {isSelected && <Check size={13} className="opt-check" aria-hidden="true" />}
              </button>
            );
          })}
        </div>
      )}
    </div>
  );
}

function ModelCard({ model, profiles, engines, activeEngineId, selectedProfileId, isDefaultModel, isRunning, isStarting, busy, menuOpen, onMenu, onSelectProfile, onStart, onStop, onEditProfile, onAddProfile, onRenameModel, onOpenTagModal, onOpenSplitModal, onSetDefaultModel, onRemove, selectMode, isSelected, isJustImported, isDragging, cardHandlers, onToggleSelect, onOpenApiAccess }: ModelItemProps) {
  const { t } = useI18n();
  const [renaming, setRenaming] = useState(false);
  const [draftName, setDraftName] = useState("");
  const selected = profiles.find((profile) => profile.id === selectedProfileId) || profiles[0];
  const commitRename = () => { onRenameModel(model.id, draftName); setRenaming(false); };
  const isUnknownQuant = model.quantization === t("model.unknownQuant");
  const isBasalt = Boolean(model.path?.toLowerCase().endsWith(".basalt") || model.metadataSource === "basalt");
  const isNinfer = !isBasalt && Boolean(model.path?.toLowerCase().endsWith(".ninfer") || model.metadataSource === "ninfer" || model.architecture?.toUpperCase() === "NINFER");
  const modelFormat = isBasalt ? "basalt" : isNinfer ? "ninfer" : "gguf";
  const plePath = model.plePath?.trim();
  const splitMissing = model.splitInfo?.missingParts ?? [];
  const pleCoversMissing = Boolean(
    plePath && model.splitInfo && splitMissing.length === 1 && splitMissing[0] === model.splitInfo.total,
  );
  const effectiveMissing = pleCoversMissing ? [] : splitMissing;
  const mmprojPath = selected?.mmprojPath?.trim();
  const hasMmproj = Boolean(mmprojPath);
  const isMmprojCpu = Boolean(selected?.noMmprojOffload || selected?.visionResidency === "cpu" || selected?.visionCpu);
  const mmprojTitle = mmprojPath
    ? t("profile.tipVision", {
        value: isMmprojCpu ? t("profile.tipVisionFileCpu", { file: fileName(mmprojPath) }) : fileName(mmprojPath),
      })
    : undefined;
  const preview = resolveModelPreviewPills(isBasalt, isNinfer, selected, engines, activeEngineId, t);
  return <article {...cardHandlers} className={cn("model-card", isDefaultModel && "default", isRunning && !isStarting && "running", isStarting && "starting", selectMode && "selecting", isSelected && "selected", isDragging && "dragging", menuOpen && "menu-open")}
    onClick={selectMode ? onToggleSelect : undefined}>
    {isDefaultModel && <span className="corner-flag"><Star size={10} fill="currentColor" /></span>}
    <span className={cn("card-select-check", isSelected && "checked")} aria-hidden="true"><Check size={13} strokeWidth={2.5} /></span>
    <div className="model-card-top"><ModelFormatBadge format={modelFormat} /><div className="model-title"><div>{renaming ? <input className="model-rename-input" autoFocus value={draftName} placeholder={modelTitle(model)} onChange={(e) => setDraftName(e.target.value)} onBlur={commitRename} onKeyDown={(e) => { if (e.key === "Enter") commitRename(); if (e.key === "Escape") { setRenaming(false); } }} /> : <h3>{modelTitle(model)}</h3>}{isRunning && !isStarting && <span className="live-badge" title={t("card.viewApiEndpoint")} style={{ cursor: "pointer" }} onClick={(e) => { e.stopPropagation(); onOpenApiAccess(); }}><i />LIVE</span>}</div><p title={model.path}>{fileName(model.path)}</p></div><div className="model-menu-wrap" onClick={(event) => event.stopPropagation()}>{isJustImported && <span className="just-imported-badge"><Check size={10} />{t("models.justImported")}</span>}<button className="ghost-icon" onClick={onMenu}><MoreHorizontal size={18} /></button>{menuOpen && <div className="context-menu"><button onClick={() => { onSetDefaultModel(model.id); onMenu(); }}><Star size={14} />{isDefaultModel ? t("card.unsetDefault") : t("card.setDefault")}</button><button onClick={() => { setDraftName(modelTitle(model)); setRenaming(true); onMenu(); }}><PenLine size={14} />{t("card.renameModel")}</button><button onClick={() => { onMenu(); onOpenTagModal(); }}><Tag size={14} />{t("card.customTags")}</button>{modelFormat === "gguf" && <button onClick={() => { onMenu(); onOpenSplitModal(); }}><Link2 size={14} />{t("card.linkSplitShard")}</button>}<button onClick={() => { onMenu(); if (selected) onEditProfile(model, selected); else onAddProfile(model); }}><Pencil size={14} />{selected ? t("card.editProfile") : t("newProfile")}</button><button onClick={() => { onOpenApiAccess(); onMenu(); }}><Globe size={14} />{t("card.viewApiEndpoint")}</button><button className="danger" onClick={() => { onMenu(); onRemove(); }}><Trash2 size={14} />{t("card.removeModel")}</button></div>}</div></div>
    <div className="model-tags">
      {model.splitInfo && (
        <button
          type="button"
          className={cn("split-badge clickable", effectiveMissing.length ? "incomplete" : "complete")}
          title={
            effectiveMissing.length
              ? t("model.splitMissingTooltip", { missing: effectiveMissing.join(", "), total: model.splitInfo.total })
              : pleCoversMissing && plePath
                ? t("model.splitPleCoveredTooltip", { file: fileName(plePath) })
                : t("model.splitCompleteTooltip", { count: model.splitInfo.total })
          }
          onClick={(e) => {
            e.stopPropagation();
            onOpenSplitModal();
          }}
        >
          {effectiveMissing.length ? <AlertTriangle size={11} /> : <Layers3 size={11} />}
          {effectiveMissing.length
            ? t("model.splitBadgeMissing", { found: model.splitInfo.found, total: model.splitInfo.total, missingCount: model.splitInfo.total - model.splitInfo.found })
            : t("model.splitBadge", { found: pleCoversMissing ? model.splitInfo.total : model.splitInfo.found, total: model.splitInfo.total })}
        </button>
      )}
      <span>{model.parameters}</span>
      <span
        className={cn("quant-tag", isUnknownQuant && "unknown-quant")}
        title={isUnknownQuant ? t("card.manageTags") : t("card.dblClickToEditQuant")}
        onDoubleClick={(e) => {
          e.stopPropagation();
          onOpenTagModal();
        }}
      >
        {model.quantization}
      </span>
      {hasMmproj && (
        <span title={mmprojTitle}>
          {isMmprojCpu ? "Vision·CPU" : "Vision"}
        </span>
      )}
      {isNinfer && (selected?.vision || selected?.visionCpu || selected?.visionResidency === "cpu") && (
        <span
          title={t("profile.tipVision", {
            value: (selected.visionCpu || selected.visionResidency === "cpu")
              ? t("profile.tipVisionCpu")
              : t("profile.tipVisionEnabled"),
          })}
        >
          {(selected.visionCpu || selected.visionResidency === "cpu") ? "Vision·CPU" : "Vision"}
        </span>
      )}
      {isBasalt && (selected?.basaltVision ?? "dynamic") !== "off" && (
        <span
          title={t("profile.tipVision", {
            value: selected?.basaltVision === "cpu"
              ? t("profile.tipVisionCpu")
              : selected?.basaltVision === "gpu"
                ? t("profile.tipVisionGpu")
                : t("profile.tipVisionDynamic"),
          })}
        >
          {selected?.basaltVision === "cpu" ? "Vision·CPU" : selected?.basaltVision === "gpu" ? "Vision·GPU" : "Vision"}
        </span>
      )}
      {model.tags?.map((tag) => (
        <span
          key={tag}
          className="model-custom-tag"
          title={tag}
          onDoubleClick={(e) => {
            e.stopPropagation();
            onOpenTagModal();
          }}
        >
          {tag}
        </span>
      ))}
      <button
        type="button"
        className="tag-add-pill"
        title={t("card.customTags")}
        onClick={(e) => {
          e.stopPropagation();
          onOpenTagModal();
        }}
      >
        <Plus size={11} />
      </button>
    </div>
    <div className="model-specs"><div><HardDrive size={15} /><span>{t("specFileLabel")}</span><strong>{formatBytes(model.sizeBytes)}</strong></div><div><Layers3 size={15} /><span>{t("specProfilesLabel")}</span><strong>{t("cards.profilesCount", { count: profiles.length })}</strong></div></div>
    <div className="profile-preview"><div className="profile-preview-head"><span>{t("launchProfile")}</span>{selected ? <button className="profile-edit-btn" onClick={() => { if (menuOpen) onMenu(); onEditProfile(model, selected); }}>{t("editParams")}</button> : <button className="profile-edit-btn new" onClick={() => { if (menuOpen) onMenu(); onAddProfile(model); }}><Plus size={13} />{t("newProfile")}</button>}</div>{preview ? <div className="profile-pills"><span title={preview.kvTitle}><MemoryStick size={13} /><strong>{preview.kvPrecision}</strong> KV</span><span title={preview.ctxTitle}><Gauge size={13} /><strong>{preview.ctxShort}</strong> {t("cards.pillContext")}</span>{preview.specPill && <span title={preview.specPill.title}><Zap size={13} /><strong>{preview.specPill.label}</strong></span>}</div> : <p className="no-profile">{t("noProfileBound")}</p>}</div>
    <div className="launch-row" onClick={(event) => event.stopPropagation()}><div className="launch-split"><button className={cn("launch-button", (isRunning || isStarting) && "active", isStarting && "starting")} disabled={!selected} onClick={() => ((isRunning || isStarting) ? onStop() : onStart())} title={isStarting ? t("stopService") : isRunning ? t("stopService") : t("startService")}>{isStarting ? <><Loader2 size={15} className="spin" />{t("statusStarting")}</> : isRunning ? <><Power size={15} />{t("stopService")}</> : <><Play size={15} />{t("startService")}</>}</button><ProfilePicker profiles={profiles} selectedId={selected?.id} disabled={selectMode} title={t("launchProfile")} onSelect={onSelectProfile} /></div></div>
  </article>;
}

function ModelRow({ model, profiles, engines, activeEngineId, selectedProfileId, isDefaultModel, isRunning, isStarting, busy, menuOpen, onMenu, onSelectProfile, onStart, onStop, onEditProfile, onAddProfile, onRenameModel, onOpenTagModal, onOpenSplitModal, onSetDefaultModel, onRemove, selectMode, isSelected, isJustImported, isDragging, cardHandlers, onToggleSelect, onOpenApiAccess }: ModelItemProps) {
  const { t } = useI18n();
  const [renaming, setRenaming] = useState(false);
  const [draftName, setDraftName] = useState("");
  const selected = profiles.find((profile) => profile.id === selectedProfileId) || profiles[0];
  const commitRename = () => { onRenameModel(model.id, draftName); setRenaming(false); };
  const isUnknownQuant = model.quantization === t("model.unknownQuant");
  const isBasalt = Boolean(model.path?.toLowerCase().endsWith(".basalt") || model.metadataSource === "basalt");
  const isNinfer = !isBasalt && Boolean(model.path?.toLowerCase().endsWith(".ninfer") || model.metadataSource === "ninfer" || model.architecture?.toUpperCase() === "NINFER");
  const modelFormat = isBasalt ? "basalt" : isNinfer ? "ninfer" : "gguf";
  const plePath = model.plePath?.trim();
  const splitMissing = model.splitInfo?.missingParts ?? [];
  const pleCoversMissing = Boolean(
    plePath && model.splitInfo && splitMissing.length === 1 && splitMissing[0] === model.splitInfo.total,
  );
  const effectiveMissing = pleCoversMissing ? [] : splitMissing;
  const mmprojPath = selected?.mmprojPath?.trim();
  const hasMmproj = Boolean(mmprojPath);
  const isMmprojCpu = Boolean(selected?.noMmprojOffload || selected?.visionResidency === "cpu" || selected?.visionCpu);
  const mmprojTitle = mmprojPath
    ? t("profile.tipVision", {
        value: isMmprojCpu ? t("profile.tipVisionFileCpu", { file: fileName(mmprojPath) }) : fileName(mmprojPath),
      })
    : undefined;
  const preview = resolveModelPreviewPills(isBasalt, isNinfer, selected, engines, activeEngineId, t);
  return <article {...cardHandlers} className={cn("model-row", isDefaultModel && "default", isRunning && !isStarting && "running", isStarting && "starting", selectMode && "selecting", isSelected && "selected", isDragging && "dragging", menuOpen && "menu-open")}
    onClick={selectMode ? onToggleSelect : undefined}>
    <span className={cn("card-select-check", isSelected && "checked")} aria-hidden="true"><Check size={13} strokeWidth={2.5} /></span>
    <div className="model-row-identity">
      <ModelFormatBadge format={modelFormat} compact>
        {isDefaultModel && <span className="model-symbol-star" title={t("card.defaultBadge")}><Star size={8} fill="currentColor" /></span>}
      </ModelFormatBadge>
      <div className="model-row-info">
        <div className="model-row-title">
          {renaming ? <input className="model-rename-input" autoFocus value={draftName} placeholder={modelTitle(model)} onChange={(e) => setDraftName(e.target.value)} onBlur={commitRename} onKeyDown={(e) => { if (e.key === "Enter") commitRename(); if (e.key === "Escape") { setRenaming(false); } }} /> : <h3>{modelTitle(model)}</h3>}
          {isRunning && !isStarting && <span className="live-badge" title={t("card.viewApiEndpoint")} style={{ cursor: "pointer" }} onClick={(e) => { e.stopPropagation(); onOpenApiAccess(); }}><i />LIVE</span>}
          {isJustImported && <span className="just-imported-badge"><Check size={10} />{t("models.justImported")}</span>}
        </div>
        <p title={model.path}>{fileName(model.path)}</p>
      </div>
    </div>
    <div className="model-row-specs">
      <div className="model-tags">
      {model.splitInfo && (
        <button
          type="button"
          className={cn("split-badge clickable", effectiveMissing.length ? "incomplete" : "complete")}
          title={
            effectiveMissing.length
              ? t("model.splitMissingTooltip", { missing: effectiveMissing.join(", "), total: model.splitInfo.total })
              : pleCoversMissing && plePath
                ? t("model.splitPleCoveredTooltip", { file: fileName(plePath) })
                : t("model.splitCompleteTooltip", { count: model.splitInfo.total })
          }
          onClick={(e) => {
            e.stopPropagation();
            onOpenSplitModal();
          }}
        >
          {effectiveMissing.length ? <AlertTriangle size={11} /> : <Layers3 size={11} />}
          {effectiveMissing.length
            ? t("model.splitBadgeMissing", { found: model.splitInfo.found, total: model.splitInfo.total, missingCount: model.splitInfo.total - model.splitInfo.found })
            : t("model.splitBadge", { found: pleCoversMissing ? model.splitInfo.total : model.splitInfo.found, total: model.splitInfo.total })}
        </button>
      )}
        <span>{model.parameters}</span>
        <span
          className={cn("quant-tag", isUnknownQuant && "unknown-quant")}
          title={isUnknownQuant ? t("card.manageTags") : t("card.dblClickToEditQuant")}
          onDoubleClick={(e) => {
            e.stopPropagation();
            onOpenTagModal();
          }}
        >
          {model.quantization}
        </span>
        {hasMmproj && (
          <span title={mmprojTitle}>
            {isMmprojCpu ? "Vision·CPU" : "Vision"}
          </span>
        )}
        {isNinfer && (selected?.vision || selected?.visionCpu || selected?.visionResidency === "cpu") && (
          <span
            title={t("profile.tipVision", {
              value: (selected.visionCpu || selected.visionResidency === "cpu")
                ? t("profile.tipVisionCpu")
                : t("profile.tipVisionEnabled"),
            })}
          >
            {(selected.visionCpu || selected.visionResidency === "cpu") ? "Vision·CPU" : "Vision"}
          </span>
        )}
        {isBasalt && (selected?.basaltVision ?? "dynamic") !== "off" && (
          <span
            title={t("profile.tipVision", {
              value: selected?.basaltVision === "cpu"
                ? t("profile.tipVisionCpu")
                : selected?.basaltVision === "gpu"
                  ? t("profile.tipVisionGpu")
                  : t("profile.tipVisionDynamic"),
            })}
          >
            {selected?.basaltVision === "cpu" ? "Vision·CPU" : selected?.basaltVision === "gpu" ? "Vision·GPU" : "Vision"}
          </span>
        )}
        {model.tags?.map((tag) => (
          <span
            key={tag}
            className="model-custom-tag"
            title={tag}
            onDoubleClick={(e) => {
              e.stopPropagation();
              onOpenTagModal();
            }}
          >
            {tag}
          </span>
        ))}
        <button
          type="button"
          className="tag-add-pill"
          title={t("card.customTags")}
          onClick={(e) => {
            e.stopPropagation();
            onOpenTagModal();
          }}
        >
          <Plus size={11} />
        </button>
      </div>
      <div className="model-row-size" title={t("specFileLabel")}><HardDrive size={13} /><strong>{formatBytes(model.sizeBytes)}</strong></div>
      {preview ? <div className="model-row-pills"><span title={preview.kvTitle}><MemoryStick size={12} /><strong>{preview.kvPrecision}</strong> KV</span><span title={preview.ctxTitle}><Gauge size={12} /><strong>{preview.ctxShort}</strong></span>{preview.specPill && <span title={preview.specPill.title}><Zap size={12} /><strong>{preview.specPill.label}</strong></span>}</div> : <span className="no-profile-inline">{t("noProfileBound")}</span>}
    </div>
    <div className="model-row-actions" onClick={(event) => event.stopPropagation()}>
      <div className="launch-split compact">
        <button className={cn("launch-button", (isRunning || isStarting) && "active", isStarting && "starting")} disabled={!selected} onClick={() => ((isRunning || isStarting) ? onStop() : onStart())} title={isStarting ? t("stopService") : isRunning ? t("stopService") : t("startService")}>{isStarting ? <><Loader2 size={14} className="spin" />{t("statusStarting")}</> : isRunning ? <><Power size={14} />{t("stopService")}</> : <><Play size={14} />{t("startService")}</>}</button>
        <ProfilePicker profiles={profiles} selectedId={selected?.id} disabled={selectMode} title={t("launchProfile")} onSelect={onSelectProfile} />
      </div>
      <div className="model-menu-wrap">
        <button className="ghost-icon" onClick={onMenu}><MoreHorizontal size={18} /></button>
        {menuOpen && <div className="context-menu"><button onClick={() => { onSetDefaultModel(model.id); onMenu(); }}><Star size={14} />{isDefaultModel ? t("card.unsetDefault") : t("card.setDefault")}</button><button onClick={() => { setDraftName(modelTitle(model)); setRenaming(true); onMenu(); }}><PenLine size={14} />{t("card.renameModel")}</button><button onClick={() => { onMenu(); onOpenTagModal(); }}><Tag size={14} />{t("card.customTags")} </button>{modelFormat === "gguf" && <button onClick={() => { onMenu(); onOpenSplitModal(); }}><Link2 size={14} />{t("card.linkSplitShard")}</button>}<button onClick={() => { onMenu(); if (selected) onEditProfile(model, selected); else onAddProfile(model); }}><Pencil size={14} />{selected ? t("card.editProfile") : t("newProfile")}</button><button onClick={() => { onOpenApiAccess(); onMenu(); }}><Globe size={14} />{t("card.viewApiEndpoint")}</button><button className="danger" onClick={() => { onMenu(); onRemove(); }}><Trash2 size={14} />{t("card.removeModel")}</button></div>}
      </div>
    </div>
  </article>;
}

