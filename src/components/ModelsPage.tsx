import { AlertTriangle, Box, Check, ChevronDown, Cpu, Database, Gauge, Globe, HardDrive, Layers3, LayoutGrid, Link2, List, ListChecks, Loader2, MemoryStick, MoreHorizontal, PenLine, Pencil, Play, Plus, Power, Search, SlidersHorizontal, Star, Tag, Trash2 } from "lucide-react";
import { memo, useEffect, useRef, useState } from "react";
import { useI18n } from "../i18n";
import { usePointerReorder, type CardHandlers } from "../hooks/usePointerReorder";
import type { LinkSplitShardResult, UnlinkSplitShardResult } from "../tauri";
import type { AppConfig, ModelAsset, Profile, ServerStatus } from "../types";
import { cn, fileName, formatBytes, modelTitle } from "../utils";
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
        port={props.status.running && props.status.modelId === lanModalTarget.model.id ? (props.status.port || lanModalTarget.profile?.port || 8080) : (lanModalTarget.profile?.port || 8080)}
        isRunning={props.status.running && props.status.modelId === lanModalTarget.model.id}
        onToast={props.onToast}
      />
    )}
  </>;
});

export default ModelsPage;

interface ModelItemProps {
  model: ModelAsset; profiles: Profile[]; selectedProfileId?: string; isDefaultModel: boolean; isRunning: boolean; isStarting: boolean; busy: boolean; menuOpen: boolean;
  onMenu: () => void; onSelectProfile: (id: string) => void; onStart: () => void; onStop: () => void; onEditProfile: (model: ModelAsset, profile: Profile) => void; onAddProfile: (model: ModelAsset) => void;
  onRenameModel: (modelId: string, displayName: string) => void; onOpenTagModal: () => void; onOpenSplitModal: () => void; onSetDefaultModel: (modelId: string) => void; onRemove: () => void;
  selectMode: boolean; isSelected: boolean; isJustImported: boolean; isDragging: boolean; cardHandlers: CardHandlers;
  onToggleSelect: () => void;
  onOpenApiAccess: () => void;
}

function ModelCard({ model, profiles, selectedProfileId, isDefaultModel, isRunning, isStarting, busy, menuOpen, onMenu, onSelectProfile, onStart, onStop, onEditProfile, onAddProfile, onRenameModel, onOpenTagModal, onOpenSplitModal, onSetDefaultModel, onRemove, selectMode, isSelected, isJustImported, isDragging, cardHandlers, onToggleSelect, onOpenApiAccess }: ModelItemProps) {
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
  const isMmprojRam = Boolean(selected?.noMmprojOffload);
  const mmprojTitle = mmprojPath
    ? `${t("models.mmprojAttached", { file: fileName(mmprojPath) })}${isMmprojRam ? ` (${t("f.noMmprojOffload")})` : ""}`
    : undefined;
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
      {hasMmproj && <span title={mmprojTitle}>{isMmprojRam ? "mmproj·RAM" : "mmproj"}</span>}
      {isNinfer && (selected?.vision || selected?.visionCpu || selected?.visionResidency === "cpu") && (
        <span title={(selected.visionCpu || selected.visionResidency === "cpu") ? "--vision --vision-cpu" : "--vision"}>
          {(selected.visionCpu || selected.visionResidency === "cpu") ? "Vision·CPU" : "Vision"}
        </span>
      )}
      {isBasalt && (selected?.basaltVision ?? "dynamic") !== "off" && (
        <span title={`--vision ${selected?.basaltVision ?? "dynamic"}`}>
          {selected?.basaltVision === "cpu" ? "Vision·CPU" : "Vision"}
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
    <div className="profile-preview"><div className="profile-preview-head"><span>{t("launchProfile")}</span>{selected ? <button className="profile-edit-btn" onClick={() => { if (menuOpen) onMenu(); onEditProfile(model, selected); }}>{t("editParams")}</button> : <button className="profile-edit-btn new" onClick={() => { if (menuOpen) onMenu(); onAddProfile(model); }}><Plus size={13} />{t("newProfile")}</button>}</div>{selected ? <div className="profile-pills"><span><MemoryStick size={13} /><strong>{isBasalt ? (selected.kvDtype?.toUpperCase() || "INT8") : isNinfer ? (selected.kvDtype?.toUpperCase() || "K8V4") : selected.gpuLayers}</strong> {(isBasalt || isNinfer) ? "KV" : t("cards.pillLayers")}</span><span><Gauge size={13} /><strong>{(selected.contextSize / 1024).toFixed(0)}K</strong> {t("cards.pillContext")}</span><span><Cpu size={13} /><strong>{(isBasalt || isNinfer) ? (selected.parallel || 1) : selected.threads}</strong> {(isBasalt || isNinfer) ? "Slots" : t("cards.pillThreads")}</span></div> : <p className="no-profile">{t("noProfileBound")}</p>}</div>
    <div className="launch-row" onClick={(event) => event.stopPropagation()}><div className="launch-split"><button className={cn("launch-button", (isRunning || isStarting) && "active", isStarting && "starting")} disabled={!selected} onClick={() => ((isRunning || isStarting) ? onStop() : onStart())} title={isStarting ? t("stopService") : isRunning ? t("stopService") : t("startService")}>{isStarting ? <><Loader2 size={15} className="spin" />{t("statusStarting")}</> : isRunning ? <><Power size={15} />{t("stopService")}</> : <><Play size={15} />{t("startService")}</>}</button><label className="profile-select" title={t("launchProfile")}><select value={selected?.id || ""} onChange={(event) => onSelectProfile(event.target.value)} disabled={!profiles.length}>{profiles.map((profile) => <option value={profile.id} key={profile.id}>{profile.name}</option>)}</select><ChevronDown size={15} /></label></div></div>
  </article>;
}

function ModelRow({ model, profiles, selectedProfileId, isDefaultModel, isRunning, isStarting, busy, menuOpen, onMenu, onSelectProfile, onStart, onStop, onEditProfile, onAddProfile, onRenameModel, onOpenTagModal, onOpenSplitModal, onSetDefaultModel, onRemove, selectMode, isSelected, isJustImported, isDragging, cardHandlers, onToggleSelect, onOpenApiAccess }: ModelItemProps) {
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
  const isMmprojRam = Boolean(selected?.noMmprojOffload);
  const mmprojTitle = mmprojPath
    ? `${t("models.mmprojAttached", { file: fileName(mmprojPath) })}${isMmprojRam ? ` (${t("f.noMmprojOffload")})` : ""}`
    : undefined;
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
        {hasMmproj && <span title={mmprojTitle}>{isMmprojRam ? "mmproj·RAM" : "mmproj"}</span>}
        {isNinfer && (selected?.vision || selected?.visionCpu || selected?.visionResidency === "cpu") && (
          <span title={(selected.visionCpu || selected.visionResidency === "cpu") ? "--vision --vision-cpu" : "--vision"}>
            {(selected.visionCpu || selected.visionResidency === "cpu") ? "Vision·CPU" : "Vision"}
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
      {selected ? <div className="model-row-pills"><span title={(isBasalt || isNinfer) ? "KV Dtype" : t("statGpuOffload")}><MemoryStick size={12} /><strong>{isBasalt ? (selected.kvDtype?.toUpperCase() || "INT8") : isNinfer ? (selected.kvDtype?.toUpperCase() || "K8V4") : selected.gpuLayers}</strong> {(isBasalt || isNinfer) ? "KV" : t("cards.pillLayers")}</span><span title={t("statContext")}><Gauge size={12} /><strong>{(selected.contextSize / 1024).toFixed(0)}K</strong></span><span title={(isBasalt || isNinfer) ? "Slots" : t("statBatch")}><Cpu size={12} /><strong>{(isBasalt || isNinfer) ? (selected.parallel || 1) : selected.threads}</strong></span></div> : <span className="no-profile-inline">{t("noProfileBound")}</span>}
    </div>
    <div className="model-row-actions" onClick={(event) => event.stopPropagation()}>
      <div className="launch-split compact">
        <button className={cn("launch-button", (isRunning || isStarting) && "active", isStarting && "starting")} disabled={!selected} onClick={() => ((isRunning || isStarting) ? onStop() : onStart())} title={isStarting ? t("stopService") : isRunning ? t("stopService") : t("startService")}>{isStarting ? <><Loader2 size={14} className="spin" />{t("statusStarting")}</> : isRunning ? <><Power size={14} />{t("stopService")}</> : <><Play size={14} />{t("startService")}</>}</button>
        <label className="profile-select" title={t("launchProfile")}><select value={selected?.id || ""} onChange={(event) => onSelectProfile(event.target.value)} disabled={!profiles.length}>{profiles.map((profile) => <option value={profile.id} key={profile.id}>{profile.name}</option>)}</select><ChevronDown size={14} /></label>
      </div>
      <div className="model-menu-wrap">
        <button className="ghost-icon" onClick={onMenu}><MoreHorizontal size={18} /></button>
        {menuOpen && <div className="context-menu"><button onClick={() => { onSetDefaultModel(model.id); onMenu(); }}><Star size={14} />{isDefaultModel ? t("card.unsetDefault") : t("card.setDefault")}</button><button onClick={() => { setDraftName(modelTitle(model)); setRenaming(true); onMenu(); }}><PenLine size={14} />{t("card.renameModel")}</button><button onClick={() => { onMenu(); onOpenTagModal(); }}><Tag size={14} />{t("card.customTags")} </button>{modelFormat === "gguf" && <button onClick={() => { onMenu(); onOpenSplitModal(); }}><Link2 size={14} />{t("card.linkSplitShard")}</button>}<button onClick={() => { onMenu(); if (selected) onEditProfile(model, selected); else onAddProfile(model); }}><Pencil size={14} />{selected ? t("card.editProfile") : t("newProfile")}</button><button onClick={() => { onOpenApiAccess(); onMenu(); }}><Globe size={14} />{t("card.viewApiEndpoint")}</button><button className="danger" onClick={() => { onMenu(); onRemove(); }}><Trash2 size={14} />{t("card.removeModel")}</button></div>}
      </div>
    </div>
  </article>;
}

