import { Download, ExternalLink, FolderOpen, HardDrive, Loader2, Search, Star, X } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { useI18n } from "../../i18n";
import type { GpuVramStatus, HardwareInfo } from "../../tauri";
import type { DiskUsage, HfFile, HfModel, ModelDownloadProgress } from "../../types";
import { cn, formatBytes } from "../../utils";
import FileRow from "./FileRow";
import ModelAvatar from "./ModelAvatar";
import { formatFileUpdatedDate, openHf, openMs, quantBadge, quantBitsOfFile } from "./modelUtils";
import { assessExploreFileVram, isMainModelWeightFile, resolveExploreAuxBadge } from "./vramFit";

interface FileModalProps {
  model: HfModel;
  files: HfFile[] | null;
  filesLoading: boolean;
  filesError: string | null;
  preferredBits: number[] | null;
  diskUsage: DiskUsage | null;
  hardwareInfo?: HardwareInfo | null;
  vramStatus?: GpuVramStatus | null;
  progressMap: Record<string, ModelDownloadProgress>;
  queuedKeys: Set<string>;
  onDownloadFile: (file: HfFile) => void;
  onCancelDownloadFile?: (file: HfFile) => void;
  onPickModelsDir: () => Promise<void>;
  onClose: () => void;
}

type ModalFilter = "all" | "weights" | "aux" | "runnable";
type ModalSort = "name" | "date" | "size-asc" | "size-desc";

/** 通用文件下载弹窗：热门卡 / 模型列表共用，支持筛选、分组、排序与显存评估 */
export default function FileModal({
  model,
  files,
  filesLoading,
  filesError,
  preferredBits,
  diskUsage,
  hardwareInfo,
  vramStatus,
  progressMap,
  queuedKeys,
  onDownloadFile,
  onCancelDownloadFile,
  onPickModelsDir,
  onClose,
}: FileModalProps) {
  const { t } = useI18n();
  const [search, setSearch] = useState("");
  const [filter, setFilter] = useState<ModalFilter>("all");
  const [sortBy, setSortBy] = useState<ModalSort>("name");

  useEffect(() => {
    setSearch("");
    setFilter("all");
    setSortBy("name");
  }, [model.id]);

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  const isPreferredFile = (name: string) =>
    preferredBits != null && preferredBits.length > 0 && preferredBits.includes(quantBitsOfFile(name) ?? -1);

  /** 预计算各文件的显存评估、分组与统计数量 */
  const { vramByFile, hasAnyDate, hasAnyVram, weightsCount, auxCount, runnableCount, hasExceed } = useMemo(() => {
    const map = new Map<string, ReturnType<typeof assessExploreFileVram>>();
    let anyDate = false;
    let anyVram = false;
    let weights = 0;
    let aux = 0;
    let runnable = 0;
    let exceed = false;
    if (files) {
      for (const file of files) {
        if (!anyDate && formatFileUpdatedDate(file.updatedAt)) anyDate = true;
        const vram = assessExploreFileVram(file, files, hardwareInfo, vramStatus, t, model.id);
        map.set(file.name, vram);
        if (vram || resolveExploreAuxBadge(file, t)) anyVram = true;
        if (isMainModelWeightFile(file.name)) {
          weights += 1;
          if (vram?.level === "exceed") {
            exceed = true;
          } else {
            runnable += 1;
          }
        } else {
          aux += 1;
        }
      }
    }
    return {
      vramByFile: map,
      hasAnyDate: anyDate,
      hasAnyVram: anyVram,
      weightsCount: weights,
      auxCount: aux,
      runnableCount: runnable,
      hasExceed: exceed,
    };
  }, [files, hardwareInfo, vramStatus, t, model.id]);

  /** 筛选与排序后的最终列表 */
  const visibleFiles = useMemo(() => {
    if (!files) return null;
    const query = search.trim().toLowerCase();
    const filtered = files.filter((file) => {
      const isWeight = isMainModelWeightFile(file.name);
      if (filter === "weights" && !isWeight) return false;
      if (filter === "aux" && isWeight) return false;
      if (filter === "runnable") {
        const vram = vramByFile.get(file.name);
        if (!isWeight || vram?.level === "exceed") return false;
      }
      if (query) {
        const quant = quantBadge(file.name).toLowerCase();
        if (!file.name.toLowerCase().includes(query) && !quant.includes(query)) return false;
      }
      return true;
    });

    const sorted = [...filtered];
    sorted.sort((a, b) => {
      if (sortBy === "date") {
        const da = a.updatedAt ?? "";
        const db = b.updatedAt ?? "";
        if (da !== db) return db.localeCompare(da);
        return a.name.localeCompare(b.name);
      }
      if (sortBy === "size-asc") return a.sizeBytes - b.sizeBytes || a.name.localeCompare(b.name);
      if (sortBy === "size-desc") return b.sizeBytes - a.sizeBytes || a.name.localeCompare(b.name);
      // 默认名称排序时：保留偏好量化置顶
      const am = isPreferredFile(a.name) ? 0 : 1;
      const bm = isPreferredFile(b.name) ? 0 : 1;
      return am - bm || a.name.localeCompare(b.name);
    });
    return sorted;
  }, [files, search, filter, sortBy, vramByFile, preferredBits]);

  const showGroupHeaders = Boolean(
    visibleFiles &&
    filter === "all" &&
    sortBy === "name" &&
    weightsCount > 0 &&
    auxCount > 0
  );

  const groupedVisible = useMemo(() => {
    if (!visibleFiles || !showGroupHeaders) return null;
    const weights: HfFile[] = [];
    const aux: HfFile[] = [];
    for (const file of visibleFiles) {
      if (isMainModelWeightFile(file.name)) weights.push(file);
      else aux.push(file);
    }
    return { weights, aux };
  }, [visibleFiles, showGroupHeaders]);

  const vramTotalMb = vramStatus?.totalMb ?? hardwareInfo?.vramTotalMb ?? 0;
  const gpuSummary = vramTotalMb > 0
    ? (vramStatus?.freeMb != null
        ? t("explore.modalGpuFreeInfo", { vram: (vramTotalMb / 1024).toFixed(1), free: (vramStatus.freeMb / 1024).toFixed(1) })
        : t("explore.modalGpuInfo", { vram: (vramTotalMb / 1024).toFixed(1) }))
    : null;

  const slashIndex = model.id.indexOf("/");
  const repoAuthor = slashIndex > 0 ? model.id.slice(0, slashIndex) : "";
  const repoName = slashIndex > 0 ? model.id.slice(slashIndex + 1) : model.id;

  const freeRatio = diskUsage && diskUsage.totalBytes > 0
    ? Math.max(0, Math.min(100, Math.round((diskUsage.freeBytes / diskUsage.totalBytes) * 100)))
    : null;
  const diskBarLevel = freeRatio == null ? "ok" : freeRatio <= 10 ? "danger" : freeRatio <= 22 ? "warn" : "ok";

  const showToolbar = !filesLoading && !filesError && files !== null && files.length > 0;
  const showGroupTabs = weightsCount > 0 && auxCount > 0;
  const showRunnableTab = hasExceed && runnableCount > 0;

  const renderRow = (file: HfFile) => (
    <FileRow
      key={file.name}
      file={file}
      modelId={model.id}
      allFiles={files}
      hardware={hardwareInfo}
      vramStatus={vramStatus}
      vramAssessment={vramByFile.get(file.name)}
      reserveDateSlot={hasAnyDate}
      reserveVramSlot={hasAnyVram}
      disabled={false}
      preferred={isPreferredFile(file.name)}
      queued={queuedKeys.has(model.id + "::" + file.name)}
      progress={progressMap[model.id + "::" + file.name]}
      onDownload={onDownloadFile}
      onCancel={onCancelDownloadFile}
    />
  );

  return (
    <div className="file-modal-backdrop" onMouseDown={(event) => event.target === event.currentTarget && onClose()}>
      <section className="file-modal">
        <header className="file-modal-header">
          <div className="file-modal-identity">
            <ModelAvatar author={model.author} source={model.source} />
            <div className="file-modal-head">
              <div className="file-modal-title">
                <strong title={model.id}>
                  {repoAuthor ? <span className="file-modal-author">{repoAuthor} / </span> : null}
                  <span>{repoName}</span>
                </strong>
                <button
                  className="hf-model-link"
                  type="button"
                  title={model.source === "ms" ? t("explore.openOnMs") : t("explore.openOnHf")}
                  aria-label={model.source === "ms" ? t("explore.openOnMs") : t("explore.openOnHf")}
                  onClick={() => {
                    if (model.source === "ms") openMs(model.id);
                    else openHf(model.id);
                  }}
                >
                  <ExternalLink size={14} />
                </button>
              </div>
              <div className="file-modal-stats">
                <span className="file-modal-stat likes">
                  <Star size={12} fill="currentColor" />
                  <span>{model.likes.toLocaleString()}</span>
                </span>
                <span className="file-modal-stat">
                  <Download size={12} />
                  <span>{model.downloads.toLocaleString()}</span>
                </span>
                <span className="file-modal-stat-dot" aria-hidden="true">·</span>
                <span className="file-modal-stat">
                  {t("explore.fileCount", { count: files !== null ? files.length : (model.ggufCount >= 0 ? model.ggufCount : "—") })}
                </span>
                {gpuSummary ? (
                  <span className="file-modal-gpu-pill">
                    <span className="file-modal-gpu-dot" aria-hidden="true" />
                    <span>{gpuSummary}</span>
                  </span>
                ) : null}
              </div>
            </div>
          </div>
          <button className="ghost-icon" title={t("ariaClose")} onClick={onClose}><X size={18} /></button>
        </header>

        {showToolbar ? (
          <div className="file-modal-toolbar">
            <div className="file-modal-toolbar-left">
              <div className="file-modal-search">
                <Search size={13} className="file-modal-search-icon" />
                <input
                  type="text"
                  value={search}
                  onChange={(e) => setSearch(e.target.value)}
                  placeholder={t("explore.modalSearchPlaceholder")}
                />
                {search ? (
                  <button
                    type="button"
                    className="file-modal-search-clear"
                    aria-label={t("clearSearch")}
                    onClick={() => setSearch("")}
                  >
                    <X size={12} />
                  </button>
                ) : null}
              </div>

              {(showGroupTabs || showRunnableTab) ? (
                <div className="file-modal-tabs" role="tablist">
                  <button
                    type="button"
                    role="tab"
                    aria-selected={filter === "all"}
                    className={cn("file-modal-tab", filter === "all" && "active")}
                    onClick={() => setFilter("all")}
                  >
                    <span>{t("explore.modalFilterAll")}</span>
                    <em>{files.length}</em>
                  </button>
                  {showGroupTabs ? (
                    <>
                      <button
                        type="button"
                        role="tab"
                        aria-selected={filter === "weights"}
                        className={cn("file-modal-tab", filter === "weights" && "active")}
                        onClick={() => setFilter("weights")}
                      >
                        <span>{t("explore.modalFilterWeights")}</span>
                        <em>{weightsCount}</em>
                      </button>
                      <button
                        type="button"
                        role="tab"
                        aria-selected={filter === "aux"}
                        className={cn("file-modal-tab", filter === "aux" && "active")}
                        onClick={() => setFilter("aux")}
                      >
                        <span>{t("explore.modalFilterAux")}</span>
                        <em>{auxCount}</em>
                      </button>
                    </>
                  ) : null}
                  {showRunnableTab ? (
                    <button
                      type="button"
                      role="tab"
                      aria-selected={filter === "runnable"}
                      className={cn("file-modal-tab", filter === "runnable" && "active")}
                      onClick={() => setFilter("runnable")}
                    >
                      <span>{t("explore.modalFilterRunnable")}</span>
                    </button>
                  ) : null}
                </div>
              ) : null}
            </div>

            <div className="file-modal-sort">
              <span>{t("explore.modalSortLabel")}</span>
              <select value={sortBy} onChange={(e) => setSortBy(e.target.value as ModalSort)}>
                <option value="name">{t("explore.modalSortName")}</option>
                {hasAnyDate ? <option value="date">{t("explore.modalSortDate")}</option> : null}
                <option value="size-asc">{t("explore.modalSortSizeAsc")}</option>
                <option value="size-desc">{t("explore.modalSortSizeDesc")}</option>
              </select>
            </div>
          </div>
        ) : null}

        {showToolbar && visibleFiles && visibleFiles.length > 0 ? (
          <div className="file-modal-cols" aria-hidden="true">
            <div className="file-modal-cols-main">
              <span>{t("explore.modalColFile")}</span>
            </div>
            <div className="file-modal-cols-side">
              <div className="hf-file-meta-group">
                {hasAnyDate ? <span className="file-modal-col-date">{t("explore.modalColDate")}</span> : null}
                {hasAnyDate ? <span className="hf-file-meta-sep" style={{ opacity: 0 }} /> : null}
                <span className="file-modal-col-size">{t("explore.modalColSize")}</span>
              </div>
              {hasAnyVram ? <span className="file-modal-col-vram">{t("explore.modalColVram")}</span> : null}
              <span className="file-modal-col-action">{t("explore.modalColAction")}</span>
            </div>
          </div>
        ) : null}

        <div className="file-modal-body">
          {filesLoading && <span className="hf-files-hint"><Loader2 size={13} className="spin" />{t("explore.loading")}</span>}
          {filesError && <span className="hf-files-hint err">{filesError}</span>}
          {!filesLoading && !filesError && visibleFiles !== null && (
            files && files.length === 0
              ? <span className="hf-files-hint">{t("explore.emptyFiles")}</span>
              : visibleFiles.length === 0
                ? <span className="hf-files-hint">{t("explore.modalEmptyFiltered")}</span>
                : groupedVisible ? (
                  <div className="hf-files-list grouped">
                    {groupedVisible.weights.length > 0 ? (
                      <div className="hf-files-group">
                        <div className="hf-files-group-head">
                          <span>{t("explore.modalGroupWeights")}</span>
                          <em>{groupedVisible.weights.length}</em>
                        </div>
                        <div className="hf-files-group-rows">
                          {groupedVisible.weights.map(renderRow)}
                        </div>
                      </div>
                    ) : null}
                    {groupedVisible.aux.length > 0 ? (
                      <div className="hf-files-group">
                        <div className="hf-files-group-head">
                          <span>{t("explore.modalGroupAux")}</span>
                          <em>{groupedVisible.aux.length}</em>
                        </div>
                        <div className="hf-files-group-rows">
                          {groupedVisible.aux.map(renderRow)}
                        </div>
                      </div>
                    ) : null}
                  </div>
                ) : (
                  <div className="hf-files-list">
                    {visibleFiles.map(renderRow)}
                  </div>
                )
          )}
        </div>

        <footer className="file-modal-footer">
          <div className="file-modal-storage" title={diskUsage?.path ?? undefined}>
            {diskUsage ? (
              <span className="file-modal-disk-info">
                <HardDrive size={13} />
                <span>{t("explore.diskFreeLabel", { free: formatBytes(diskUsage.freeBytes) })}</span>
                {freeRatio !== null ? (
                  <span className="file-modal-disk-bar" aria-hidden="true">
                    <span className={cn("file-modal-disk-fill", diskBarLevel)} style={{ width: `${freeRatio}%` }} />
                  </span>
                ) : null}
              </span>
            ) : null}
            <button type="button" className="file-modal-dir-btn" onClick={() => void onPickModelsDir()}>
              <FolderOpen size={12} />
              <span>{t("explore.changeDir")}</span>
            </button>
          </div>
          <button type="button" className="secondary-button compact" onClick={onClose}>{t("ariaClose")}</button>
        </footer>
      </section>
    </div>
  );
}
