import { Check, Download, Loader2, Star, X } from "lucide-react";
import { useI18n } from "../../i18n";
import type { GpuVramStatus, HardwareInfo } from "../../tauri";
import type { HfFile, ModelDownloadProgress } from "../../types";
import { cn, fileName, formatBytes, humanSpeed } from "../../utils";
import { formatFileUpdatedDate, quantBadge, quantBadgeTier } from "./modelUtils";
import { assessExploreFileVram, resolveExploreAuxBadge, type ExploreVramAssessment } from "./vramFit";

interface FileRowProps {
  file: HfFile;
  modelId?: string;
  allFiles?: HfFile[] | null;
  hardware?: HardwareInfo | null;
  vramStatus?: GpuVramStatus | null;
  vramAssessment?: ExploreVramAssessment | null;
  reserveDateSlot?: boolean;
  reserveVramSlot?: boolean;
  progress?: ModelDownloadProgress;
  disabled: boolean;
  queued: boolean;
  preferred?: boolean;
  onDownload: (file: HfFile) => void;
  onCancel?: (file: HfFile) => void;
}

export default function FileRow({
  file,
  modelId,
  allFiles,
  hardware,
  vramStatus,
  vramAssessment,
  reserveDateSlot,
  reserveVramSlot,
  progress,
  disabled,
  queued,
  preferred,
  onDownload,
  onCancel,
}: FileRowProps) {
  const { t } = useI18n();
  const active = progress !== undefined && progress.phase !== "paused" && progress.phase !== "cancelled" && progress.phase !== "error";
  const quant = quantBadge(file.name);
  const quantTier = quant ? quantBadgeTier(quant) : null;
  const speed = active ? humanSpeed(progress.speedBps) : "";
  const vram = vramAssessment !== undefined ? vramAssessment : assessExploreFileVram(file, allFiles, hardware, vramStatus, t, modelId);
  const statusTag = vram ?? resolveExploreAuxBadge(file, t);
  const updated = formatFileUpdatedDate(file.updatedAt);
  const showDateColumn = Boolean(speed || updated || reserveDateSlot);
  const showVramColumn = Boolean(statusTag || reserveVramSlot);

  return (
    <div className={cn("hf-file-row", preferred && "hf-file-row-preferred", active && "downloading")}>
      <div className="hf-file-main">
        {preferred && <Star size={12} className="hf-file-star" fill="currentColor" />}
        {quant && (
          <span className={cn("hf-quant-badge", preferred ? "preferred" : `tier-${quantTier}`)}>
            {quant}
          </span>
        )}
        <span className="hf-file-quant" title={file.name}>{fileName(file.name)}</span>
      </div>
      <div className="hf-file-side">
        <div className="hf-file-meta-group">
          {showDateColumn ? (
            speed ? (
              <span className="hf-file-speed">{speed}</span>
            ) : (
              <span className="hf-file-date" title={updated ? t("explore.metaUpdated", { date: updated.full }) : undefined}>
                {updated ? updated.date : ""}
              </span>
            )
          ) : null}
          {showDateColumn ? (
            <span
              className="hf-file-meta-sep"
              aria-hidden="true"
              style={speed || updated ? undefined : { visibility: "hidden" }}
            />
          ) : null}
          <span className="hf-file-size">{formatBytes(file.sizeBytes)}</span>
        </div>
        {showVramColumn ? (
          <span className="hf-file-vram-slot">
            {statusTag ? <span className={cn("hf-vram-tag", statusTag.level)} title={statusTag.title}>{statusTag.label}</span> : null}
          </span>
        ) : null}
        {active ? (
          <button
            type="button"
            className="secondary-button compact settings-action-btn hf-download-btn downloading"
            title={t("explore.cancel")}
            onClick={() => onCancel?.(file)}
          >
            <span
              className="btn-progress-fill"
              style={{ width: `${Math.min(100, Math.max(0, progress.percent))}%` }}
            />
            <span className="btn-content-downloading">
              <Loader2 size={12} className="spin" />
              <em>{progress.percent}%</em>
            </span>
            <span className="btn-content-cancel">
              <X size={13} />
              <span>{t("explore.cancel")}</span>
            </span>
          </button>
        ) : queued ? (
          <button
            type="button"
            className="secondary-button compact settings-action-btn hf-download-btn queued"
            title={t("explore.cancel")}
            onClick={() => onCancel?.(file)}
          >
            <span className="btn-content-queued">
              <Check size={12} />
              <span>{t("explore.inQueue")}</span>
            </span>
            <span className="btn-content-cancel">
              <X size={13} />
              <span>{t("explore.cancel")}</span>
            </span>
          </button>
        ) : (
          <button type="button" className="secondary-button compact settings-action-btn hf-download-btn" disabled={disabled} onClick={() => onDownload(file)}>
            <Download size={12} />
            <span>{t("explore.downloadShort")}</span>
          </button>
        )}
      </div>
    </div>
  );
}
