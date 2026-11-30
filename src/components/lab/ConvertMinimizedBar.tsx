import { AlertTriangle, ArrowRightLeft, Check, Loader2, Maximize2, X } from "lucide-react";
import { useI18n } from "../../i18n";
import type { ModelAsset, NinferConvertProgress, NinferConvertResult } from "../../types";
import { cn, modelTitle } from "../../utils";

interface Props {
  targetModel: ModelAsset;
  converting: boolean;
  convertProgress: NinferConvertProgress | null;
  convertResult: NinferConvertResult | null;
  convertError: string | null;
  onExpand: () => void;
  onClose: () => void;
}

/** 右下角悬浮的最小化转换任务条（允许转换弹窗收起至后台继续执行） */
export default function ConvertMinimizedBar({
  targetModel,
  converting,
  convertProgress,
  convertResult,
  convertError,
  onExpand,
  onClose,
}: Props) {
  const { t } = useI18n();

  return (
    <div
      className={cn(
        "convert-minimized-bar",
        convertResult && "done",
        convertError && "err",
      )}
    >
      {converting && convertProgress && (
        <div
          className="convert-minimized-progress"
          style={{ width: `${Math.min(100, convertProgress.percent)}%` }}
        />
      )}
      <div className="convert-minimized-main">
        <div className="convert-minimized-icon">
          {converting ? (
            <Loader2 size={14} className="spin" />
          ) : convertResult ? (
            <Check size={14} />
          ) : convertError ? (
            <AlertTriangle size={14} />
          ) : (
            <ArrowRightLeft size={14} />
          )}
        </div>
        <div className="convert-minimized-text">
          <strong>
            {converting
              ? t("convert.minimizedConverting", { model: modelTitle(targetModel) })
              : convertResult
                ? t("convert.minimizedDone", { model: modelTitle(targetModel) })
                : convertError
                  ? t("convert.minimizedFailed", { model: modelTitle(targetModel) })
                  : t("convert.minimizedReady", { model: modelTitle(targetModel) })}
          </strong>
          <span style={{ fontVariantNumeric: "tabular-nums" }}>
            {converting
              ? `${convertProgress?.percent ?? 0}% · ${convertProgress?.message || t("convert.converting")}`
              : convertResult
                ? convertResult.outputPath
                : convertError || t("convert.minimizeHint")}
          </span>
        </div>
      </div>
      <div className="convert-minimized-actions">
        <button
          type="button"
          className="secondary-button compact"
          onClick={onExpand}
        >
          <Maximize2 size={12} />
          {t("convert.expand")}
        </button>
        {!converting && (
          <button
            type="button"
            className="ghost-icon"
            aria-label={t("ariaClose")}
            onClick={onClose}
          >
            <X size={14} />
          </button>
        )}
      </div>
    </div>
  );
}
