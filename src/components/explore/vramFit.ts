import type { MessageKey } from "../../i18n";
import type { GpuVramStatus, HardwareInfo } from "../../tauri";
import type { HfFile, Profile } from "../../types";

export type ExploreVramLevel = "fit" | "tight" | "partial" | "exceed" | "aux";

export interface ExploreAuxBadge {
  level: "vision" | "aux";
  label: string;
  title: string;
}

export interface ExploreVramAssessment {
  level: ExploreVramLevel;
  label: string;
  title: string;
  totalBytes: number;
  splitTotal: number | null;
}

type TranslateFn = (key: MessageKey, vars?: Record<string, string | number>) => string;

const MIB = 1024 * 1024;
const GIB = 1024 * 1024 * 1024;
const SPLIT_SHARD_RE = /^(.*)[-_](\d+)[-_]of[-_](\d+)\.gguf$/i;

/** 解析 GGUF 分卷文件名（如 `model-Q4_K_M-00001-of-00005.gguf`），非分卷返回 null。 */
export function parseSplitShardName(name: string): { prefix: string; part: number; total: number } | null {
  const match = name.trim().match(SPLIT_SHARD_RE);
  if (!match) return null;
  const part = Number(match[2]);
  const total = Number(match[3]);
  if (!Number.isInteger(part) || !Number.isInteger(total) || total < 2 || part < 1 || part > total) {
    return null;
  }
  return { prefix: match[1], part, total };
}

/** 计算模型文件实际完整权重体积（分卷 GGUF 自动聚合整组大小）。 */
export function resolveExploreModelSize(
  file: HfFile,
  allFiles?: HfFile[] | null,
): { totalBytes: number; splitTotal: number | null } {
  const shard = parseSplitShardName(file.name);
  if (!shard) {
    return { totalBytes: file.sizeBytes, splitTotal: null };
  }
  const key = shard.prefix.toLowerCase();
  const matched = (allFiles ?? []).filter((item) => {
    const parsed = parseSplitShardName(item.name);
    return parsed !== null && parsed.total === shard.total && parsed.prefix.toLowerCase() === key;
  });
  if (matched.length === shard.total && matched.every((item) => item.sizeBytes > 0)) {
    const totalBytes = matched.reduce((sum, item) => sum + item.sizeBytes, 0);
    return { totalBytes, splitTotal: shard.total };
  }
  if (matched.length > 0) {
    const knownSum = matched.reduce((sum, item) => sum + Math.max(0, item.sizeBytes), 0);
    if (knownSum > 0) {
      return { totalBytes: Math.round((knownSum / matched.length) * shard.total), splitTotal: shard.total };
    }
  }
  return { totalBytes: file.sizeBytes * shard.total, splitTotal: shard.total };
}

/** 识别独立的 N-gram / Engram 共享嵌入表 GGUF（如 Qwen4-35B-A3B-ngram-BF16.gguf / *-engram-Q8_0.gguf） */
export function isNgramAuxFile(name: string): boolean {
  const lower = name.toLowerCase();
  if (!lower.endsWith(".gguf")) return false;
  const base = lower.split(/[\\/]/).pop() || lower;
  if (parseSplitShardName(base)) return false;
  const stem = base.slice(0, -5);
  return stem.split(/[-_.\s]+/).some((tok) => tok === "ngram" || tok === "engram");
}

/** 识别多模态视觉投影文件（mmproj） */
export function isMmprojAuxFile(name: string): boolean {
  const lower = name.toLowerCase();
  return /(^|[-_./])mmproj/i.test(lower);
}

/** 识别独立附属投机解码草稿权重（mtp-* / dspark-* / dflash-* / draft-*） */
export function isDraftAuxFile(name: string): boolean {
  const lower = name.toLowerCase();
  if (!lower.endsWith(".gguf") && !lower.endsWith(".ninfer") && !lower.endsWith(".basalt")) return false;
  const base = lower.split(/[\\/]/).pop() || lower;
  return /^(mtp|dspark|dflash\d?|draft)[-_]/i.test(base);
}

const DRAFT_SPEC_RE = /^(dflash\d?|dspark)[-_]/i;
const DRAFT_SIMPLE_RE = /^(mtp|draft)[-_]/i;

/** 草稿文件对应的投机采样模式：DFlash 家族走 dflash，传统外置 / MTP GGUF 走 draft */
export function draftSpecModeForAux(name: string): "dflash" | "draft" | null {
  const base = name.toLowerCase().split(/[\\/]/).pop() || name.toLowerCase();
  if (DRAFT_SPEC_RE.test(base)) return "dflash";
  if (DRAFT_SIMPLE_RE.test(base)) return "draft";
  return null;
}

function stemTokens(name: string): string[] {
  const base = (name.split(/[\\/]/).pop() || name).replace(/\.[^.\\/]+$/, "");
  return base.toLowerCase().split(/[-_.\s]+/).filter(Boolean);
}

/** 统计主模型与附属文件去掉类型标记后的公共词缀长度（量化后缀不同不影响匹配） */
function auxMatchScore(mainPath: string, auxPath: string, kind: "mmproj" | "draft"): number {
  const mainTokens = stemTokens(mainPath);
  let auxTokens = stemTokens(auxPath);
  if (kind === "mmproj") {
    const idx = auxTokens.indexOf("mmproj");
    if (idx >= 0) auxTokens = auxTokens.filter((_, i) => i !== idx);
  } else if (auxTokens.length && (DRAFT_SPEC_RE.test(auxTokens[0] + "-") || DRAFT_SIMPLE_RE.test(auxTokens[0] + "-"))) {
    auxTokens = auxTokens.slice(1);
  }
  let score = 0;
  while (score < Math.min(mainTokens.length, auxTokens.length) && mainTokens[score] === auxTokens[score]) score++;
  return score;
}

/** 在同目录候选中挑选与主模型最匹配的附属文件（mmproj / 草稿）；无足够共同词缀时返回 null */
export function matchAuxSibling(mainPath: string, candidates: string[], kind: "mmproj" | "draft"): string | null {
  const mainTokens = stemTokens(mainPath);
  const need = Math.min(3, mainTokens.length);
  let best: string | null = null;
  let bestScore = need - 1;
  for (const candidate of candidates) {
    if (candidate.toLowerCase() === mainPath.toLowerCase()) continue;
    const base = candidate.split(/[\\/]/).pop() || candidate;
    if (kind === "mmproj" ? !isMmprojAuxFile(base) : !isDraftAuxFile(base)) continue;
    const score = auxMatchScore(mainPath, candidate, kind);
    if (score >= need && (score > bestScore || (score === bestScore && best !== null && candidate.toLowerCase() < best.toLowerCase()))) {
      best = candidate;
      bestScore = score;
    }
  }
  return best;
}

/** 把同目录附属文件挂到预设上：仅补空字段，不覆盖已手动设置的路径与投机模式 */
export function applyAuxMountToProfile(profile: Profile, auxPath: string, kind: "mmproj" | "draft"): Profile {
  if (kind === "mmproj") {
    if (profile.mmprojPath?.trim()) return profile;
    return { ...profile, mmprojPath: auxPath };
  }
  if (profile.mtpDraftPath?.trim() || profile.mtp || (profile.specType && profile.specType !== "none")) return profile;
  const mode = draftSpecModeForAux(auxPath);
  if (!mode) return profile;
  return {
    ...profile,
    mtpDraftPath: auxPath,
    specType: mode,
    mtp: false,
    ...(mode === "dflash" ? { specDraftNMax: 4 } : {}),
  };
}

/** 判断是否为可直接加载的主模型权重文件（用于弹窗内「主权重 / 附属组件」分组） */
export function isMainModelWeightFile(name: string): boolean {
  const lower = name.toLowerCase();
  if (!lower.endsWith(".gguf") && !lower.endsWith(".ninfer") && !lower.endsWith(".basalt")) return false;
  if (isMmprojAuxFile(lower)) return false;
  if (isNgramAuxFile(lower)) return false;
  if (isDraftAuxFile(lower)) return false;
  return true;
}

function isRunnableModelFile(name: string): boolean {
  return isMainModelWeightFile(name);
}

/** 识别稀疏 MoE 架构模型（如 35B-A3B / 26B-A4B / 8x7B / Inkling-2 / DeepSeek-V3 等） */
export function isMoeExploreModel(fileName: string, modelId?: string | null): boolean {
  const probe = `${modelId ?? ""} ${fileName}`.toLowerCase();
  // 显式激活参数标注（如 35B-A3B、26B-A4B、235B-A22B、30B_A3B）
  if (/\b\d+(?:\.\d+)?b[-_]?a\d+(?:\.\d+)?b\b/i.test(probe)) return true;
  // 经典多专家乘法记法（如 8x7B、8x22B、16x3.8B）
  if (/\b\d+x\d+(?:\.\d+)?b\b/i.test(probe)) return true;
  // 显式 MoE / 已知稀疏专家家族名
  if (/(^|[-_./\s])(moe|mixtral|inkling[-_ ]?2|deepseek[-_ ]?(?:v2\.5|v3|r1))\b/i.test(probe)) return true;
  return false;
}

const fmtGb = (mb: number): string => (mb / 1024).toFixed(1);

/** 为多模态视觉投影（mmproj）与独立草稿模型提供展示用辅助标签（不影响 assessExploreFileVram 的显存评估语义）。 */
export function resolveExploreAuxBadge(
  file: HfFile,
  t: TranslateFn,
): ExploreAuxBadge | null {
  if (!file.sizeBytes || file.sizeBytes <= 0) return null;
  if (isMmprojAuxFile(file.name)) {
    const sizeGb = (file.sizeBytes / GIB).toFixed(2);
    return {
      level: "vision",
      label: t("explore.vramVisionAux"),
      title: t("explore.vramTipVisionAux", { size: sizeGb }),
    };
  }
  if (isDraftAuxFile(file.name)) {
    const sizeGb = (file.sizeBytes / GIB).toFixed(2);
    return {
      level: "aux",
      label: t("explore.vramDraftAux"),
      title: t("explore.vramTipDraftAux", { size: sizeGb }),
    };
  }
  return null;
}

/**
 * 结合本机实时显卡显存 / 系统内存评估社区模型文件的可运行性，返回分级徽标与详细提示。
 * 非模型文件（如 README / config / mmproj）或无大小信息时返回 null。
 */
export function assessExploreFileVram(
  file: HfFile,
  allFiles: HfFile[] | null | undefined,
  hardware: Pick<HardwareInfo, "vramTotalMb" | "systemRamMb" | "gpuName"> | null | undefined,
  vramStatus: Pick<GpuVramStatus, "totalMb" | "freeMb"> | null | undefined,
  t: TranslateFn,
  modelId?: string | null,
): ExploreVramAssessment | null {
  if (isNgramAuxFile(file.name) && file.sizeBytes && file.sizeBytes > 0) {
    const sizeGb = (file.sizeBytes / GIB).toFixed(1);
    return {
      level: "aux",
      label: t("explore.vramNgramAux"),
      title: t("explore.vramTipNgramAux", { size: sizeGb }),
      totalBytes: file.sizeBytes,
      splitTotal: null,
    };
  }
  if (!isRunnableModelFile(file.name) || !file.sizeBytes || file.sizeBytes <= 0) {
    return null;
  }

  const { totalBytes, splitTotal } = resolveExploreModelSize(file, allFiles);
  const sizeGb = (totalBytes / GIB).toFixed(1);
  const vramMb = vramStatus?.totalMb ?? hardware?.vramTotalMb ?? 0;
  const freeMb = vramStatus?.freeMb ?? null;
  const ramMb = hardware?.systemRamMb ?? 0;

  if (vramMb <= 0) {
    const gb = totalBytes / GIB;
    const label = gb >= 24
      ? t("explore.vramShare")
      : gb >= 8
        ? t("explore.vramFit", { vram: "16G" })
        : t("explore.vramLight");
    const level: ExploreVramLevel = gb >= 24 ? "partial" : "fit";
    const title = splitTotal
      ? t("explore.vramTooltipSplitFallback", { size: sizeGb, count: splitTotal })
      : t("explore.vramTooltipFallback", { size: sizeGb });
    return { level, label, title, totalBytes, splitTotal };
  }

  const isNinfer = file.name.toLowerCase().endsWith(".ninfer");
  const weightsMb = totalBytes / MIB;
  const overheadMb = isNinfer ? 1536 + weightsMb * 0.02 : 384 + weightsMb * 0.045;
  const safeBudgetMb = Math.max(0, Math.min(vramMb * 0.93, vramMb - 1024));
  const tightBudgetMb = Math.max(0, vramMb - 512);
  const minKvMb = Math.min(1536, Math.max(256, weightsMb * 0.08));
  const comfortKvMb = Math.min(3072, Math.max(512, weightsMb * 0.22));
  const minRequiredMb = weightsMb + overheadMb + minKvMb;
  const comfortRequiredMb = weightsMb + overheadMb + comfortKvMb;

  const vramGb = fmtGb(vramMb);
  const freeNote = freeMb != null
    ? (freeMb < minRequiredMb
        ? t("explore.vramFreeTightNote", { free: fmtGb(freeMb) })
        : t("explore.vramFreeOkNote", { free: fmtGb(freeMb) }))
    : "";
  const sizePart = splitTotal
    ? t("explore.vramSizeSplitPart", { size: sizeGb, count: splitTotal })
    : t("explore.vramSizePart", { size: sizeGb });

  if (comfortRequiredMb <= safeBudgetMb) {
    return {
      level: "fit",
      label: t("explore.vramFitGpu"),
      title: `${sizePart} · ${t("explore.vramTipFit", { need: fmtGb(comfortRequiredMb), vram: vramGb })}${freeNote}`,
      totalBytes,
      splitTotal,
    };
  }

  if (minRequiredMb <= safeBudgetMb || weightsMb + overheadMb + 256 <= tightBudgetMb) {
    return {
      level: "tight",
      label: t("explore.vramTightGpu"),
      title: `${sizePart} · ${t("explore.vramTipTight", { need: fmtGb(minRequiredMb), vram: vramGb })}${freeNote}`,
      totalBytes,
      splitTotal,
    };
  }

  if (isNinfer) {
    return {
      level: "exceed",
      label: t("explore.vramExceed"),
      title: `${sizePart} · ${t("explore.vramTipNinferExceed", { need: fmtGb(minRequiredMb), vram: vramGb })}${freeNote}`,
      totalBytes,
      splitTotal,
    };
  }

  // 密集模型权重卸载比例低于 ~72% 时，大量层需落回系统内存读写，交互生成速度极慢，直接提示显存不足；
  // 稀疏 MoE 模型（如 35B-A3B / 26B-A4B）每 token 仅激活小比例专家，配合 PolyStrata / -ncmoe 只需约 30%+ 权重常驻显存即可流畅运行
  const isMoe = isMoeExploreModel(file.name, modelId);
  const availableForWeightsMb = Math.max(0, safeBudgetMb - overheadMb - minKvMb);
  const offloadRatio = weightsMb > 0 ? availableForWeightsMb / weightsMb : 0;

  if (ramMb > 0 && minRequiredMb > vramMb + ramMb * 0.85) {
    return {
      level: "exceed",
      label: t("explore.vramExceed"),
      title: `${sizePart} · ${t("explore.vramTipMemExceed", { vram: vramGb, ram: fmtGb(ramMb) })}${freeNote}`,
      totalBytes,
      splitTotal,
    };
  }

  const minResidentRatio = isMoe ? 0.30 : 0.72;
  if (offloadRatio < minResidentRatio) {
    const pct = Math.max(1, Math.min(99, Math.round(offloadRatio * 100)));
    return {
      level: "exceed",
      label: t("explore.vramExceed"),
      title: `${sizePart} · ${t("explore.vramTipHeavyCpu", { vram: vramGb, pct })}${freeNote}`,
      totalBytes,
      splitTotal,
    };
  }

  if (isMoe) {
    const pct = Math.max(1, Math.min(99, Math.round(offloadRatio * 100)));
    return {
      level: "partial",
      label: t("explore.vramMoePartial"),
      title: `${sizePart} · ${t("explore.vramTipMoePartial", { vram: vramGb, pct })}${freeNote}`,
      totalBytes,
      splitTotal,
    };
  }

  return {
    level: "partial",
    label: t("explore.vramPartialCpu"),
    title: `${sizePart} · ${t("explore.vramTipPartial", { vram: vramGb })}${freeNote}`,
    totalBytes,
    splitTotal,
  };
}
