import { useCallback, useEffect, useRef, useState } from "react";
import type { Dispatch, MutableRefObject, SetStateAction } from "react";
import { DEFAULT_BASALT_PROFILES, DEFAULT_NINFER_PROFILES, DEFAULT_PROFILES, uid } from "../data";
import { buildAutoProfiles, nvfp4SupportedOf, pickBasaltEngine } from "../autoProfiles";
import { applyAuxMountToProfile, isDraftAuxFile, isMmprojAuxFile, isNgramAuxFile, matchAuxSibling, parseSplitShardName } from "../components/explore/vramFit";
import { findAuxSiblings, findSplitGroup, getGpuVramStatus, getHardwareInfo, getModelsDir, hfCancelDownload, hfClearDownload, hfDownload, hfDownloadUrl, hfPauseDownload, inspectGguf, isTauri, msDownload, onModelDownloadProgress, removeLocalFile, revealInFolder } from "../tauri";
import type { Profile } from "../types";
import type { ActiveDownload, AppConfig, CommunitySource, DiskUsage, DownloadErrorCode, DownloadErrorPayload, ModelAsset, ModelDownloadProgress } from "../types";
import { ACCENTS, fileName, parseQuantization } from "../utils";
import type { AppendLog, PersistConfig, Translate } from "./types";

/** 下载任务持久化 key：重开程序后恢复任务列表（含未完成的断点续传） */
const DOWNLOADS_STORAGE_KEY = "cookllm.downloads";
/** 自动续传全局一次性标记（StrictMode 双挂载 / 组件重建不会重复发起） */
let autoResumeTriggered = false;

function loadStoredDownloads(): ActiveDownload[] {
  try {
    const raw = localStorage.getItem(DOWNLOADS_STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw) as ActiveDownload[];
    return Array.isArray(parsed) ? parsed.map((item) => ({ ...item, taskId: item.taskId || uid("download") })) : [];
  } catch {
    return [];
  }
}

function toDownloadError(error: unknown): DownloadErrorPayload {
  if (typeof error === "object" && error !== null) {
    const payload = error as Partial<DownloadErrorPayload>;
    if (typeof payload.code === "string" && typeof payload.message === "string") {
      return { code: payload.code as DownloadErrorCode, message: payload.message };
    }
  }
  return { code: "download_failed", message: error instanceof Error ? error.message : String(error) };
}

interface UseDownloadsOptions {
  config: AppConfig;
  configRef: MutableRefObject<AppConfig>;
  configReady: boolean;
  persist: PersistConfig;
  setToast: (message: string) => void;
  appendLog: AppendLog;
  setSelectedProfiles: Dispatch<SetStateAction<Record<string, string>>>;
  t: Translate;
}

/** 社区探索下载任务：任务池、进度订阅、暂停/续传/取消/删除，以及下载完成后的模型入库 */
export function useDownloads({ config, configRef, configReady, persist, setToast, appendLog, setSelectedProfiles, t }: UseDownloadsOptions) {
  /** 社区探索：下载中任务（持久化到 localStorage，重开程序后恢复并自动续传） */
  const [downloads, setDownloads] = useState<ActiveDownload[]>(loadStoredDownloads);
  /** 社区探索：模型下载实时进度（仓库::文件名 -> 进度） */
  const [modelProgress, setModelProgress] = useState<Record<string, ModelDownloadProgress>>({});
  const [diskUsage, setDiskUsage] = useState<DiskUsage | null>(null);
  /** 社区探索下载完成后刚导入的模型 id（卡片显示「刚刚导入」绿色 Badge，一定时间后消失） */
  const [justImportedIds, setJustImportedIds] = useState<Set<string>>(new Set());
  /** 下载任务镜像（供进度回调读取，避免闭包过期） */
  const downloadsRef = useRef<ActiveDownload[]>([]);
  /** 任务列表唯一变更入口：state 与镜像 ref 在同一处更新，所有下载任务的增删改都走它（消除成对双写） */
  const mutateDownloads = (updater: (previous: ActiveDownload[]) => ActiveDownload[]) => {
    setDownloads((previous) => {
      const next = updater(previous);
      downloadsRef.current = next;
      return next;
    });
  };
  const pauseRequestedRef = useRef<Set<string>>(new Set());
  const cancelledTaskIdsRef = useRef<Set<string>>(new Set());

  /** 重新读取模型存储目录的实时可用空间（外部删文件 / 断点清理 / 下载完成后都会变化，不能只靠启动时读一次） */
  const refreshDiskUsage = useCallback(() => {
    if (!isTauri()) return;
    void getModelsDir().then((usage) => { if (usage) setDiskUsage(usage); }).catch(() => undefined);
  }, []);

  /** 删除本地文件是异步派发的，稍等落盘后再刷新空间，避免读到删前快照 */
  const scheduleDiskRefresh = useCallback(() => {
    window.setTimeout(refreshDiskUsage, 400);
  }, [refreshDiskUsage]);

  const clearProgressKey = (repo: string, file: string) => {
    const key = repo + "::" + file;
    setModelProgress((previous) => {
      if (!previous[key]) return previous;
      const next = { ...previous };
      delete next[key];
      return next;
    });
  };

  /** 按唯一 taskId 合并更新单个下载任务（进度回调/取消/暂停/删除共用） */
  const patchByTaskId = (taskId: string, patch: Partial<ActiveDownload>) => {
    mutateDownloads((previous) => previous.map((item) => (item.taskId === taskId ? { ...item, ...patch } : item)));
  };

  /** 下载失败：记录错误信息与闭环引导类型 */
  const settleEntry = (entry: ActiveDownload, error: DownloadErrorPayload, kind?: ActiveDownload["errorKind"]): ActiveDownload => ({
    ...entry,
    status: "error",
    error: error.message || t("explore.statusError"),
    errorKind: kind,
    speedBps: 0,
    finishedAt: Date.now(),
  });

  const getTaskFilePath = (task: ActiveDownload): string => {
    if (task.path) return task.path;
    if (!diskUsage?.path) return "";
    const root = diskUsage.path.replace(/[\\/]+$/, "");
    if (task.repo === "direct-url") {
      return root + "/" + task.file;
    }
    const repoDir = task.repo.split("/").pop() || task.repo;
    const sanitized = repoDir.replace(/[^a-zA-Z0-9\-_.]/g, "_") || "model";
    return root + "/" + sanitized + "/" + task.file;
  };

  /** 清理某任务在本地的缓存文件：.part 断点文件与未入库的残留文件（已登记到模型库的文件不误删） */
  const removeTaskFiles = (task: ActiveDownload) => {
    const file = getTaskFilePath(task);
    if (file) {
      const lower = file.toLowerCase();
      const isRegistered = configRef.current.models.some((model) =>
        model.path.toLowerCase() === lower ||
        (model.splitInfo?.parts || []).some((part) => part.toLowerCase() === lower),
      );
      if (!isRegistered) {
        void removeLocalFile(file).catch(() => undefined);
      }
      void removeLocalFile(file + ".part").catch(() => undefined);
      // 分段并行下载的段级断点元数据（{file}.part.json 及其原子写临时文件），残留会导致下次续传误判进度
      void removeLocalFile(file + ".part.json").catch(() => undefined);
      void removeLocalFile(file + ".part.json.tmp").catch(() => undefined);
      // 分段并行下载的完成标记（{file}.part.done），残留会让下次启动误判「已完成未转正」
      void removeLocalFile(file + ".part.done").catch(() => undefined);
      const legacyPart = file.replace(/\.[^.\\/]+$/, ".part");
      if (legacyPart !== file) {
        void removeLocalFile(legacyPart).catch(() => undefined);
      }
    }
  };

  /** 扫描主模型同目录，把已下载的 mmproj / 草稿挂到预设上（仅补空字段） */
  const mountSiblingAux = async (mainPath: string, profiles: Profile[]): Promise<Profile[]> => {
    if (!mainPath.toLowerCase().endsWith(".gguf")) return profiles;
    const siblings = await findAuxSiblings(mainPath).catch(() => [] as string[]);
    if (!siblings.length) return profiles;
    let next = profiles;
    for (const kind of ["mmproj", "draft"] as const) {
      const matched = matchAuxSibling(mainPath, siblings, kind);
      if (matched) next = next.map((profile) => applyAuxMountToProfile(profile, matched, kind));
    }
    return next;
  };

  /** 附属文件后下载时，回填同目录已入库主模型的预设（返回是否改动） */
  const backfillAuxMount = async (auxPath: string, kind: "mmproj" | "draft"): Promise<boolean> => {
    const currentConfig = configRef.current;
    const parentOf = (p: string) => p.slice(0, Math.max(p.lastIndexOf("/"), p.lastIndexOf("\\"))).toLowerCase();
    let changed = false;
    const updatedModels = currentConfig.models.map((model) => {
      if (!model.path.toLowerCase().endsWith(".gguf") || parentOf(model.path) !== parentOf(auxPath)) return model;
      if (!matchAuxSibling(model.path, [auxPath], kind)) return model;
      const profiles = model.profiles.map((profile) => applyAuxMountToProfile(profile, auxPath, kind));
      if (profiles.every((profile, i) => profile === model.profiles[i])) return model;
      changed = true;
      return { ...model, profiles };
    });
    if (changed) await persist({ ...currentConfig, models: updatedModels });
    return changed;
  };

  /** 下载完成：仅把主模型登记为本地资产（mmproj 图识模型与草稿模型仅保存文件供预设挂载，不自动入库），badge 打上「刚刚下载」 */
  const importDownloadedModel = async (download: ActiveDownload, path: string, sizeBytes?: number) => {
    try {
      const fileBaseName = fileName(path);
      // 图识视觉模型（mmproj）是辅助模型，需通过启动参数 --mmproj 挂载在主模型预设下，不作为独立模型入库
      if (fileBaseName.toLowerCase().includes("mmproj")) {
        patchByTaskId(download.taskId, { status: "done" as const, path, finishedAt: Date.now() });
        const mounted = isMmprojAuxFile(fileBaseName) && await backfillAuxMount(path, "mmproj").catch(() => false);
        setToast(t(mounted ? "toast.downloadDoneMmprojMounted" : "toast.downloadDoneMmproj", { name: fileBaseName }));
        return;
      }
      // 独立 N-gram / Engram 共享嵌入表（如 Qwen4-35B-A3B-ngram-BF16.gguf）不作为独立模型入库，供模型仓库手动关联为分卷
      if (isNgramAuxFile(fileBaseName)) {
        patchByTaskId(download.taskId, { status: "done" as const, path, finishedAt: Date.now() });
        setToast(t("toast.downloadDoneNgram", { name: fileBaseName }));
        return;
      }
      // 独立投机解码草稿权重（dflash-* / mtp-* 等）不作为独立模型入库，文件保留供主模型预设挂载草稿
      if (isDraftAuxFile(fileBaseName)) {
        patchByTaskId(download.taskId, { status: "done" as const, path, finishedAt: Date.now() });
        const mounted = await backfillAuxMount(path, "draft").catch(() => false);
        setToast(t(mounted ? "toast.downloadDoneDraftMounted" : "toast.downloadDoneDraft", { name: fileBaseName }));
        return;
      }

      // 分卷并行下载时，若同组还有其他分卷正在下载中，先标记当前分卷完成，等全部下载完再统一探测/入库，
      // 避免提前入库或仅凭后半卷兜底生成不完整预设
      const downloadedShard = parseSplitShardName(fileBaseName);
      const hasActiveSiblingSplit = Boolean(
        downloadedShard &&
        downloadsRef.current.some((item) => {
          if (item.taskId === download.taskId || item.status !== "active") return false;
          if (item.repo !== download.repo) return false;
          const sibling = parseSplitShardName(fileName(item.file));
          return Boolean(
            sibling &&
            sibling.total === downloadedShard.total &&
            sibling.prefix.toLowerCase() === downloadedShard.prefix.toLowerCase(),
          );
        }),
      );
      if (hasActiveSiblingSplit) {
        patchByTaskId(download.taskId, { status: "done" as const, path, finishedAt: Date.now() });
        setToast(t("toast.downloadSplitPartWaiting", { name: fileBaseName }));
        return;
      }

      // 下载耗时数分钟，期间用户可能改过设置：读最新 config 而非发起下载时的闭包快照，
      // 否则 persist 会把用户中途修改的主题 / 语言 / 代理等一并回滚
      const currentConfig = configRef.current;
      const isNinfer = path.toLowerCase().endsWith(".ninfer");
      const isBasalt = path.toLowerCase().endsWith(".basalt");
      const isGguf = path.toLowerCase().endsWith(".gguf");
      const splitGroup = isGguf ? await findSplitGroup(path).catch(() => null) : null;
      if (splitGroup) {
        const existingSplitModel = currentConfig.models.find((m) =>
          m.path.toLowerCase() === splitGroup.primaryPath.toLowerCase() ||
          (m.splitInfo?.parts && m.splitInfo.parts.some((p) => splitGroup.parts.map((s) => s.toLowerCase()).includes(p.toLowerCase())))
        );
        if (existingSplitModel) {
          let merged: ModelAsset = {
            ...existingSplitModel,
            path: splitGroup.primaryPath,
            sizeBytes: splitGroup.totalBytes > 0 ? splitGroup.totalBytes : existingSplitModel.sizeBytes,
            splitInfo: {
              total: splitGroup.total,
              found: splitGroup.found,
              parts: splitGroup.parts,
              missingParts: splitGroup.missingParts && splitGroup.missingParts.length > 0 ? splitGroup.missingParts : undefined,
            },
          };
          // 先前若先下载到非首卷（读不到 GGUF 头），补齐后按首卷重新识别元数据并补全智能推荐预设
          if (!merged.splitInfo?.missingParts && existingSplitModel.metadataSource === "filename") {
            const meta = await inspectGguf(splitGroup.primaryPath).catch(() => null);
            if (meta && (meta.architecture || meta.quantization || meta.parameters)) {
              const hardware = await getHardwareInfo().catch(() => null);
              const vramStatus = await getGpuVramStatus().catch(() => null);
              const auto = buildAutoProfiles(
                meta.blockCount > 0 && meta.weightsBytes > 0
                  ? {
                      blockCount: meta.blockCount,
                      attentionLayerCount: meta.attentionLayerCount,
                      headCountKv: meta.headCountKv,
                      headDim: meta.headDim,
                      contextLength: meta.contextLength,
                      weightsBytes: meta.weightsBytes,
                      pleTableBytes: meta.pleTableBytes,
                      architecture: meta.architecture,
                      slidingLayerCount: meta.slidingLayerCount,
                      slidingWindowSize: meta.slidingWindowSize,
                      drafterBytes: meta.drafterBytes,
                    }
                  : null,
                {
                  vramMb: hardware?.vramTotalMb ?? 0,
                  vramFreeMb: vramStatus?.freeMb ?? undefined,
                  cpuThreads: hardware?.cpuThreads ?? 0,
                  systemRamMb: hardware?.systemRamMb ?? 0,
                  nvfp4Supported: nvfp4SupportedOf(hardware ?? {}),
                },
                t,
                { isNinfer, engines: currentConfig.engines },
              );
              merged = {
                ...merged,
                architecture: meta.architecture || merged.architecture,
                quantization: parseQuantization(splitGroup.primaryPath, "") || meta.quantization || merged.quantization,
                parameters: meta.parameters || merged.parameters,
                metadataSource: "gguf",
                ...(auto && existingSplitModel.profiles.length <= 1
                  ? { profiles: auto.profiles, defaultProfileId: auto.defaultProfileId }
                  : {}),
              };
            }
          }
          merged = { ...merged, profiles: await mountSiblingAux(merged.path, merged.profiles) };
          const updatedModels = currentConfig.models.map((m) => (m.id === existingSplitModel.id ? merged : m));
          patchByTaskId(download.taskId, { status: "done" as const, path, finishedAt: Date.now() });
          await persist(
            { ...currentConfig, models: updatedModels },
            merged.splitInfo?.missingParts?.length
              ? t("toast.downloadIncompleteSplit", { name: merged.displayName || merged.name, found: merged.splitInfo.found, total: merged.splitInfo.total })
              : t("toast.splitMerged", { name: merged.displayName || merged.name }),
          );
          return;
        }
      }

      const existing = new Set(currentConfig.models.map((model) => model.path.toLowerCase()));
      if (existing.has(path.toLowerCase())) {
        patchByTaskId(download.taskId, { status: "done" as const, path, finishedAt: Date.now() });
        return;
      }

      let targetPath = path;
      let targetSize = sizeBytes ?? download.sizeBytes;
      let targetName = fileBaseName.replace(/\.(gguf|ninfer|basalt)$/i, "").replace(/[-_]/g, " ");
      if (splitGroup) {
        targetPath = splitGroup.primaryPath;
        targetSize = splitGroup.totalBytes > 0 ? splitGroup.totalBytes : targetSize;
        targetName = splitGroup.prefix.replace(/[-_]/g, " ");
      }

      const ext = (path.split(".").pop() || "FILE").toUpperCase();
      const meta = await inspectGguf(targetPath).catch(() => ({ architecture: "", parameters: "", quantization: "", blockCount: 0, attentionLayerCount: 0, headCount: 0, headCountKv: 0, headDim: 0, contextLength: 0, weightsBytes: 0, pleTableBytes: 0, slidingLayerCount: 0, slidingWindowSize: 0, drafterBytes: 0 }));
      const paramMatch = targetPath.match(/\d+(?:\.\d+)?B/i)?.[0]?.toUpperCase();
      const parameters = meta.parameters || paramMatch || "—";
      // 文件头首个张量常是 Q6_K 输出层，K-quant 文件会被标错，文件名更能代表整体量化
      const nameQuant = parseQuantization(targetPath, "");
      // 入库即用智能推荐生成三档预设；估算不出来（读不到头信息 / 无显存 / 缺引擎）退回默认的均衡配置
      const hardware = await getHardwareInfo().catch(() => null);
      const vramStatus = await getGpuVramStatus().catch(() => null);
      const auto = buildAutoProfiles(
        meta.blockCount > 0 && meta.weightsBytes > 0
          ? {
              blockCount: meta.blockCount,
              attentionLayerCount: meta.attentionLayerCount,
              headCountKv: meta.headCountKv,
              headDim: meta.headDim,
              contextLength: meta.contextLength,
              weightsBytes: meta.weightsBytes,
              pleTableBytes: meta.pleTableBytes,
              architecture: meta.architecture,
              slidingLayerCount: meta.slidingLayerCount,
              slidingWindowSize: meta.slidingWindowSize,
              drafterBytes: meta.drafterBytes,
            }
          : null,
        {
          vramMb: hardware?.vramTotalMb ?? 0,
          vramFreeMb: vramStatus?.freeMb ?? undefined,
          cpuThreads: hardware?.cpuThreads ?? 0,
          systemRamMb: hardware?.systemRamMb ?? 0,
          nvfp4Supported: nvfp4SupportedOf(hardware ?? {}),
        },
        t,
        { isNinfer, isBasalt, engines: currentConfig.engines },
      );
      const basaltEngine = isBasalt ? pickBasaltEngine(currentConfig.engines ?? []) : null;
      const fallbackProfile = isBasalt
        ? { ...DEFAULT_BASALT_PROFILES[0], id: uid("profile"), ...(basaltEngine ? { engineId: basaltEngine.id } : {}) }
        : { ...(isNinfer ? DEFAULT_NINFER_PROFILES[0] : DEFAULT_PROFILES[0]), id: uid("profile") };
      const initialProfiles = auto?.profiles ?? [fallbackProfile];
      const defaultProfileId = auto?.defaultProfileId ?? initialProfiles[0].id;
      const mountedProfiles = isGguf ? await mountSiblingAux(targetPath, initialProfiles) : initialProfiles;
      const model: ModelAsset = {
        id: uid("model"),
        name: targetName,
        path: targetPath,
        sizeBytes: targetSize,
        architecture: meta.architecture || (isBasalt ? "Basalt" : isNinfer ? "NINFER" : isGguf ? "GGUF" : ext),
        quantization: nameQuant || meta.quantization || t("model.unknownQuant"),
        parameters,
        metadataSource: meta.architecture || meta.quantization || meta.parameters ? (isBasalt ? "basalt" : isNinfer ? "ninfer" : isGguf ? "gguf" : "filename") : "filename",
        profiles: mountedProfiles,
        defaultProfileId,
        accent: ACCENTS[currentConfig.models.length % ACCENTS.length],
        splitInfo: splitGroup
          ? {
              total: splitGroup.total,
              found: splitGroup.found,
              parts: splitGroup.parts,
              missingParts: splitGroup.missingParts && splitGroup.missingParts.length > 0 ? splitGroup.missingParts : undefined,
            }
          : undefined,
      };
      setSelectedProfiles((previous) => ({ ...previous, [model.id]: defaultProfileId }));
      setJustImportedIds((previous) => new Set(previous).add(model.id));
      window.setTimeout(() => { setJustImportedIds((previous) => { const next = new Set(previous); next.delete(model.id); return next; }); }, 6000);
      patchByTaskId(download.taskId, { status: "done" as const, path, finishedAt: Date.now() });
      const importMsg = splitGroup?.missingParts?.length
        ? t("toast.downloadIncompleteSplit", { name: targetName, found: splitGroup.found, total: splitGroup.total })
        : t("toast.downloadImported", { name: targetName });
      await persist({ ...currentConfig, models: [...currentConfig.models, model] }, importMsg);
    } catch (error) {
      appendLog(t("log.saveConfigFailed", { error: String(error) }), "stderr");
    }
  };

  /** 进行中进度的节流挂起表（taskId → 待刷新进度）：任务进入终态 / 用户暂停取消时必须清掉，
   *  否则挂起的旧进度会在 200ms 后把已暂停的任务写回「进行中」，出现速度冻结的假进行中 */
  const pendingProgressRef = useRef(new Map<string, { timer: number; payload: ModelDownloadProgress }>());
  const cancelPendingProgress = (taskId: string) => {
    const pending = pendingProgressRef.current.get(taskId);
    if (!pending) return;
    window.clearTimeout(pending.timer);
    pendingProgressRef.current.delete(taskId);
  };

  /** 启动一次通用下载启动器：仓库文件 / 直链统一走这里（自动续传 / 恢复 / 重试复用）。
   *  每次都以唯一 taskId 发起，后端按 taskId 注册独立控制器，取消 / 暂停不会串扰其他任务。 */
  const launchDownload = (entry: ActiveDownload) => {
    pauseRequestedRef.current.delete(entry.taskId);
    void (async () => {
      // 必须先等摘除旧控制器完成、再发起下载：两个 invoke 若乱序，hf_clear_download 会把
      // 刚注册的新控制器摘掉，此后暂停 / 取消永远找不到控制器（孤儿循环停不下来）
      try { await hfClearDownload(entry.taskId); } catch { /* 旧控制器不存在时忽略 */ }
      const run = entry.url
        ? hfDownloadUrl(entry.url, entry.taskId)
        : entry.source === "ms"
        ? msDownload(entry.repo, entry.file, entry.taskId)
        : hfDownload(entry.repo, entry.file, entry.taskId);
      void run.then((result) => {
        appendLog(t("explore.downloaded") + ": " + result.path, "system");
        void importDownloadedModel(entry, result.path, result.sizeBytes).finally(scheduleDiskRefresh);
      }).catch((error) => {
        const isCancelled = cancelledTaskIdsRef.current.has(entry.taskId);
        cancelledTaskIdsRef.current.delete(entry.taskId);
        const downloadError = toDownloadError(error);
        if (downloadError.code === "download_taken_over") {
          // 该 taskId 已被新一轮下载接管：旧循环静默退出，状态由新循环负责
          return;
        }
        if (isCancelled || downloadError.code === "download_cancelled") {
          cancelPendingProgress(entry.taskId);
          clearProgressKey(entry.repo, entry.file);
          mutateDownloads((previous) => previous.filter((item) => item.taskId !== entry.taskId));
          return;
        }
        if (downloadError.code === "download_paused") {
          cancelPendingProgress(entry.taskId);
          clearProgressKey(entry.repo, entry.file);
          patchByTaskId(entry.taskId, { status: "cancelled", error: t("explore.statusPaused"), speedBps: 0, finishedAt: Date.now() });
          return;
        }
        clearProgressKey(entry.repo, entry.file);
        const kind = downloadError.code === "hf_gated_need_token" ? "needs-token" : downloadError.code === "hf_gated_no_permission" ? "no-permission" : undefined;
        const failed = settleEntry(entry, downloadError, kind);
        appendLog(t("explore.error", { error: failed.error ?? downloadError.message }), "stderr");
        patchByTaskId(entry.taskId, failed);
      });
    })();
  };

  // 持久化任务列表：变更后 400ms 无新变更才写盘（下载进度高频 patch 不会逐次 stringify 落盘）
  useEffect(() => {
    const timer = window.setTimeout(() => {
      try { localStorage.setItem(DOWNLOADS_STORAGE_KEY, JSON.stringify(downloads)); } catch { /* 忽略写入失败 */ }
    }, 400);
    return () => window.clearTimeout(timer);
  }, [downloads]);

  // 任务镜像随 state 同步（集中兜底，覆盖恢复初始值与所有 setDownloads 路径）
  useEffect(() => { downloadsRef.current = downloads; }, [downloads]);

  // 启动后自动续传：恢复的任务中以 active 开场（上次退出时未完成）→ 重新发起下载（后端 .part 断点续传）
  useEffect(() => {
    if (!isTauri() || !configReady || autoResumeTriggered) return;
    const pending = downloadsRef.current.filter((item) => item.status === "active");
    if (!pending.length) return;
    autoResumeTriggered = true;
    const timer = window.setTimeout(() => {
      for (const task of pending) {
        const entry: ActiveDownload = { ...task, startedAt: Date.now(), status: "active", percent: 0, downloaded: 0, total: task.total ?? task.sizeBytes, speedBps: 0 };
        mutateDownloads((previous) => [...previous.filter((item) => !(item.repo === task.repo && item.file === task.file)), entry]);
        launchDownload(entry);
      }
      if (pending.length) setToast(t("toast.downloadQueued"));
    }, 800);
    return () => window.clearTimeout(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [configReady]);

  // 订阅模型下载进度：同步任务状态（percent/speed/status），完成时标记 done 并延迟清理 progressMap。
  // 进行中进度按 200ms/任务 节流合并（事件频率≈网络吞吐，逐条 setState 会让整树跟着进度刷屏）；
  // done/paused/cancelled/error 等结构性状态立即生效。
  useEffect(() => {
    let unlisten: (() => void) | undefined;
    const pendingProgress = pendingProgressRef.current;
    const flushProgress = (taskId: string) => {
      const pending = pendingProgress.get(taskId);
      if (!pending) return;
      pendingProgress.delete(taskId);
      const payload = pending.payload;
      const key = payload.repo + "::" + payload.file;
      setModelProgress((previous) => ({ ...previous, [key]: payload }));
      mutateDownloads((previous) => previous.map((item) => (item.taskId === taskId ? { ...item, status: "active" as const, percent: payload.percent, downloaded: payload.downloaded, total: payload.total, speedBps: payload.speedBps } : item)));
    };
    const patchTask = (taskId: string, patch: Partial<ActiveDownload>) => {
      mutateDownloads((previous) => previous.map((item) => (item.taskId === taskId ? { ...item, ...patch } : item)));
    };
    void onModelDownloadProgress((payload) => {
      // 展示用进度表仍按 仓库::文件名 索引（FileModal / 模型仓库下载占位共用），任务状态则按 taskId 精确命中
      const key = payload.repo + "::" + payload.file;
      if (payload.phase === "done") {
        cancelPendingProgress(payload.taskId);
        setModelProgress((previous) => ({ ...previous, [key]: payload }));
        patchTask(payload.taskId, { status: "done", percent: 100, downloaded: payload.downloaded, total: payload.total, speedBps: 0, finishedAt: Date.now() });
        window.setTimeout(() => {
          clearProgressKey(payload.repo, payload.file);
        }, 1800);
      } else if (payload.phase === "paused") {
        cancelPendingProgress(payload.taskId);
        clearProgressKey(payload.repo, payload.file);
        // 单任务 / 全部暂停：归入「暂停」Tab（保留 .part 断点，可继续）
        patchTask(payload.taskId, { status: "cancelled", error: t("explore.statusPaused"), speedBps: 0, finishedAt: Date.now() });
      } else if (payload.phase === "cancelled") {
        cancelPendingProgress(payload.taskId);
        clearProgressKey(payload.repo, payload.file);
        mutateDownloads((previous) => previous.filter((item) => item.taskId !== payload.taskId));
      } else if (payload.phase === "error") {
        cancelPendingProgress(payload.taskId);
        clearProgressKey(payload.repo, payload.file);
        patchTask(payload.taskId, { status: "error", error: payload.message || "download failed", speedBps: 0, finishedAt: Date.now() });
      } else {
        // 已暂停 / 已取消 / 已删除的任务忽略其迟到的「进行中」事件，防止假复活
        const current = downloadsRef.current.find((item) => item.taskId === payload.taskId);
        if (!current || current.status !== "active") return;
        const pending = pendingProgress.get(payload.taskId);
        if (pending) {
          pending.payload = payload;
        } else {
          const timer = window.setTimeout(() => flushProgress(payload.taskId), 200);
          pendingProgress.set(payload.taskId, { timer, payload });
        }
      }
    }).then((fn) => { unlisten = fn; }).catch(() => undefined);
    return () => {
      unlisten?.();
      for (const pending of pendingProgress.values()) window.clearTimeout(pending.timer);
      pendingProgress.clear();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // 读取模型存储目录与可用空间（配置加载完成后）
  useEffect(() => {
    refreshDiskUsage();
  }, [config.modelsDir, refreshDiskUsage]);

  // 窗口重新获得焦点 / 标签页恢复可见时刷新磁盘空间：用户可能刚在资源管理器里删完文件切回来
  useEffect(() => {
    if (!isTauri()) return;
    const onFocus = () => refreshDiskUsage();
    const onVisibilityChange = () => {
      if (document.visibilityState === "visible") refreshDiskUsage();
    };
    window.addEventListener("focus", onFocus);
    document.addEventListener("visibilitychange", onVisibilityChange);
    return () => {
      window.removeEventListener("focus", onFocus);
      document.removeEventListener("visibilitychange", onVisibilityChange);
    };
  }, [refreshDiskUsage]);

  /** 社区探索：点击下载 → 登记任务（task 池，附唯一 taskId）+ 提示，进度由后端事件推送 */
  const handleModelDownload = (repo: string, file: string, sizeBytes: number, source?: CommunitySource) => {
    const entry: ActiveDownload = { taskId: uid("download"), repo, file, sizeBytes, startedAt: Date.now(), status: "active", source: source ?? (repo.includes("modelscope") ? "ms" : "hf"), percent: 0, downloaded: 0, total: sizeBytes, speedBps: 0 };
    mutateDownloads((previous) => [...previous.filter((item) => !(item.repo === repo && item.file === file)), entry]);
    launchDownload(entry);
    setToast(t("toast.downloadStarted"));
  };

  /** 重新发起某任务的下载（失败 / 暂停任务恢复与单任务重试共用），按原 taskId 重打后端控制器 */
  const relaunchTask = (task: ActiveDownload) => {
    const entry: ActiveDownload = { ...task, startedAt: Date.now(), status: "active" as const, percent: 0, downloaded: 0, total: task.total ?? task.sizeBytes, speedBps: 0 };
    patchByTaskId(task.taskId, entry);
    launchDownload(entry);
  };

  /** 取消单个任务：直接从列表删除任务并清理未完成缓存文件，不移入「暂停」界面 */
  const cancelTaskImpl = (task: ActiveDownload, withDelete = true) => {
    const matched = task.taskId
      ? downloadsRef.current.find((item) => item.taskId === task.taskId)
      : downloadsRef.current.find((item) => item.repo === task.repo && item.file === task.file);
    const targetTask = matched || task;

    if (targetTask.taskId) {
      cancelledTaskIdsRef.current.add(targetTask.taskId);
      cancelPendingProgress(targetTask.taskId);
      void hfCancelDownload(targetTask.taskId).catch(() => undefined);
    }
    mutateDownloads((previous) => previous.filter((item) =>
      (targetTask.taskId ? item.taskId !== targetTask.taskId : !(item.repo === targetTask.repo && item.file === targetTask.file))
    ));

    if (withDelete) removeTaskFiles(targetTask);
    if (withDelete) scheduleDiskRefresh();
    clearProgressKey(targetTask.repo, targetTask.file);
    setToast(t("toast.downloadCancelled"));
  };

  /** 暂停单个任务（保留 .part 断点，可继续）；只作用于该 taskId，归入「暂停」界面 */
  const handlePauseTask = (task: ActiveDownload) => {
    void hfPauseDownload(task.taskId).catch(() => undefined);
    cancelPendingProgress(task.taskId);
    patchByTaskId(task.taskId, { status: "cancelled", error: t("explore.statusPaused"), speedBps: 0, finishedAt: Date.now() });
    clearProgressKey(task.repo, task.file);
    setToast(t("toast.taskPaused"));
  };

  /** 批量恢复：遍历选中的 taskId 逐个重新发起下载（并发/排队由后端调度） */
  const handleResumeTasks = (ids: string[]) => {
    const idSet = new Set(ids);
    const targets = downloadsRef.current.filter((item) => idSet.has(item.taskId) && (item.status === "error" || item.status === "cancelled"));
    for (const task of targets) relaunchTask(task);
    if (targets.length) setToast(t("toast.batchResumed", { count: targets.length }));
  };

  /** 批量暂停：仅对选中的进行中任务触发中止（按各自 taskId） */
  const handlePauseTasks = (ids: string[]) => {
    const idSet = new Set(ids);
    const targets = downloadsRef.current.filter((item) => idSet.has(item.taskId) && item.status === "active");
    for (const task of targets) {
      void hfPauseDownload(task.taskId).catch(() => undefined);
      cancelPendingProgress(task.taskId);
      patchByTaskId(task.taskId, { status: "cancelled", error: t("explore.statusPaused"), speedBps: 0, finishedAt: Date.now() });
      clearProgressKey(task.repo, task.file);
    }
    if (targets.length) setToast(t("toast.batchPaused", { count: targets.length }));
  };

  /** 删除任务：从前端响应式列表彻底移除，并同步清理本地未完成缓存（.part 断点等）。
   *  若 deleteLocalFiles = true，还会彻底删除本地硬盘文件，并同步从模型仓库 config.models 中移除并持久化。 */
  const deleteTasksImpl = async (ids: string[], deleteLocalFiles = false) => {
    const idSet = new Set(ids);
    const targets = downloadsRef.current.filter((item) => idSet.has(item.taskId));
    if (!targets.length) return;
    // 先按 taskId 中止仍在下载的任务，再清缓存、移记录
    for (const task of targets) {
      cancelledTaskIdsRef.current.add(task.taskId);
      cancelPendingProgress(task.taskId);
      clearProgressKey(task.repo, task.file);
      if (task.status === "active") void hfCancelDownload(task.taskId).catch(() => undefined);
    }
    mutateDownloads((previous) => previous.filter((item) => !idSet.has(item.taskId)));

    if (deleteLocalFiles) {
      const removedPaths = new Set<string>();
      for (const task of targets) {
        if (task.path) {
          removedPaths.add(task.path.toLowerCase());
          void removeLocalFile(task.path).catch(() => undefined);
        }
        removeTaskFiles(task);
      }
      const nextModels = config.models.filter((model) => !removedPaths.has(model.path.toLowerCase()));
      if (nextModels.length !== config.models.length) {
        await persist({ ...config, models: nextModels });
      }
      scheduleDiskRefresh();
      setToast(t("toast.tasksAndFilesDeleted", { count: targets.length }));
    } else {
      for (const task of targets) {
        if (task.status === "done" && task.path) continue; // 已同步进模型仓库，不删库内文件
        removeTaskFiles(task);
      }
      scheduleDiskRefresh();
      setToast(t("toast.tasksDeleted", { count: targets.length }));
    }
  };

  /** 单任务删除 */
  const handleDeleteTask = (task: ActiveDownload, deleteLocalFile = false) => void deleteTasksImpl([task.taskId], deleteLocalFile);
  /** 清除完成记录 */
  const handleClearDone = () => {
    mutateDownloads((previous) => previous.filter((item) => item.status !== "done"));
    setToast(t("toast.queueCleared"));
  };
  /** 单任务：暂停 / 取消并删除缓存 */
  const handleCancelTask = (task: ActiveDownload, deleteCache = false) => cancelTaskImpl(task, deleteCache);
  /** 单任务重试 */
  const handleRetry = (task: ActiveDownload) => relaunchTask(task);
  const handleReveal = async (path: string) => { await revealInFolder(path); };

  return {
    downloads, modelProgress, diskUsage, justImportedIds, refreshDiskUsage,
    handleModelDownload, handlePauseTask, handleResumeTasks, handlePauseTasks,
    handleClearDone, handleCancelTask, handleDeleteTask, deleteTasksImpl,
    handleRetry, handleReveal,
  };
}
