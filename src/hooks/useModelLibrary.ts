import { useEffect, useMemo, useRef, useState } from "react";
import { DEFAULT_BASALT_PROFILES, DEFAULT_NINFER_PROFILES, DEFAULT_PROFILES, uid } from "../data";
import { buildAutoProfiles, nvfp4SupportedOf, pickBasaltEngine } from "../autoProfiles";
import { parseSplitShardName } from "../components/explore/vramFit";
import { deleteRegisteredModelFiles, findSplitGroup, getGpuVramStatus, getHardwareInfo, inspectGguf, linkSplitShard, preparePleMount, splitInfoFromGroup, unlinkSplitShard } from "../tauri";
import type { LinkSplitShardResult, PickedFile, UnlinkSplitShardResult } from "../tauri";
import type { AppConfig, ModelAsset, Profile, ServerStatus } from "../types";
import { ACCENTS, fileName, modelTitle, parseQuantization } from "../utils";
import type { PersistConfig, Translate } from "./types";

interface UseModelLibraryOptions {
  config: AppConfig;
  configReady: boolean;
  status: ServerStatus;
  persist: PersistConfig;
  setToast: (message: string) => void;
  t: Translate;
}

/** 模型仓库 + 预设管理：搜索/选择、导入、重命名、排序、删除、默认项与标签维护 */
export function useModelLibrary({ config, configReady, status, persist, setToast, t }: UseModelLibraryOptions) {
  const [query, setQuery] = useState("");
  const [menuModelId, setMenuModelId] = useState<string | null>(null);
  const [selectedProfiles, setSelectedProfiles] = useState<Record<string, string>>({});
  const [profileEditing, setProfileEditing] = useState<{ modelId: string; profile: Profile } | null>(null);
  const [importOpen, setImportOpen] = useState(false);
  /** 配置镜像：启动校准的异步持久化读取最新配置，避免回滚用户期间修改的设置 */
  const configRef = useRef(config);
  configRef.current = config;

  // 启动后按磁盘实况校准一次分卷快照：用户可能在应用关闭期间补齐/移动了分卷文件。
  // 仅检查分卷命名（-00001-of-00005）或已有 splitInfo 的 GGUF，跳过普通单文件以消除启动期无谓 IPC。
  const splitRefreshRef = useRef(false);
  useEffect(() => {
    if (!configReady || splitRefreshRef.current) return;
    splitRefreshRef.current = true;
    const candidates = config.models.filter((model) => {
      if (!model.path.toLowerCase().endsWith(".gguf")) return false;
      return Boolean(model.splitInfo || model.plePath || parseSplitShardName(fileName(model.path)));
    });
    if (!candidates.length) return;
    void (async () => {
      const checked = await Promise.all(
        candidates.map(async (model): Promise<ModelAsset | null> => {
          const group = await findSplitGroup(model.path, model.plePath).catch(() => null);
          const splitInfo = group ? splitInfoFromGroup(group) : undefined;
          if (!group && !model.splitInfo) return null;
          const nextPath = group?.primaryPath ?? model.path;
          const nextSize = group && group.totalBytes > 0 ? group.totalBytes : model.sizeBytes;
          if (nextPath === model.path && nextSize === model.sizeBytes && JSON.stringify(splitInfo) === JSON.stringify(model.splitInfo)) {
            return null;
          }
          return { ...model, path: nextPath, sizeBytes: nextSize, splitInfo };
        }),
      );
      const updates = checked.filter((item): item is ModelAsset => item !== null);
      if (!updates.length) return;
      const latest = configRef.current;
      const byId = new Map(updates.map((model) => [model.id, model]));
      await persist({ ...latest, models: latest.models.map((model) => byId.get(model.id) ?? model) });
    })();
  }, [configReady, config.models, persist]);

  const filteredModels = useMemo(() => {
    const q = query.trim().toLowerCase();
    return q
      ? config.models.filter((model) =>
          [modelTitle(model), model.architecture, model.quantization, model.path, ...(model.tags || [])]
            .join(" ")
            .toLowerCase()
            .includes(q)
        )
      : config.models;
  }, [config.models, query]);

  const addModelFromPaths = async (paths: { path: string; sizeBytes: number; name?: string }[]) => {
    if (!paths.length) return;
    const baseModels = configRef.current.models;
    const existingByPath = new Map(baseModels.map((model) => [model.path.toLowerCase(), model]));
    const existing = new Set(baseModels.map((model) => model.path.toLowerCase()));
    for (const m of baseModels) {
      if (m.splitInfo?.parts) {
        for (const p of m.splitInfo.parts) {
          existing.add(p.toLowerCase());
        }
      }
    }
    const mergedById = new Map<string, ModelAsset>();
    let hasSplitMerge = false;
    const fresh: { path: string; sizeBytes: number; name?: string }[] = [];
    for (const item of paths) {
      const lower = item.path.toLowerCase();
      const customName = item.name?.trim();
      const matched = existingByPath.get(lower);
      if (matched) {
        if (customName || (item.sizeBytes > 0 && item.sizeBytes !== matched.sizeBytes)) {
          mergedById.set(matched.id, {
            ...matched,
            name: customName || matched.name,
            displayName: customName ? undefined : matched.displayName,
            sizeBytes: item.sizeBytes > 0 ? item.sizeBytes : matched.sizeBytes,
          });
        }
        continue;
      }
      if (!existing.has(lower)) {
        fresh.push(item);
      }
    }
    if (!fresh.length && !mergedById.size) return setToast(t("toast.alreadyInLibrary"));
    const [hardware, vramStatus] = fresh.length
      ? await Promise.all([getHardwareInfo().catch(() => null), getGpuVramStatus().catch(() => null)])
      : [null, null];
    const vramMb = hardware?.vramTotalMb ?? 0;
    const additions: ModelAsset[] = [];
    const processed = new Set<string>();

    for (const [index, item] of fresh.entries()) {
      const path = item.path;
      if (processed.has(path.toLowerCase())) continue;

      const isNinfer = path.toLowerCase().endsWith(".ninfer");
      const isBasalt = path.toLowerCase().endsWith(".basalt");
      const splitGroup = !isNinfer && !isBasalt ? await findSplitGroup(path).catch(() => null) : null;
      const explicitName = item.name?.trim();
      let targetPath = path;
      let targetSize = item.sizeBytes;
      let targetName =
        explicitName || fileName(path).replace(/\.(gguf|ninfer|basalt)$/i, "").replace(/[-_]/g, " ");

      if (splitGroup) {
        const partSet = new Set(splitGroup.parts.map((part) => part.toLowerCase()));
        const existingSplit = baseModels.find((model) =>
          model.path.toLowerCase() === splitGroup.primaryPath.toLowerCase() ||
          (model.splitInfo?.parts || []).some((part) => partSet.has(part.toLowerCase()))
        );
        if (existingSplit && !mergedById.has(existingSplit.id)) {
          const effectiveGroup = existingSplit.plePath
            ? (await findSplitGroup(splitGroup.primaryPath, existingSplit.plePath).catch(() => null)) ?? splitGroup
            : splitGroup;
          let merged: ModelAsset = {
            ...existingSplit,
            path: effectiveGroup.primaryPath,
            sizeBytes: effectiveGroup.totalBytes > 0 ? effectiveGroup.totalBytes : existingSplit.sizeBytes,
            splitInfo: splitInfoFromGroup(effectiveGroup),
          };
          // 之前可能先导入了非首卷（读不到 GGUF 头），分卷补齐后按首卷重新识别元数据
          if (!merged.splitInfo?.missingParts && existingSplit.metadataSource === "filename") {
            const meta = await inspectGguf(splitGroup.primaryPath).catch(() => null);
            if (meta && (meta.architecture || meta.quantization || meta.parameters)) {
              merged = {
                ...merged,
                architecture: meta.architecture || merged.architecture,
                quantization: parseQuantization(splitGroup.primaryPath, "") || meta.quantization || merged.quantization,
                parameters: meta.parameters || merged.parameters,
                metadataSource: "gguf",
              };
            }
          }
          hasSplitMerge = true;
          mergedById.set(existingSplit.id, merged);
          for (const part of splitGroup.parts) {
            processed.add(part.toLowerCase());
          }
          continue;
        }
        targetPath = splitGroup.primaryPath;
        targetSize = splitGroup.totalBytes > 0 ? splitGroup.totalBytes : item.sizeBytes;
        targetName = explicitName || splitGroup.prefix.replace(/[-_]/g, " ");
        for (const part of splitGroup.parts) {
          processed.add(part.toLowerCase());
        }
      } else {
        processed.add(path.toLowerCase());
      }

      const meta = await inspectGguf(targetPath).catch(() => ({
        architecture: "",
        parameters: "",
        quantization: "",
        blockCount: 0,
        attentionLayerCount: 0,
        headCount: 0,
        headCountKv: 0,
        headDim: 0,
        contextLength: 0,
        weightsBytes: 0,
        pleTableBytes: 0,
        slidingLayerCount: 0,
        slidingWindowSize: 0,
        drafterBytes: 0,
      }));

      // 文件头首个张量常是 Q6_K 输出层，K-quant 文件会被标错，文件名更能代表整体量化
      const nameQuant = parseQuantization(targetPath, "");
      // 新模型入库即用智能推荐生成三档预设；估算不出来（读不到头信息 / 无显存 / 缺引擎）退回默认的均衡配置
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
          vramMb,
          vramFreeMb: vramStatus?.freeMb ?? undefined,
          cpuThreads: hardware?.cpuThreads ?? 0,
          systemRamMb: hardware?.systemRamMb ?? 0,
          nvfp4Supported: nvfp4SupportedOf(hardware ?? {}),
        },
        t,
        { isNinfer, isBasalt, engines: config.engines },
      );
      const basaltEngine = isBasalt ? pickBasaltEngine(config.engines ?? []) : null;
      const fallbackProfile = isBasalt
        ? { ...DEFAULT_BASALT_PROFILES[0], id: uid("profile"), ...(basaltEngine ? { engineId: basaltEngine.id } : {}) }
        : { ...(isNinfer ? DEFAULT_NINFER_PROFILES[0] : DEFAULT_PROFILES[0]), id: uid("profile") };
      const initialProfiles = auto?.profiles ?? [fallbackProfile];
      additions.push({
        id: uid("model"),
        name: targetName,
        path: targetPath,
        sizeBytes: targetSize,
        architecture: meta.architecture || (isBasalt ? "Basalt" : isNinfer ? "NINFER" : "GGUF"),
        quantization: nameQuant || meta.quantization || t("model.unknownQuant"),
        parameters: meta.parameters || targetPath.match(/\d+(?:\.\d+)?B/i)?.[0]?.toUpperCase() || "—",
        metadataSource: meta.architecture || meta.quantization || meta.parameters ? (isBasalt ? "basalt" : isNinfer ? "ninfer" : "gguf") : "filename",
        profiles: initialProfiles,
        defaultProfileId: auto?.defaultProfileId ?? initialProfiles[0].id,
        accent: ACCENTS[(config.models.length + index) % ACCENTS.length],
        splitInfo: splitGroup
          ? {
              total: splitGroup.total,
              found: splitGroup.found,
              parts: splitGroup.parts,
              missingParts: splitGroup.missingParts && splitGroup.missingParts.length > 0 ? splitGroup.missingParts : undefined,
            }
          : undefined,
      });
    }
    setSelectedProfiles((previous) => { const next = { ...previous }; for (const model of additions) next[model.id] = model.profiles[0].id; return next; });
    const latestConfig = configRef.current;
    const mergedModels = latestConfig.models.map((model) => mergedById.get(model.id) ?? model);
    const mergedName = Array.from(mergedById.values())[0];
    const message = additions.length
      ? t(additions.length === 1 ? "toast.modelAdded" : "toast.modelsAdded", { count: additions.length })
      : hasSplitMerge
        ? t("toast.splitMerged", { name: mergedName ? modelTitle(mergedName) : "" })
        : undefined;
    await persist({ ...latestConfig, models: [...mergedModels, ...additions] }, message);
  };

  /** 统一入口：打开导入弹窗（拖拽 / 选文件 / 选文件夹都在弹窗内完成） */
  const openImport = () => setImportOpen(true);
  const handleImportModels = async (paths: PickedFile[]) => {
    try { await addModelFromPaths(paths); }
    finally { setImportOpen(false); }
  };

  const removeModel = async (id: string, deleteFiles = false): Promise<boolean> => {
    if (status.modelId === id) {
      setToast(t("toast.stopFirst"));
      return false;
    }
    setMenuModelId(null);
    if (deleteFiles) {
      try {
        await deleteRegisteredModelFiles([id]);
      } catch (error) {
        setToast(t("toast.deleteFilesFailed", { error: error instanceof Error ? error.message : String(error) }));
        return false;
      }
    }
    const nextPreferred = config.preferredModelId === id ? undefined : config.preferredModelId;
    await persist(
      { ...config, preferredModelId: nextPreferred, models: config.models.filter((model) => model.id !== id) },
      t(deleteFiles ? "toast.modelRemovedAndDeleted" : "toast.modelRemoved"),
    );
    return true;
  };

  /** 拖拽排序提交（最终可见顺序）：拖动中页面只改本地预览，松手后一次性写盘。搜索过滤下的稳定交织——可见模型按新顺序填入原槽位，被过滤隐藏的保持原位 */
  const reorderModels = (visibleOrder: string[]) => {
    if (!visibleOrder.length) return;
    const visible = new Set(visibleOrder);
    const byId = new Map(config.models.map((item) => [item.id, item]));
    let cursor = 0;
    const list = config.models.map((item) => (visible.has(item.id) ? byId.get(visibleOrder[cursor++]) ?? item : item));
    if (list.every((item, index) => item.id === config.models[index].id)) return; // 顺序未变 → 不写盘、不打扰
    void persist({ ...config, models: list }, t("toast.orderUpdated"));
  };

  /** 批量移出：运行中的模型不可删除，整批拦截；可选同时删除磁盘模型文件 */
  const removeMultipleModels = async (ids: string[], deleteFiles = false): Promise<boolean> => {
    if (!ids.length) return true;
    const idSet = new Set(ids);
    const running = config.models.find((item) => status.modelId === item.id && idSet.has(item.id));
    if (running) {
      setToast(t("toast.runningSelectedModels"));
      return false;
    }
    if (deleteFiles) {
      try {
        await deleteRegisteredModelFiles(ids);
      } catch (error) {
        setToast(t("toast.deleteFilesFailed", { error: error instanceof Error ? error.message : String(error) }));
        return false;
      }
    }
    const nextPreferred = config.preferredModelId && idSet.has(config.preferredModelId) ? undefined : config.preferredModelId;
    await persist(
      { ...config, preferredModelId: nextPreferred, models: config.models.filter((model) => !idSet.has(model.id)) },
      t(deleteFiles ? "toast.modelsRemovedAndDeleted" : "toast.modelsRemoved", { count: ids.length }),
    );
    return true;
  };

  const upsertProfile = (modelId: string, profile: Profile, message?: string) => {
    const model = config.models.find((item) => item.id === modelId);
    if (!model) return;
    const profiles = model.profiles.some((item) => item.id === profile.id)
      ? model.profiles.map((item) => (item.id === profile.id ? profile : item))
      : [...model.profiles, profile];
    return persist({ ...config, models: config.models.map((item) => (item.id === modelId ? { ...item, profiles } : item)) }, message);
  };

  const saveProfile = async (modelId: string, profile: Profile, isDefault = false) => {
    const model = config.models.find((item) => item.id === modelId);
    if (!model) return;
    const profiles = model.profiles.some((item) => item.id === profile.id)
      ? model.profiles.map((item) => (item.id === profile.id ? profile : item))
      : [...model.profiles, profile];
    const defaultProfileId = isDefault ? profile.id : (model.defaultProfileId === profile.id ? undefined : model.defaultProfileId);
    /** 编辑器里新开启「默认预设」时，同步模型仓库里的当前选择 */
    if (isDefault && model.defaultProfileId !== profile.id) setSelectedProfiles((previous) => ({ ...previous, [modelId]: profile.id }));
    await persist({ ...config, models: config.models.map((item) => (item.id === modelId ? { ...item, profiles, defaultProfileId } : item)) }, t("toast.profileSaved"));
    setProfileEditing(null);
  };

  /** 智能推荐批量落地：一次写盘追加多套预设；模型尚无默认预设时以推荐档位兜底 */
  const createProfiles = async (modelId: string, profiles: Profile[], options?: { defaultProfileId?: string }) => {
    if (!profiles.length) return;
    const model = config.models.find((item) => item.id === modelId);
    if (!model) return;
    const generated = new Set(profiles.map((profile) => profile.id));
    const requested = options?.defaultProfileId && generated.has(options.defaultProfileId) ? options.defaultProfileId : undefined;
    const defaultProfileId = model.defaultProfileId ?? requested;
    const fallbackSelection = defaultProfileId ?? profiles[0].id;
    setSelectedProfiles((previous) => (previous[modelId] ? previous : { ...previous, [modelId]: fallbackSelection }));
    await persist(
      { ...config, models: config.models.map((item) => (item.id === modelId ? { ...item, profiles: [...item.profiles, ...profiles], defaultProfileId } : item)) },
      t("toast.profilesGenerated", { count: profiles.length }),
    );
  };

  const deleteProfile = async (modelId: string, id: string) => {
    if (status.modelId === modelId && status.profileId === id) return setToast(t("toast.runningProfileLocked"));
    const model = config.models.find((item) => item.id === modelId);
    const profiles = model ? model.profiles.filter((item) => item.id !== id) : [];
    setSelectedProfiles((previous) => (previous[modelId] === id ? { ...previous, [modelId]: profiles[0]?.id ?? "" } : previous));
    /** 删掉的若是默认预设，清掉悬空的 defaultProfileId */
    await persist({ ...config, models: config.models.map((item) => (item.id === modelId ? { ...item, profiles, defaultProfileId: item.defaultProfileId === id ? undefined : item.defaultProfileId } : item)) }, t("toast.profileDeleted"));
  };

  /** 拖拽排序提交（同一模型内预设的最终顺序）：拖动中页面只改本地预览，松手后一次性写盘 */
  const reorderProfiles = (modelId: string, profileIds: string[]) => {
    if (!profileIds.length) return;
    const owner = config.models.find((item) => item.id === modelId);
    if (!owner || profileIds.length !== owner.profiles.length) return; // 数量对不上不提交，避免误删
    const byId = new Map(owner.profiles.map((profile) => [profile.id, profile]));
    const ordered = profileIds.flatMap((id) => { const profile = byId.get(id); return profile ? [profile] : []; });
    if (ordered.length !== owner.profiles.length) return; // 出现未知 id 不提交
    void persist({ ...config, models: config.models.map((item) => item.id === modelId ? { ...item, profiles: ordered } : item) }, t("toast.profilesOrderUpdated"));
  };

  /** 批量删除：运行中的预设不可删除，整批拦截；同时清掉悬空的默认预设与当前选择 */
  const deleteMultipleProfiles = async (items: { modelId: string; profileId: string }[]) => {
    if (!items.length) return;
    const running = items.find((item) => status.modelId === item.modelId && status.profileId === item.profileId);
    if (running) return setToast(t("toast.runningSelectedProfiles"));
    const byModel = new Map<string, Set<string>>();
    for (const item of items) {
      const ids = byModel.get(item.modelId) ?? new Set<string>();
      ids.add(item.profileId);
      byModel.set(item.modelId, ids);
    }
    setSelectedProfiles((previous) => {
      const next = { ...previous };
      for (const [modelId, drop] of byModel) {
        const owner = config.models.find((item) => item.id === modelId);
        if (!owner || !drop.has(previous[modelId])) continue;
        next[modelId] = owner.profiles.find((profile) => !drop.has(profile.id))?.id ?? "";
      }
      return next;
    });
    await persist({
      ...config, models: config.models.map((owner) => {
        const drop = byModel.get(owner.id);
        if (!drop || !drop.size) return owner;
        const profiles = owner.profiles.filter((profile) => !drop.has(profile.id));
        return { ...owner, profiles, defaultProfileId: owner.defaultProfileId && drop.has(owner.defaultProfileId) ? undefined : owner.defaultProfileId };
      })
    }, t("toast.profilesDeleted", { count: items.length }));
  };

  const duplicateProfile = (modelId: string, profile: Profile) =>
    upsertProfile(modelId, { ...profile, id: uid("profile"), name: profile.name + t("profile.copySuffix") }, t("toast.profileCopied"));

  const setDefaultProfile = async (modelId: string, profileId: string) => {
    const model = config.models.find((item) => item.id === modelId);
    if (!model) return;
    const makingDefault = model.defaultProfileId !== profileId;
    /** 设为默认即视为指定该预设启动，同步模型仓库里的当前选择 */
    if (makingDefault) setSelectedProfiles((previous) => ({ ...previous, [modelId]: profileId }));
    await persist({ ...config, models: config.models.map((item) => (item.id === modelId ? { ...item, defaultProfileId: makingDefault ? profileId : undefined } : item)) }, t(makingDefault ? "toast.defaultSet" : "toast.defaultUnset"));
  };

  const renameModel = (modelId: string, displayName: string) => {
    const trimmed = displayName?.trim();
    void persist({ ...config, models: config.models.map((item) => (item.id === modelId ? { ...item, displayName: trimmed ? trimmed : undefined } : item)) }, t(trimmed ? "toast.renamed" : "toast.nameRestored"));
    setMenuModelId(null);
  };

  const updateModelTags = (modelId: string, quantization: string, tags: string[], nextPool?: string[]) => {
    const trimmedQuant = quantization?.trim();
    void persist(
      {
        ...config,
        customTags: nextPool ?? config.customTags,
        models: config.models.map((item) =>
          item.id === modelId
            ? {
                ...item,
                quantization: trimmedQuant || t("model.unknownQuant"),
                tags: tags.length ? tags : undefined,
              }
            : item
        ),
      },
      t("toast.tagsUpdated")
    );
  };

  const setDefaultModel = (modelId: string) => {
    const makingDefault = config.preferredModelId !== modelId;
    void persist({ ...config, preferredModelId: makingDefault ? modelId : undefined }, t(makingDefault ? "toast.launchModelSet" : "toast.launchModelUnset"));
  };

  /** 手动关联/替换分卷 GGUF 的指定分片（支持零空间硬链接与跨盘确认复制），同步更新分卷快照与元数据 */
  const linkModelSplitShard = async (
    modelId: string,
    partIndex: number,
    sourcePath: string,
    options?: { overwrite?: boolean; allowCopyFallback?: boolean },
  ): Promise<LinkSplitShardResult> => {
    const currentConfig = configRef.current;
    const target = currentConfig.models.find((item) => item.id === modelId);
    if (!target) {
      throw new Error(t("splitModal.modelNotFound"));
    }
    if (status.running && status.modelId === modelId) {
      throw new Error(t("splitModal.stopFirst"));
    }
    const result = await linkSplitShard({
      modelId,
      primaryPath: target.path,
      partIndex,
      sourcePath,
      overwrite: options?.overwrite,
      allowCopyFallback: options?.allowCopyFallback,
    });
    if (result.mode === "cross_device") {
      return result;
    }
    const group = result.group ?? (await findSplitGroup(target.path).catch(() => null));
    if (group) {
      let updated: ModelAsset = {
        ...target,
        path: group.primaryPath,
        sizeBytes: group.totalBytes > 0 ? group.totalBytes : target.sizeBytes,
        splitInfo: splitInfoFromGroup(group),
        // 硬链接模式与外置 PLE 参数挂载二选一互斥：硬链接关联分卷后自动清除外置 PLE
        plePath: undefined,
      };
      if (!updated.splitInfo?.missingParts && target.metadataSource === "filename") {
        const meta = await inspectGguf(group.primaryPath).catch(() => null);
        if (meta && (meta.architecture || meta.quantization || meta.parameters)) {
          updated = {
            ...updated,
            architecture: meta.architecture || updated.architecture,
            quantization: parseQuantization(group.primaryPath, "") || meta.quantization || updated.quantization,
            parameters: meta.parameters || updated.parameters,
            metadataSource: "gguf",
          };
        }
      }
      const latest = configRef.current;
      const toastMsg =
        result.mode === "same_file"
          ? t("toast.splitShardAlreadyLinked", { part: partIndex })
          : result.mode === "copy"
            ? t("toast.splitShardCopied", { part: partIndex })
            : t("toast.splitShardLinked", { part: partIndex });
      await persist(
        { ...latest, models: latest.models.map((item) => (item.id === modelId ? updated : item)) },
        toastMsg,
      );
    }
    return result;
  };

  /** 清除指定分卷的硬链接入口（仅允许移除真正的硬链接，保留原共享文件），同步更新分卷快照 */
  const unlinkModelSplitShard = async (
    modelId: string,
    partIndex: number,
  ): Promise<UnlinkSplitShardResult> => {
    const currentConfig = configRef.current;
    const target = currentConfig.models.find((item) => item.id === modelId);
    if (!target) {
      throw new Error(t("splitModal.modelNotFound"));
    }
    if (status.running && status.modelId === modelId) {
      throw new Error(t("splitModal.stopFirst"));
    }
    const result = await unlinkSplitShard({
      modelId,
      primaryPath: target.path,
      partIndex,
    });
    const group = result.group ?? (await findSplitGroup(target.path).catch(() => null));
    const updated: ModelAsset = {
      ...target,
      path: group?.primaryPath ?? target.path,
      sizeBytes: group && group.totalBytes > 0 ? group.totalBytes : target.sizeBytes,
      splitInfo: group ? splitInfoFromGroup(group) : undefined,
    };
    const latest = configRef.current;
    await persist(
      { ...latest, models: latest.models.map((item) => (item.id === modelId ? updated : item)) },
      t("toast.splitShardUnlinked", { part: partIndex }),
    );
    return result;
  };

  /** 挂载、切换或清除外置 PLE / N-gram 共享嵌入表（与硬链接补全分卷二选一互斥） */
  const setModelPlePath = async (modelId: string, plePath: string | null): Promise<void> => {
    const currentConfig = configRef.current;
    const target = currentConfig.models.find((item) => item.id === modelId);
    if (!target) {
      throw new Error(t("splitModal.modelNotFound"));
    }
    if (status.running && status.modelId === modelId) {
      throw new Error(t("splitModal.stopFirst"));
    }
    const normalized = plePath?.trim() || undefined;
    let updated: ModelAsset = {
      ...target,
      plePath: normalized,
    };
    let toastMsg: string;
    if (normalized) {
      const prep = await preparePleMount({
        modelId,
        primaryPath: target.path,
        plePath: normalized,
      });
      if (prep.group) {
        updated = {
          ...updated,
          path: prep.group.primaryPath,
          sizeBytes: prep.group.totalBytes > 0 ? prep.group.totalBytes : updated.sizeBytes,
          splitInfo: splitInfoFromGroup(prep.group),
        };
      }
      toastMsg = prep.removedHardlink
        ? t("toast.pleMountedAndUnlinked", { file: fileName(normalized) })
        : t("toast.pleMounted", { file: fileName(normalized) });
    } else {
      const group = await findSplitGroup(target.path).catch(() => null);
      if (group) {
        updated = {
          ...updated,
          path: group.primaryPath,
          sizeBytes: group.totalBytes > 0 ? group.totalBytes : updated.sizeBytes,
          splitInfo: splitInfoFromGroup(group),
        };
      }
      toastMsg = t("toast.pleCleared");
    }
    const latest = configRef.current;
    await persist(
      { ...latest, models: latest.models.map((item) => (item.id === modelId ? updated : item)) },
      toastMsg,
    );
  };

  return {
    query, setQuery,
    menuModelId, setMenuModelId,
    selectedProfiles, setSelectedProfiles,
    profileEditing, setProfileEditing,
    importOpen, setImportOpen, openImport, handleImportModels,
    filteredModels,
    addModelFromPaths, removeModel, reorderModels, removeMultipleModels,
    upsertProfile, saveProfile, createProfiles, deleteProfile, reorderProfiles, deleteMultipleProfiles,
    duplicateProfile, setDefaultProfile, renameModel, updateModelTags, setDefaultModel, linkModelSplitShard, unlinkModelSplitShard, setModelPlePath,
  };
}
