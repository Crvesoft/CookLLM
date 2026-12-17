import { useState, useMemo, useEffect, useRef, type Dispatch, type SetStateAction } from "react";
import {
  Cpu,
  Search,
  Check,
  Circle,
  Plus,
  FolderOpen,
  FileCode,
  Save,
  Trash2,
  X,
  GitBranch,
  Loader2,
  Layers,
  Terminal,
  AlertTriangle,
  RefreshCw,
  Download,
  RotateCw,
} from "lucide-react";
import type {
  EngineEnvStatus,
  EngineType,
  EngineUpdateInfo,
  LlamaBackend,
  LlamaEngine,
  LlamaLogPayload,
  LlamaReleaseChannel,
  OfficialManagedEngineType,
} from "../types";
import { useI18n } from "../i18n";
import {
  cn,
  formatBytes,
  formatEngineBackend,
  formatLlamaReleaseTag,
  formatMB,
  detectEngineType,
  getEngineTypeDisplay,
  isLlamaVersionUpToDate,
} from "../utils";
import {
  cancelLlamaCppUpdate,
  cancelOfficialEngineUpdate,
  checkLlamaCppUpdate,
  checkOfficialEngineUpdate,
  downloadLlamaCpp,
  getLlamaCppStatus,
  inspectEngineEnv,
  installOrUpdateOfficialEngine,
  onDownloadProgress,
  pickServerDir,
  pickServerFile,
  revealInFolder,
  type DownloadProgress,
  type LlamaCppLocalStatus,
  type ServerCandidate,
} from "../tauri";
import ConfirmModal from "./ConfirmModal";
import EngineEnvInitModal from "./EngineEnvInitModal";
import {
  SUPPORTED_ENGINES,
  SupportedEnginesGrid,
  type InstallableOfficialEngineType,
} from "./SupportedEnginesModal";

const POLY_HIP_OPTIONS: Array<{ value: string; label: string }> = [
  { value: "rdna4", label: "RDNA 4" },
  { value: "rdna3", label: "RDNA 3" },
  { value: "rdna2", label: "RDNA 2" },
  { value: "rdna1", label: "RDNA 1" },
  { value: "igpu", label: "iGPU" },
];

interface EngineHubModalProps {
  open: boolean;
  onClose: () => void;
  activeEngineId: string | undefined;
  engines: LlamaEngine[];
  defaultLlamaBackend?: LlamaBackend;
  defaultLlamaCudaVersion?: string;
  llamaReleaseChannel?: LlamaReleaseChannel;
  onChangeLlamaReleaseChannel?: (channel: LlamaReleaseChannel) => void;
  onSelectActiveEngine: (engine: LlamaEngine) => void;
  onSaveEngine: (engine: LlamaEngine) => void | Promise<void>;
  onDeleteEngine: (engineId: string) => void;
  /** 跨弹窗生命周期保留的更新检测结果缓存 */
  updateMap: Record<string, EngineUpdateInfo>;
  setUpdateMap: Dispatch<SetStateAction<Record<string, EngineUpdateInfo>>>;
  onOpenAddModal: () => void;
  onInstallOfficialEngine?: (engineType: InstallableOfficialEngineType) => void;
  onLog?: (line: string, stream?: LlamaLogPayload["stream"]) => void;
}

export default function EngineHubModal({
  open,
  onClose,
  activeEngineId,
  engines,
  defaultLlamaBackend,
  defaultLlamaCudaVersion,
  llamaReleaseChannel = "nightly",
  onChangeLlamaReleaseChannel,
  onSelectActiveEngine,
  onSaveEngine,
  onDeleteEngine,
  updateMap,
  setUpdateMap,
  onOpenAddModal,
  onInstallOfficialEngine,
  onLog,
}: EngineHubModalProps) {
  const { t } = useI18n();
  const [activeTab, setActiveTab] = useState<"installed" | "catalog">("installed");
  const [query, setQuery] = useState("");
  const [selectedId, setSelectedId] = useState<string>(activeEngineId || engines[0]?.id || "");
  const [deletingEngine, setDeletingEngine] = useState<LlamaEngine | null>(null);
  const [envStatus, setEnvStatus] = useState<EngineEnvStatus | null>(null);
  const [envInitOpen, setEnvInitOpen] = useState(false);
  const [envInitReason, setEnvInitReason] = useState<string | null>(null);

  // 每个引擎分支的远程版本快照与批量检查状态
  const [checkingAll, setCheckingAll] = useState(false);
  const [checkingId, setCheckingId] = useState<string | null>(null);
  const [updatingEngineId, setUpdatingEngineId] = useState<string | null>(null);
  const updatingEngineIdRef = useRef<string | null>(null);
  const [updateProgress, setUpdateProgress] = useState<DownloadProgress | null>(null);
  const [updateError, setUpdateError] = useState<string | null>(null);
  const [batchUpdate, setBatchUpdate] = useState<{
    total: number;
    completed: number;
    currentId: string | null;
  } | null>(null);
  const batchCancelRef = useRef(false);
  const updateProgressTimerRef = useRef<number | null>(null);
  const selectedIdRef = useRef(selectedId);

  // PolyStrata 后端与 HIP 架构选择（按选中引擎同步）
  const [polyBackend, setPolyBackend] = useState<"cuda" | "hip">("cuda");
  const [polyHipFamily, setPolyHipFamily] = useState<string>("rdna3");
  const [localChannel, setLocalChannel] = useState<LlamaReleaseChannel>(llamaReleaseChannel);
  const checkSeqRef = useRef<Record<string, number>>({});

  useEffect(() => {
    setLocalChannel(llamaReleaseChannel);
  }, [llamaReleaseChannel]);

  // 详情编辑表单状态
  const [draftName, setDraftName] = useState("");
  const [draftPath, setDraftPath] = useState("");
  const [probing, setProbing] = useState(false);
  const [probeStatus, setProbeStatus] = useState<LlamaCppLocalStatus | null>(null);
  const [saveSuccess, setSaveSuccess] = useState(false);
  const [dirCandidates, setDirCandidates] = useState<ServerCandidate[] | null>(null);

  useEffect(() => {
    updatingEngineIdRef.current = updatingEngineId;
  }, [updatingEngineId]);

  useEffect(() => {
    selectedIdRef.current = selectedId;
  }, [selectedId]);

  useEffect(() => () => {
    if (updateProgressTimerRef.current != null) {
      window.clearTimeout(updateProgressTimerRef.current);
    }
  }, []);

  useEffect(() => {
    let disposed = false;
    let unlisten: (() => void) | undefined;
    void onDownloadProgress((payload) => {
      if (disposed || !updatingEngineIdRef.current) return;
      setUpdateProgress((prev) => {
        // 同阶段、同总大小时防止异步事件乱序导致进度条回跳（重试清零 downloaded===0 时放行）
        if (
          prev &&
          prev.phase === payload.phase &&
          payload.phase === "download" &&
          prev.total > 0 &&
          payload.total === prev.total &&
          payload.downloaded > 0 &&
          payload.downloaded < prev.downloaded
        ) {
          return {
            ...payload,
            downloaded: prev.downloaded,
            percent: Math.max(prev.percent, payload.percent),
          };
        }
        return payload;
      });
    })
      .then((fn) => {
        if (disposed) {
          fn?.();
        } else {
          unlisten = fn;
        }
      })
      .catch(() => undefined);
    return () => {
      disposed = true;
      unlisten?.();
    };
  }, []);

  const prevOpenRef = useRef(false);
  useEffect(() => {
    if (open && !prevOpenRef.current) {
      setActiveTab("installed");
      setQuery("");
      setDirCandidates(null);
      setUpdateError(null);
      const initial = activeEngineId || engines[0]?.id || "";
      setSelectedId(initial);
    }
    prevOpenRef.current = open;
  }, [open, activeEngineId, engines]);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape" && !deletingEngine && !envInitOpen) {
        e.preventDefault();
        onClose();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, onClose, deletingEngine, envInitOpen]);

  const filteredEngines = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return engines;
    return engines.filter((e) => {
      const typeInfo = getEngineTypeDisplay(e.engineType, e.path);
      return (
        e.name.toLowerCase().includes(q) ||
        e.path.toLowerCase().includes(q) ||
        (e.backend || "").toLowerCase().includes(q) ||
        (e.version || "").toLowerCase().includes(q) ||
        typeInfo.label.toLowerCase().includes(q)
      );
    });
  }, [engines, query]);

  const selectedEngine = useMemo(() => {
    return engines.find((e) => e.id === selectedId) || engines[0];
  }, [engines, selectedId]);

  const updatableCount = useMemo(
    () => engines.filter((e) => updateMap[e.id]?.hasUpdate).length,
    [engines, updateMap],
  );

  useEffect(() => {
    if (!open) return;
    if (selectedEngine) {
      setDraftName(selectedEngine.name);
      setDraftPath(selectedEngine.path);
      setSaveSuccess(false);
      setDirCandidates(null);
      setUpdateError(null);

      const typeKey = getEngineTypeDisplay(selectedEngine.engineType, selectedEngine.path).key;
      if (typeKey === "polystrata") {
        const cached = updateMap[selectedEngine.id];
        const b = (cached?.matchBackend || selectedEngine.backend || "cuda").toLowerCase();
        setPolyBackend(b === "hip" ? "hip" : "cuda");
        if (cached?.matchHipFamily) setPolyHipFamily(cached.matchHipFamily);
      }

      if (selectedEngine.path) {
        setProbing(true);
        setProbeStatus(null);
        setEnvStatus(null);
        void getLlamaCppStatus(selectedEngine.path)
          .then((st) => {
            setProbeStatus(st);
            const finalKey = getEngineTypeDisplay(st?.engineType || selectedEngine.engineType, selectedEngine.path).key;
            if (finalKey === "polystrata") {
              const b = (st?.localBackend || selectedEngine.backend || "cuda").toLowerCase();
              setPolyBackend(b === "hip" ? "hip" : "cuda");
            }
            if (finalKey === "basalt" || finalKey === "polystrata") {
              void inspectEngineEnv(finalKey, selectedEngine.path)
                .then((env) => setEnvStatus(env))
                .catch(() => setEnvStatus(null));
            }
          })
          .catch(() => setProbeStatus(null))
          .finally(() => setProbing(false));
        if (typeKey === "basalt" || typeKey === "polystrata") {
          void inspectEngineEnv(typeKey, selectedEngine.path)
            .then((env) => setEnvStatus(env))
            .catch(() => setEnvStatus(null));
        }
      } else {
        setProbeStatus(null);
        setEnvStatus(null);
      }
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open, selectedEngine]);

  const probePath = async (targetPath: string) => {
    if (!targetPath.trim()) {
      setProbeStatus(null);
      return;
    }
    setProbing(true);
    try {
      const st = await getLlamaCppStatus(targetPath.trim());
      setProbeStatus(st);
    } catch {
      setProbeStatus(null);
    } finally {
      setProbing(false);
    }
  };

  const checkSingleEngine = async (
    eng: LlamaEngine,
    opts?: { backend?: "cuda" | "hip"; hipFamily?: string; channel?: LlamaReleaseChannel; silent?: boolean },
  ): Promise<EngineUpdateInfo | null> => {
    const key = getEngineTypeDisplay(eng.engineType, eng.path).key;
    if (key !== "llamacpp" && key !== "basalt" && key !== "polystrata") {
      return null;
    }
    const seq = (checkSeqRef.current[eng.id] || 0) + 1;
    checkSeqRef.current[eng.id] = seq;
    if (!opts?.silent) {
      setCheckingId(eng.id);
      setUpdateError(null);
    }
    try {
      if (key === "llamacpp") {
        const useBackend = (eng.backend || defaultLlamaBackend || "cuda").toLowerCase();
        const useCuda = eng.cudaVersion?.split(".")[0] || defaultLlamaCudaVersion || "12";
        const useChannel = opts?.channel ?? localChannel;
        const [st, rel] = await Promise.all([
          getLlamaCppStatus(eng.path).catch(() => null),
          checkLlamaCppUpdate(useBackend, useCuda, useChannel),
        ]);
        if (checkSeqRef.current[eng.id] !== seq) return null;
        const local = st?.localVersion || eng.version || "";
        const sameBackend = st?.localBackend ? st.localBackend === useBackend : true;
        const upToDate = sameBackend && isLlamaVersionUpToDate(local, rel);
        const displayTag = formatLlamaReleaseTag(rel.tag, rel.buildTag);
        const info: EngineUpdateInfo = {
          tag: rel.tag,
          displayTag,
          buildTag: rel.buildTag,
          channel: rel.channel,
          localVersion: local || undefined,
          sizeBytes: rel.matchAsset?.size,
          hasUpdate: !upToDate,
          upToDate,
          matchBackend: rel.matchBackend,
        };
        setUpdateMap((prev) => ({ ...prev, [eng.id]: info }));
        return info;
      }

      const rel = await checkOfficialEngineUpdate({
        engineType: key,
        targetPath: eng.path,
        backend: key === "polystrata" ? opts?.backend : "cuda",
        hipFamily: key === "polystrata" && opts?.backend === "hip" ? opts?.hipFamily : undefined,
      });
      if (checkSeqRef.current[eng.id] !== seq) return null;
      const info: EngineUpdateInfo = {
        tag: rel.tag,
        displayTag: rel.tag,
        localVersion: rel.localVersion || undefined,
        sizeBytes: rel.matchAsset?.size,
        hasUpdate: !rel.upToDate,
        upToDate: rel.upToDate,
        matchBackend: rel.matchBackend,
        matchHipFamily: rel.matchHipFamily,
        hipFamilies: rel.hipFamilies,
      };
      setUpdateMap((prev) => ({ ...prev, [eng.id]: info }));
      if (key === "polystrata" && eng.id === selectedEngine?.id) {
        if (!opts?.backend && (rel.matchBackend === "hip" || rel.matchBackend === "cuda")) {
          setPolyBackend(rel.matchBackend);
        }
        if (!opts?.hipFamily && rel.matchHipFamily) {
          setPolyHipFamily(rel.matchHipFamily);
        }
      }
      return info;
    } catch (err) {
      if (checkSeqRef.current[eng.id] !== seq) return null;
      const msg = err instanceof Error ? err.message : String(err);
      if (!opts?.silent) setUpdateError(msg);
      return null;
    } finally {
      if (!opts?.silent && checkSeqRef.current[eng.id] === seq) setCheckingId(null);
    }
  };

  const handleCheckAll = async () => {
    if (checkingAll) return;
    setCheckingAll(true);
    setUpdateError(null);
    try {
      const targets = engines.filter((e) => {
        const k = getEngineTypeDisplay(e.engineType, e.path).key;
        return k === "llamacpp" || k === "basalt" || k === "polystrata";
      });
      await Promise.all(targets.map((eng) => checkSingleEngine(eng, { silent: true })));
    } finally {
      setCheckingAll(false);
    }
  };

  const resolveOfficialUpdateKey = (eng: LlamaEngine) =>
    getEngineTypeDisplay(
      (eng.id === selectedIdRef.current ? probeStatus?.engineType : undefined) || eng.engineType,
      eng.path,
    ).key;

  const resolvePolyUpdateOptions = (eng: LlamaEngine, info?: EngineUpdateInfo) => {
    const isCurrent = eng.id === selectedIdRef.current;
    const cachedRaw = (info?.matchBackend || eng.backend || "cuda").toLowerCase();
    const backend: "cuda" | "hip" = isCurrent ? polyBackend : cachedRaw === "hip" ? "hip" : "cuda";
    const hipFamily =
      backend === "hip" ? (isCurrent ? polyHipFamily : info?.matchHipFamily) : undefined;
    return { backend, hipFamily };
  };

  type EngineUpdateOutcome = "updated" | "skipped" | "cancelled" | "failed";

  const performEngineUpdate = async (
    eng: LlamaEngine,
    opts?: { force?: boolean },
  ): Promise<EngineUpdateOutcome> => {
    if (updatingEngineIdRef.current) return "skipped";
    const detKey = resolveOfficialUpdateKey(eng);
    if (detKey !== "llamacpp" && detKey !== "basalt" && detKey !== "polystrata") return "skipped";

    let info: EngineUpdateInfo | undefined = updateMap[eng.id];
    if (!opts?.force) {
      if (!info) {
        const polyOpts = resolvePolyUpdateOptions(eng);
        info = (await checkSingleEngine(eng, {
          backend: detKey === "polystrata" ? polyOpts.backend : undefined,
          hipFamily: detKey === "polystrata" && polyOpts.backend === "hip" ? polyOpts.hipFamily : undefined,
        })) ?? undefined;
        if (!info || info.upToDate) return "skipped";
      } else if (info.upToDate) {
        return "skipped";
      }
    }

    if (updateProgressTimerRef.current != null) {
      window.clearTimeout(updateProgressTimerRef.current);
      updateProgressTimerRef.current = null;
    }
    updatingEngineIdRef.current = eng.id;
    setUpdatingEngineId(eng.id);
    setUpdateError(null);
    setUpdateProgress({ phase: "download", percent: 0, downloaded: 0, total: 0, speedBps: 0, message: "" });
    let cancelled = false;
    let outcome: EngineUpdateOutcome = "updated";

    try {
      if (detKey === "llamacpp") {
        const useBackend = (eng.backend || defaultLlamaBackend || "cuda").toLowerCase();
        const useCuda = eng.cudaVersion?.split(".")[0] || defaultLlamaCudaVersion || "12";
        const newPath = await downloadLlamaCpp({
          backend: useBackend,
          cudaVersion: useCuda,
          channel: localChannel,
          tag: info?.tag,
          targetDir: eng.path,
          engineId: eng.id,
        });
        const newStatus = await getLlamaCppStatus(newPath).catch(() => null);
        const updatedEng: LlamaEngine = {
          ...eng,
          path: newPath,
          backend: newStatus?.localBackend || useBackend,
          cudaVersion: newStatus?.cudaVersion || eng.cudaVersion,
          version: newStatus?.localVersion || info?.displayTag || info?.tag || eng.version,
          engineType: "llamacpp",
        };
        await onSaveEngine(updatedEng);
        if (eng.id === selectedIdRef.current) setProbeStatus(newStatus);
        setUpdateMap((prev) => ({
          ...prev,
          [eng.id]: {
            ...(prev[eng.id] || { tag: updatedEng.version || "" }),
            localVersion: updatedEng.version,
            hasUpdate: false,
            upToDate: true,
          },
        }));
        onLog?.(t("llama.updated", { path: newPath }), "system");
      } else {
        const polyOpts = resolvePolyUpdateOptions(eng, info);
        const res = await installOrUpdateOfficialEngine({
          engineType: detKey as OfficialManagedEngineType,
          existingExePath: eng.path,
          backend: detKey === "polystrata" ? polyOpts.backend : "cuda",
          hipFamily: detKey === "polystrata" && polyOpts.backend === "hip" ? polyOpts.hipFamily : undefined,
        });
        const updatedEng: LlamaEngine = {
          ...eng,
          path: res.exePath,
          backend: res.backend,
          cudaVersion: res.cudaVersion || undefined,
          version: res.version,
          engineType: detKey,
        };
        await onSaveEngine(updatedEng);
        const isCurrentSelected = eng.id === selectedIdRef.current;
        if (isCurrentSelected) {
          setEnvStatus(res.envStatus);
          setProbeStatus((prev) =>
            prev ? { ...prev, localVersion: res.version, localBackend: res.backend as LlamaBackend } : prev,
          );
        }
        setUpdateMap((prev) => ({
          ...prev,
          [eng.id]: {
            ...(prev[eng.id] || { tag: res.tag }),
            tag: res.tag,
            localVersion: res.version,
            hasUpdate: false,
            upToDate: true,
          },
        }));
        onLog?.(t("llama.updated", { path: res.exePath }), "system");
        if (res.needsEnvInit && isCurrentSelected) {
          setEnvInitReason(res.envReason || "missing_venv");
          window.setTimeout(() => setEnvInitOpen(true), 450);
        }
      }
    } catch (err) {
      const raw = err instanceof Error ? err.message : String(err);
      cancelled = raw.includes("取消");
      const msg = cancelled ? t("llama.cancelled") : raw;
      outcome = cancelled ? "cancelled" : "failed";
      setUpdateError(msg);
      onLog?.(cancelled ? t("llama.cancelled") : t("llama.failed", { error: raw }), cancelled ? "system" : "stderr");
    } finally {
      updatingEngineIdRef.current = null;
      setUpdatingEngineId(null);
      if (updateProgressTimerRef.current != null) {
        window.clearTimeout(updateProgressTimerRef.current);
      }
      updateProgressTimerRef.current = window.setTimeout(() => {
        updateProgressTimerRef.current = null;
        setUpdateProgress(null);
      }, cancelled ? 400 : 1000);
    }
    return outcome;
  };

  const handleUpdateSelected = async (force = false) => {
    if (!selectedEngine) return;
    await performEngineUpdate(selectedEngine, { force });
  };

  const handleUpdateAll = async () => {
    if (updatingEngineIdRef.current || checkingAll) return;
    const targets = engines.filter((eng) => {
      if (!updateMap[eng.id]?.hasUpdate) return false;
      const key = getEngineTypeDisplay(eng.engineType, eng.path).key;
      return key === "llamacpp" || key === "basalt" || key === "polystrata";
    });
    if (targets.length === 0) return;
    batchCancelRef.current = false;
    setUpdateError(null);
    setBatchUpdate({ total: targets.length, completed: 0, currentId: targets[0].id });
    try {
      for (let i = 0; i < targets.length; i += 1) {
        if (batchCancelRef.current) break;
        const eng = targets[i];
        setBatchUpdate({ total: targets.length, completed: i, currentId: eng.id });
        const outcome = await performEngineUpdate(eng);
        if (outcome === "cancelled" || batchCancelRef.current) break;
        setBatchUpdate({ total: targets.length, completed: i + 1, currentId: null });
      }
    } finally {
      batchCancelRef.current = false;
      setBatchUpdate(null);
    }
  };

  const handleCancelSelectedUpdate = () => {
    const targetEngine = updatingEngineId
      ? engines.find((eng) => eng.id === updatingEngineId) || selectedEngine
      : selectedEngine;
    if (!targetEngine) return;
    if (batchUpdate) batchCancelRef.current = true;
    const detKey = resolveOfficialUpdateKey(targetEngine);
    if (detKey === "llamacpp") {
      void cancelLlamaCppUpdate().catch(() => undefined);
    } else {
      void cancelOfficialEngineUpdate().catch(() => undefined);
    }
  };

  const handlePickDir = async () => {
    setDirCandidates(null);
    try {
      const res = await pickServerDir();
      if (res.status === "selected" && res.selectedPath) {
        setDraftPath(res.selectedPath);
        void probePath(res.selectedPath);
      } else if (res.status === "multiple" && res.candidates.length > 0) {
        setDirCandidates(res.candidates);
        const match =
          res.candidates.find((c) => c.path.toLowerCase() === draftPath.toLowerCase()) ||
          res.candidates[0];
        if (match) {
          setDraftPath(match.path);
          void probePath(match.path);
        }
      } else if (res.status === "none") {
        const manual = await pickServerFile();
        if (manual) {
          setDraftPath(manual);
          void probePath(manual);
        }
      }
    } catch { /* ignore */ }
  };

  const handlePickFile = async () => {
    setDirCandidates(null);
    try {
      const manual = await pickServerFile();
      if (manual) {
        setDraftPath(manual);
        void probePath(manual);
      }
    } catch { /* ignore */ }
  };

  const handleSelectCandidate = (candidate: ServerCandidate) => {
    setDraftPath(candidate.path);
    void probePath(candidate.path);
  };

  const isModified = useMemo(() => {
    if (!selectedEngine) return false;
    return (
      draftName.trim() !== selectedEngine.name.trim() ||
      draftPath.trim() !== selectedEngine.path.trim()
    );
  }, [selectedEngine, draftName, draftPath]);

  const handleSave = () => {
    if (!selectedEngine || !draftPath.trim()) return;
    const trimmedPath = draftPath.trim();
    const detectedType = (probeStatus?.engineType as EngineType) || detectEngineType(trimmedPath);
    const updated: LlamaEngine = {
      ...selectedEngine,
      name: draftName.trim() || selectedEngine.name,
      path: trimmedPath,
      backend: probeStatus?.localBackend || selectedEngine.backend || "cuda",
      cudaVersion: probeStatus?.cudaVersion || selectedEngine.cudaVersion,
      version: probeStatus?.localVersion || selectedEngine.version,
      engineType: detectedType,
    };
    onSaveEngine(updated);
    setSaveSuccess(true);
    setTimeout(() => setSaveSuccess(false), 1800);
  };

  if (!open) return null;

  const isActive = selectedEngine?.id === activeEngineId;
  const hasDirCandidates = Boolean(dirCandidates && dirCandidates.length > 1);
  const selectedTypeDisplay = selectedEngine
    ? getEngineTypeDisplay(probeStatus?.engineType || selectedEngine.engineType, draftPath || selectedEngine.path)
    : null;
  const selectedDetKey = selectedTypeDisplay?.key ?? null;
  const selectedIsOfficialUpdatable =
    selectedDetKey === "llamacpp" || selectedDetKey === "basalt" || selectedDetKey === "polystrata";
  const selectedUpdateInfo = selectedEngine ? updateMap[selectedEngine.id] : undefined;
  const isUpdatingCurrent = Boolean(selectedEngine && updatingEngineId === selectedEngine.id);
  const isCheckingCurrent = Boolean(selectedEngine && (checkingId === selectedEngine.id || checkingAll));
  const isIndeterminate = Boolean(updateProgress && updateProgress.phase === "download" && updateProgress.total === 0);
  const exactProgressPercent = useMemo(() => {
    if (!updateProgress) return 0;
    if (updateProgress.phase === "done") return 100;
    if (updateProgress.total > 0) {
      return Math.min(100, Math.max(0, (updateProgress.downloaded / updateProgress.total) * 100));
    }
    return Math.min(100, Math.max(0, updateProgress.percent));
  }, [updateProgress]);
  const displayProgressPercent = Math.min(100, Math.floor(exactProgressPercent));
  const batchCurrentIndex = batchUpdate ? Math.min(batchUpdate.completed + 1, batchUpdate.total) : 0;
  const batchCurrentEngine = batchUpdate?.currentId
    ? engines.find((eng) => eng.id === batchUpdate.currentId)
    : undefined;

  // 顶部副标题：平静展示「类型 · 版本 · 后端」，分支名与类型同名时不重复写类型
  const headerMetaText = (() => {
    if (!selectedEngine) return "";
    const parts: string[] = [];
    if (selectedTypeDisplay && selectedTypeDisplay.label.toLowerCase() !== selectedEngine.name.trim().toLowerCase()) {
      parts.push(selectedTypeDisplay.label);
    }
    const ver = selectedUpdateInfo?.localVersion || probeStatus?.localVersion || selectedEngine.version;
    if (ver) parts.push(ver);
    const backendLabel = formatEngineBackend(
      probeStatus?.localBackend || selectedEngine.backend,
      probeStatus?.cudaVersion || selectedEngine.cudaVersion,
    );
    if (backendLabel) parts.push(backendLabel);
    return parts.join(" · ");
  })();

  return (
    <div
      className="modal-backdrop engine-hub-backdrop"
      onMouseDown={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="engine-hub-modal" role="dialog" aria-modal="true" aria-label={t("llama.hubTitle")}>
        <header className="engine-hub-header">
          <div className="engine-hub-title-icon">
            <Cpu size={17} />
          </div>
          <div className="engine-hub-header-copy">
            <h2>{t("llama.hubTitle")}</h2>
          </div>
          <div className="engine-hub-header-actions">
            {activeTab === "installed" && (
              <button
                type="button"
                className="engine-hub-action-btn"
                disabled={checkingAll || updatingEngineId !== null}
                onClick={() => void handleCheckAll()}
              >
                <RefreshCw size={12} className={checkingAll ? "spin" : ""} />
                <span>
                  {checkingAll
                    ? t("llama.checking")
                    : updatableCount > 0
                      ? t("llama.checkAllUpdatesCount", { count: updatableCount })
                      : t("llama.checkAllUpdates")}
                </span>
              </button>
            )}
            {activeTab === "installed" && (updatableCount > 0 || batchUpdate !== null) && (
              <button
                type="button"
                className="engine-hub-batch-btn"
                disabled={checkingAll || checkingId !== null || updatingEngineId !== null}
                onClick={() => void handleUpdateAll()}
              >
                {batchUpdate ? (
                  <>
                    <Loader2 size={12} className="spin" />
                    <span>
                      {t("llama.updatingAllShort", {
                        current: batchCurrentIndex,
                        total: batchUpdate.total,
                      })}
                    </span>
                  </>
                ) : (
                  <>
                    <Download size={13} />
                    <span>{t("llama.updateAll")}</span>
                    <em className="engine-hub-batch-count">{updatableCount}</em>
                  </>
                )}
              </button>
            )}
            <button
              type="button"
              className="engine-hub-icon-button"
              aria-label={t("ariaClose")}
              title={t("ariaClose")}
              onClick={onClose}
            >
              <X size={16} />
            </button>
          </div>
        </header>

        {/* 双 Tab 切换栏：我的引擎 | 获取与支持 */}
        <nav className="engine-hub-tabs" role="tablist">
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === "installed"}
            className={cn("engine-hub-tab", activeTab === "installed" && "active")}
            onClick={() => setActiveTab("installed")}
          >
            <GitBranch size={13} />
            <span>{t("llama.hubTabInstalled", { count: engines.length })}</span>
            {updatableCount > 0 && <span className="engine-hub-tab-dot" title={t("llama.hasUpdateBadge")} />}
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === "catalog"}
            className={cn("engine-hub-tab", activeTab === "catalog" && "active")}
            onClick={() => setActiveTab("catalog")}
          >
            <Layers size={13} />
            <span>{t("llama.hubTabCatalog", { count: SUPPORTED_ENGINES.length })}</span>
          </button>
        </nav>

        {batchUpdate && (
          <div className="engine-hub-batch-strip" role="status" aria-live="polite">
            <div className="engine-hub-batch-strip-info">
              <Loader2 size={13} className="spin engine-hub-batch-strip-spinner" />
              <span className="engine-hub-batch-strip-title">
                {t("llama.updatingAllProgress", {
                  current: batchCurrentIndex,
                  total: batchUpdate.total,
                })}
              </span>
              {batchCurrentEngine && (
                <span className="engine-hub-batch-strip-engine" title={batchCurrentEngine.name}>
                  · {batchCurrentEngine.name}
                </span>
              )}
            </div>
            <div className="engine-hub-batch-strip-right">
              {updateProgress && updateProgress.speedBps > 0 && updateProgress.phase === "download" && (
                <span className="engine-hub-progress-speed">
                  {formatBytes(updateProgress.speedBps)}/s
                </span>
              )}
              {updateProgress && !isIndeterminate && (
                <strong className="engine-hub-batch-strip-percent">{displayProgressPercent}%</strong>
              )}
              <button
                type="button"
                className="engine-hub-batch-cancel"
                aria-label={t("llama.cancelAllUpdates")}
                title={t("llama.cancelAllUpdates")}
                onClick={handleCancelSelectedUpdate}
              >
                <X size={12} />
              </button>
            </div>
            <div className="engine-hub-batch-strip-bar" aria-hidden="true">
              <div
                className={cn("engine-hub-batch-strip-fill", isIndeterminate && "indeterminate")}
                style={isIndeterminate ? undefined : { width: `${exactProgressPercent.toFixed(2)}%` }}
              />
            </div>
          </div>
        )}

        {activeTab === "installed" ? (
          <div className="engine-hub-body">
            {/* 精简左侧栏：去冗余标题，直接搜索 + 列表 + 添加分支 */}
            <aside className="engine-hub-card engine-hub-sidebar">
              <div className="engine-hub-search-wrap compact-top">
                <Search size={13} className="engine-hub-search-icon" />
                <input
                  type="text"
                  className="engine-hub-search-input"
                  placeholder={t("llama.searchPlaceholder")}
                  value={query}
                  onChange={(e) => setQuery(e.target.value)}
                />
              </div>

              <div className="engine-hub-branch-list">
                {filteredEngines.length === 0 ? (
                  <div className="engine-hub-empty">
                    <span>{t("llama.noMatchingBranches")}</span>
                  </div>
                ) : (
                  filteredEngines.map((item) => {
                    const isCurActive = item.id === activeEngineId;
                    const isCurSelected = item.id === selectedEngine?.id;
                    const itemHasUpdate = Boolean(updateMap[item.id]?.hasUpdate);
                    const itemTypeKey = getEngineTypeDisplay(item.engineType, item.path).key;
                    const itemBackend =
                      itemTypeKey === "basalt"
                        ? "cuda"
                        : isCurSelected && probeStatus?.localBackend
                          ? probeStatus.localBackend
                          : item.backend || "cuda";
                    const itemCuda =
                      isCurSelected && probeStatus?.cudaVersion
                        ? probeStatus.cudaVersion
                        : item.cudaVersion || (itemTypeKey === "basalt" ? "13" : undefined);
                    return (
                      <div
                        key={item.id}
                        className={cn("engine-hub-branch-item", isCurSelected && "selected")}
                        onClick={() => setSelectedId(item.id)}
                      >
                        <div className="engine-hub-item-left">
                          <span className="engine-hub-status-dot">
                            {isCurActive ? (
                              <Check size={13} className="engine-hub-check-active" />
                            ) : (
                              <span className="engine-hub-check-placeholder" />
                            )}
                          </span>
                          <span className="engine-hub-item-name" title={item.name}>
                            {item.name}
                          </span>
                          {itemHasUpdate && (
                            <span className="engine-hub-update-dot" title={t("llama.hasUpdateBadge")} />
                          )}
                        </div>
                        <span
                          className={cn(
                            "engine-hub-tag backend",
                            itemBackend.toLowerCase(),
                          )}
                        >
                          {formatEngineBackend(itemBackend, itemCuda)}
                        </span>
                      </div>
                    );
                  })
                )}
              </div>

              <div className="engine-hub-sidebar-footer">
                <button type="button" className="engine-hub-add-btn" onClick={onOpenAddModal}>
                  <Plus size={13} />
                  <span>{t("llama.addBranch")}</span>
                </button>
              </div>
            </aside>

            <main className="engine-hub-main">
              {selectedEngine ? (
                <section className="engine-hub-card engine-hub-detail">
                  {/* 顶部身份栏：标题 + 平静副文本，右上角固定「删除 + 打开目录」 */}
                  <div className="engine-hub-card-head engine-hub-detail-head clean">
                    <div className="engine-hub-engine-tile">
                      <Cpu size={16} />
                    </div>
                    <div className="engine-hub-identity">
                      <h3 title={selectedEngine.name}>{selectedEngine.name}</h3>
                      <div className="engine-hub-meta-subtitle">
                        {probing ? (
                          <Loader2 size={11} className="spin" />
                        ) : (
                          <span>{headerMetaText || "--"}</span>
                        )}
                      </div>
                    </div>
                    <div className="engine-hub-detail-actions">
                      {engines.length > 1 && (
                        <button
                          type="button"
                          className="engine-hub-icon-button danger"
                          aria-label={t("llama.deleteBranch")}
                          title={t("llama.deleteBranch")}
                          onClick={() => setDeletingEngine(selectedEngine)}
                        >
                          <Trash2 size={14} />
                        </button>
                      )}
                      <button
                        type="button"
                        className="engine-hub-action-btn"
                        onClick={() => void revealInFolder(selectedEngine.path)}
                      >
                        <FolderOpen size={13} />
                        <span>{t("llama.openFolder")}</span>
                      </button>
                    </div>
                  </div>

                  {/* 统一对齐的干净列表行（无内嵌框、无冗余构建信息区） */}
                  <div className="engine-hub-rows">
                    {selectedIsOfficialUpdatable && (
                      <div className="engine-hub-row engine-hub-update-row">
                        <span className="engine-hub-label">{t("llama.hubUpdateRowLabel")}</span>
                        <div className="engine-hub-control engine-hub-update-inline">
                          <div className="engine-hub-update-status-copy">
                            {selectedUpdateInfo ? (
                              <>
                                <span className="engine-hub-update-ver-text">
                                  {t("llama.remoteVersionLabel")} {selectedUpdateInfo.displayTag || selectedUpdateInfo.tag}
                                  {selectedUpdateInfo.sizeBytes ? ` · ${formatMB(selectedUpdateInfo.sizeBytes)}` : ""}
                                </span>
                                {selectedUpdateInfo.upToDate && (
                                  <span className="engine-hub-inline-ok">
                                    <Check size={12} />
                                    <span>{t("llama.upToDateBadge")}</span>
                                  </span>
                                )}
                                {selectedUpdateInfo.hasUpdate && (
                                  <span className="engine-ver-status-pill updatable">
                                    <span>{t("llama.updateAvailableBadge")}</span>
                                  </span>
                                )}
                              </>
                            ) : (
                              <span className="engine-hub-update-hint-text">
                                {isCheckingCurrent ? t("llama.checking") : t("llama.clickToCheckUpdate")}
                              </span>
                            )}
                          </div>

                          <div className="engine-hub-update-actions">
                            {selectedDetKey === "llamacpp" && (
                              <select
                                className="engine-hub-mini-select"
                                value={localChannel}
                                disabled={isUpdatingCurrent}
                                aria-label={t("llama.releaseChannelTitle")}
                                title={t("llama.channelSwitchTitle")}
                                onChange={(e) => {
                                  const next: LlamaReleaseChannel = e.target.value === "stable" ? "stable" : "nightly";
                                  setLocalChannel(next);
                                  onChangeLlamaReleaseChannel?.(next);
                                  setUpdateMap((prev) => {
                                    const copy = { ...prev };
                                    delete copy[selectedEngine.id];
                                    return copy;
                                  });
                                  void checkSingleEngine(selectedEngine, { channel: next });
                                }}
                              >
                                <option value="stable">{t("llama.channelStable")}</option>
                                <option value="nightly">{t("llama.channelNightly")}</option>
                              </select>
                            )}

                            {selectedDetKey === "polystrata" && (
                              <div className="engine-hub-poly-selects">
                                <select
                                  className="engine-hub-mini-select"
                                  value={polyBackend}
                                  disabled={isUpdatingCurrent}
                                  onChange={(e) => {
                                    const next = e.target.value === "hip" ? "hip" : "cuda";
                                    setPolyBackend(next);
                                    void checkSingleEngine(selectedEngine, {
                                      backend: next,
                                      hipFamily: next === "hip" ? polyHipFamily : undefined,
                                    });
                                  }}
                                >
                                  <option value="cuda">CUDA</option>
                                  <option value="hip">AMD HIP</option>
                                </select>
                                {polyBackend === "hip" && (
                                  <select
                                    className="engine-hub-mini-select"
                                    value={polyHipFamily}
                                    disabled={isUpdatingCurrent}
                                    onChange={(e) => {
                                      const fam = e.target.value;
                                      setPolyHipFamily(fam);
                                      void checkSingleEngine(selectedEngine, {
                                        backend: "hip",
                                        hipFamily: fam,
                                      });
                                    }}
                                  >
                                    {POLY_HIP_OPTIONS.map((o) => (
                                      <option key={o.value} value={o.value}>
                                        {o.label}
                                      </option>
                                    ))}
                                  </select>
                                )}
                              </div>
                            )}

                            {selectedUpdateInfo ? (
                              <>
                                <button
                                  type="button"
                                  className="engine-hub-action-btn engine-hub-icon-refresh-btn"
                                  disabled={isCheckingCurrent || updatingEngineId !== null}
                                  title={t("llama.recheckUpdateTitle")}
                                  onClick={() =>
                                    void checkSingleEngine(selectedEngine, {
                                      backend: selectedDetKey === "polystrata" ? polyBackend : undefined,
                                      hipFamily: selectedDetKey === "polystrata" && polyBackend === "hip" ? polyHipFamily : undefined,
                                    })
                                  }
                                >
                                  <RefreshCw size={12} className={isCheckingCurrent ? "spin" : ""} />
                                </button>
                                {selectedUpdateInfo.upToDate ? (
                                  <button
                                    type="button"
                                    className="engine-hub-action-btn"
                                    disabled={updatingEngineId !== null || isCheckingCurrent}
                                    onClick={() => void handleUpdateSelected(true)}
                                  >
                                    <RotateCw size={12} className={isUpdatingCurrent ? "spin" : ""} />
                                    <span>{t("llama.forceReinstall")}</span>
                                  </button>
                                ) : (
                                  <button
                                    type="button"
                                    className="engine-primary-btn compact"
                                    disabled={updatingEngineId !== null || isCheckingCurrent}
                                    onClick={() => void handleUpdateSelected(false)}
                                  >
                                    {isUpdatingCurrent ? <Loader2 size={12} className="spin" /> : <Download size={12} />}
                                    <span>{t("llama.updateBtnTag", { tag: selectedUpdateInfo.tag })}</span>
                                  </button>
                                )}
                              </>
                            ) : (
                              <button
                                type="button"
                                className="engine-hub-action-btn"
                                disabled={isCheckingCurrent || updatingEngineId !== null}
                                onClick={() =>
                                  void checkSingleEngine(selectedEngine, {
                                    backend: selectedDetKey === "polystrata" ? polyBackend : undefined,
                                    hipFamily: selectedDetKey === "polystrata" && polyBackend === "hip" ? polyHipFamily : undefined,
                                  })
                                }
                              >
                                <RefreshCw size={12} className={isCheckingCurrent ? "spin" : ""} />
                                <span>{t("llama.checkUpdateBtn")}</span>
                              </button>
                            )}
                          </div>
                        </div>

                        {isUpdatingCurrent && updateProgress && (
                          <div className="engine-hub-inline-progress full-width">
                            <div className="engine-hub-progress-row">
                              <div className="engine-hub-progress-left">
                                {updateProgress.speedBps > 0 && updateProgress.phase === "download" && (
                                  <span className="engine-hub-progress-speed">
                                    {formatBytes(updateProgress.speedBps)}/s
                                  </span>
                                )}
                              </div>
                              <div className="engine-hub-progress-right">
                                {updateProgress.phase === "download" && (updateProgress.downloaded > 0 || updateProgress.total > 0) && (
                                  <span className="engine-hub-progress-size">
                                    {updateProgress.total > 0
                                      ? `${formatMB(updateProgress.downloaded)} / ${formatMB(updateProgress.total)}`
                                      : formatMB(updateProgress.downloaded)}
                                  </span>
                                )}
                                {!isIndeterminate && (
                                  <strong className="engine-hub-progress-percent">{displayProgressPercent}%</strong>
                                )}
                                {updateProgress.phase !== "done" && (
                                  <button
                                    type="button"
                                    className="ghost-icon compact"
                                    onClick={handleCancelSelectedUpdate}
                                    title={t("llama.cancelUpdate")}
                                  >
                                    <X size={13} />
                                  </button>
                                )}
                              </div>
                            </div>
                            <div className="download-bar">
                              <div
                                key={isIndeterminate ? "indeterminate" : updateProgress.phase}
                                className={cn("download-bar-inner", isIndeterminate && "indeterminate")}
                                style={isIndeterminate ? undefined : { width: `${exactProgressPercent.toFixed(2)}%` }}
                              />
                            </div>
                          </div>
                        )}

                        {updateError && <p className="import-error engine-hub-update-err">{updateError}</p>}
                      </div>
                    )}

                    {(selectedDetKey === "basalt" || selectedDetKey === "polystrata") && (
                      <div className="engine-hub-row">
                        <span className="engine-hub-label">{t("llama.envInit.envRowLabel")}</span>
                        <div className="engine-hub-control engine-hub-env-inline">
                          {envStatus ? (
                            envStatus.venvReady ? (
                              <span className="engine-hub-inline-ok">
                                <Check size={12} />
                                <span>{t("llama.envInit.statusVenvReady")}</span>
                              </span>
                            ) : (
                              <span className="engine-badge warn">
                                <AlertTriangle size={11} />
                                <span>{t("llama.envInit.statusVenvMissing")}</span>
                              </span>
                            )
                          ) : (
                            <span className="engine-hub-meta-value">--</span>
                          )}
                          <button
                            type="button"
                            className="engine-hub-action-btn"
                            onClick={() => {
                              setEnvInitReason(envStatus && !envStatus.venvReady ? "missing_venv" : null);
                              setEnvInitOpen(true);
                            }}
                          >
                            <Terminal size={12} />
                            <span>{t("llama.envInit.openBtn")}</span>
                          </button>
                        </div>
                      </div>
                    )}

                    <div className="engine-hub-row">
                      <label className="engine-hub-label" htmlFor="engine-hub-name">
                        {t("llama.branchName")}
                      </label>
                      <div className="engine-hub-control">
                        <input
                          id="engine-hub-name"
                          type="text"
                          className="engine-hub-input"
                          value={draftName}
                          onChange={(e) => setDraftName(e.target.value)}
                          placeholder={t("llama.branchNamePlaceholder")}
                        />
                      </div>
                    </div>

                    <div className="engine-hub-row">
                      <label className="engine-hub-label" htmlFor="engine-hub-path">
                        {t("llama.branchPath")}
                      </label>
                      <div className="engine-hub-control path">
                        <input
                          id="engine-hub-path"
                          type="text"
                          className="engine-hub-input monospace"
                          value={draftPath}
                          onChange={(e) => {
                            setDraftPath(e.target.value);
                            setDirCandidates(null);
                          }}
                          placeholder={t("llama.branchPathPlaceholder")}
                        />
                        <button
                          type="button"
                          className="engine-hub-action-btn engine-hub-browse-btn"
                          onClick={() => void handlePickDir()}
                          title={t("llama.pickDirTitle")}
                        >
                          <FolderOpen size={12} />
                          <span>{t("llama.pickDirShort")}</span>
                        </button>
                        <button
                          type="button"
                          className="engine-hub-action-btn engine-hub-browse-btn"
                          onClick={() => void handlePickFile()}
                          title={t("llama.pickFile")}
                        >
                          <FileCode size={12} />
                          <span>{t("llama.pickFileShort")}</span>
                        </button>
                      </div>
                    </div>

                    {hasDirCandidates && (
                      <div className="engine-hub-row">
                        <span className="engine-hub-label">{t("llama.candidateLabel")}</span>
                        <div className="engine-hub-control">
                          <div className="engine-hub-candidate-chips">
                            {dirCandidates!.map((candidate) => (
                              <button
                                key={candidate.path}
                                type="button"
                                className={cn(
                                  "engine-hub-candidate-chip",
                                  draftPath === candidate.path && "selected",
                                )}
                                title={candidate.path}
                                onClick={() => handleSelectCandidate(candidate)}
                              >
                                <FileCode size={12} />
                                <span>{candidate.name}</span>
                              </button>
                            ))}
                          </div>
                        </div>
                      </div>
                    )}
                  </div>

                  {/* 固定底部操作栏：左下角永远固定「主引擎」槽位，右下角固定「保存」 */}
                  <div className="engine-hub-save-row split">
                    <div className="engine-hub-footer-left">
                      {isActive ? (
                        <button
                          type="button"
                          disabled
                          className="engine-hub-main-toggle-btn active"
                        >
                          <Check size={13} />
                          <span>{t("llama.currentMainEngine")}</span>
                        </button>
                      ) : (
                        <button
                          type="button"
                          className="engine-hub-main-toggle-btn"
                          onClick={() => onSelectActiveEngine(selectedEngine)}
                        >
                          <Circle size={12} />
                          <span>{t("llama.setAsMainEngine")}</span>
                        </button>
                      )}
                    </div>

                    <div className="engine-hub-footer-right">
                      {saveSuccess ? (
                        <span className="engine-hub-saved-hint">
                          <Check size={13} />
                          <span>{t("saved")}</span>
                        </span>
                      ) : isModified ? (
                        <span className="engine-hub-dirty-hint">
                          <span>{t("llama.unsavedChanges")}</span>
                        </span>
                      ) : null}
                      <button
                        type="button"
                        className="engine-hub-save-btn"
                        disabled={!isModified || !draftPath.trim()}
                        onClick={handleSave}
                      >
                        <Save size={13} />
                        <span>{t("save")}</span>
                      </button>
                    </div>
                  </div>
                </section>
              ) : (
                <div className="engine-hub-no-selection">
                  <span>{t("llama.noBranchSelected")}</span>
                </div>
              )}
            </main>
          </div>
        ) : (
          <div className="engine-hub-catalog-body">
            <SupportedEnginesGrid
              engines={engines}
              onInstallOfficialEngine={onInstallOfficialEngine}
              onImportLocal={onOpenAddModal}
              onManageEngine={(engineType) => {
                const match = engines.find(
                  (eng) => getEngineTypeDisplay(eng.engineType, eng.path).key === engineType,
                );
                if (match) setSelectedId(match.id);
                setActiveTab("installed");
              }}
            />
          </div>
        )}
      </div>

      {/* Basalt / PolyStrata 运行环境初始化弹窗 */}
      {selectedEngine && (selectedDetKey === "basalt" || selectedDetKey === "polystrata") && (
        <EngineEnvInitModal
          open={envInitOpen}
          engineType={selectedDetKey}
          initialStatus={envStatus}
          probePath={draftPath || selectedEngine.path}
          reason={envInitReason}
          onClose={() => setEnvInitOpen(false)}
          onEnvUpdated={(next) => setEnvStatus(next)}
        />
      )}

      {/* 删除分支二次确认弹窗 */}
      {deletingEngine && (
        <ConfirmModal
          title={t("llama.deleteBranch")}
          description={t("llama.deleteBranchConfirm", { name: deletingEngine.name })}
          confirmLabel={t("confirmDeleteLabel")}
          onConfirm={() => {
            onDeleteEngine(deletingEngine.id);
            setDeletingEngine(null);
          }}
          onClose={() => setDeletingEngine(null)}
        />
      )}
    </div>
  );
}
