import type { EngineType, InferenceMetrics, LlamaLogPayload, ModelAsset, RealtimeTpsSample, ShortcutsConfig } from "./types";
import { formatMessage, getLocale } from "./i18n";
import { writeClipboard } from "./tauri";

export const ACCENTS = ["violet", "cyan", "amber", "rose"] as const;
export const EMPTY_STATUS = { running: false } as const;

/** 取模型的显示名：优先自定义名，否则用默认名 */
export function modelTitle(model: ModelAsset) {
  const custom = model.displayName?.trim();
  return custom || model.name;
}

/** 格式化字节（自适应 B / KB / MB / GB） */
export function formatBytes(bytes: number): string {
  if (!bytes || bytes <= 0) return formatMessage(getLocale(), "bytes.unknown");
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  if (bytes < 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  const gb = bytes / (1024 * 1024 * 1024);
  return `${gb.toFixed(gb >= 10 ? 1 : 2)} GB`;
}

/** 转换为以 MB 为单位（如 "20.7 MB"） */
export function formatMB(bytes: number): string {
  if (!bytes || bytes <= 0) return "0.0 MB";
  const mb = bytes / (1024 * 1024);
  return `${mb.toFixed(mb >= 100 ? 0 : 1)} MB`;
}

export function fileName(path: string) {
  return path.split(/[\\/]/).pop() || path;
}


/** 判断模型路径是否为 .basalt 单文件格式 */
export function isBasaltModelPath(path?: string | null): boolean {
  return Boolean(path && path.trim().toLowerCase().endsWith(".basalt"));
}

/** 判断模型路径是否为 .ninfer 容器格式 */
export function isNinferModelPath(path?: string | null): boolean {
  return Boolean(path && path.trim().toLowerCase().endsWith(".ninfer"));
}

/** 智能推断可执行程序的引擎类型 */
export function detectEngineType(path?: string): EngineType {
  if (!path) return "llamacpp";
  const lower = path.toLowerCase();
  const file = lower.split(/[\/\\]/).pop() || lower;
  if (file === "basalt.exe" || file === "basalt") {
    return "basalt";
  }
  if (
    file === "strata-poly.exe"
    || file === "strata-poly"
    || file.includes("strata-poly")
    || file.includes("polystrata")
  ) {
    if (lower.includes("kvmem") || lower.includes("workers\\polystrata") || lower.includes("workers/polystrata")) {
      return "polystrata_kvmem";
    }
    return "polystrata";
  }
  if (file.includes("ninfer") && (file.includes("kvmem") || lower.includes("kvmem"))) {
    return "ninfer_kvmem";
  }
  if (file.startsWith("ninfer") || file.includes("ninfer")) {
    return "ninfer";
  }
  return "llamacpp";
}

/** 获取引擎架构类型元数据（key 与规范显示名称：llama.cpp | ninfer | kvmem-ninfer | polystrata | kvmem-polystrata | basalt） */
export function getEngineTypeDisplay(
  engineType?: string | null,
  path?: string | null,
): { key: EngineType; label: "llama.cpp" | "ninfer" | "kvmem-ninfer" | "polystrata" | "kvmem-polystrata" | "basalt" } {
  let key: EngineType = "llamacpp";
  if (
    engineType === "basalt"
    || engineType === "polystrata_kvmem"
    || engineType === "polystrata"
    || engineType === "ninfer_kvmem"
    || engineType === "ninfer"
    || engineType === "llamacpp"
  ) {
    key = engineType;
  } else if (path) {
    key = detectEngineType(path);
  }
  const label =
    key === "basalt"
      ? "basalt"
      : key === "polystrata_kvmem"
        ? "kvmem-polystrata"
        : key === "polystrata"
          ? "polystrata"
          : key === "ninfer_kvmem"
            ? "kvmem-ninfer"
            : key === "ninfer"
              ? "ninfer"
              : "llama.cpp";
  return { key, label };
}

/** 格式化 llama.cpp 远程版本标签（稳定版同时展示其承载构建号，如 "v1.1.1 (b12977)"） */
export function formatLlamaReleaseTag(tag?: string | null, buildTag?: string | null): string {
  const t = (tag || "").trim();
  const b = (buildTag || "").trim();
  if (!t) return b;
  if (b && b.toLowerCase() !== t.toLowerCase()) {
    return `${t} (${b})`;
  }
  return t;
}

/** 比对本地 llama.cpp 版本是否已与目标通道远程发布一致（兼容 bXXXX、vX.Y.Z 与 "v1.1.1 (b12977)"） */
export function isLlamaVersionUpToDate(
  localVersion: string | null | undefined,
  remote: { tag: string; buildTag?: string | null },
): boolean {
  const local = (localVersion || "").trim().toLowerCase();
  const remoteTag = (remote.tag || "").trim().toLowerCase();
  const remoteBuild = (remote.buildTag || "").trim().toLowerCase();
  if (!local || !remoteTag) return false;
  if (local === remoteTag || remoteTag.endsWith(local)) return true;
  if (remoteBuild && (local === remoteBuild || remoteBuild.endsWith(local))) return true;
  const localBuild = local.match(/\bb\d+\b/)?.[0];
  if (localBuild) {
    if (remoteBuild && localBuild === remoteBuild) return true;
    const remoteTagBuild = remoteTag.match(/\bb\d+\b/)?.[0];
    if (remoteTagBuild && localBuild === remoteTagBuild) return true;
  }
  const localSemver = local.match(/\bv\d+(?:\.\d+)+/)?.[0];
  if (localSemver && localSemver === remoteTag) return true;
  return false;
}

/** 从文件名或路径中智能提取量化级别（支持 Q4_K_M、IQ4_XS、RK8V4、MXFP8、NVFP4、STQ、FP8、INT8、3.7bpw、F16 等） */
export function parseQuantization(path: string, fallback: string): string {
  const match = path.match(/(?:I?Q\d(?:_[A-Z0-9]+)+|\d+(?:\.\d+)?bpw|(?:FP|BF|F)16|(?:FP|F)32|RK8V4|RK4V4-E8|RK4V4_E8|RK4V4|RK2V4-E8|RK2V4_E8|K8V4|MXFP8|MXFP4|NVFP4|STQ|FP8|INT8|INT4|GSQ)/i)?.[0];
  if (!match) return fallback;
  return match.toLowerCase().endsWith("bpw") ? match : match.toUpperCase();
}

export function timeLabel(timestamp: number) {
  const locale = getLocale() === "en" ? "en-US" : "zh-CN";
  return new Date(timestamp).toLocaleTimeString(locale, { hour12: false, hour: "2-digit", minute: "2-digit", second: "2-digit" });
}

export function cn(...values: Array<string | false | null | undefined>) {
  return values.filter(Boolean).join(" ");
}

/** 逐字段 === 比较两个扁平对象；轮询结果未变化时保持旧引用，避免无意义的 setState 触发全树重渲染 */
export function shallowEqualFields<T extends object>(a: T, b: T): boolean {
  if (a === b) return true;
  const keysA = Object.keys(a) as Array<keyof T>;
  const keysB = Object.keys(b) as Array<keyof T>;
  if (keysA.length !== keysB.length) return false;
  return keysA.every((key) => a[key] === b[key]);
}

export function newLog(line: string, stream: LlamaLogPayload["stream"] = "system"): LlamaLogPayload {
  return { line, stream, timestamp: Date.now() };
}

/** 下载速度格式化：MB/s 一位小数，否则 KB/s 取整；无速度返回空串 */
export function humanSpeed(speedBps: number): string {
  if (speedBps <= 0) return "";
  if (speedBps >= 1024 * 1024) return (speedBps / 1024 / 1024).toFixed(1) + " MB/s";
  return Math.round(speedBps / 1024) + " KB/s";
}

/** llama.cpp / ninfer 日志行着色：按流与日志级别（I/W/E 或 INFO/WARNING/ERROR 单词）分类 */
export const lineKind = (stream: LlamaLogPayload["stream"], line: string): "system" | "err" | "warn" | "msg" => {
  if (stream === "system") return "system";
  if (stream === "stderr") {
    // llama.cpp 日志格式：时间戳 + 级别字母（I/W/E），如 "0.00.105.500 I cmn  ..."
    const tag = line.match(/^\S+\s+([IWE])\s/)?.at(1)?.toUpperCase();
    if (tag === "E") return "err";
    if (tag === "W") return "warn";
    // ninfer 日志格式：日期 + 时间 + 级别单词，如 "2026-10-08 11:13:18.505  INFO  req#1 done | ..."
    const word = line.match(/^\S+\s+\S+\s+(INFO|WARN(?:ING)?|ERROR|CRITICAL|FATAL)\b/i)?.at(1)?.toUpperCase();
    if (word === "ERROR" || word === "CRITICAL" || word === "FATAL") return "err";
    if (word === "WARN" || word === "WARNING") return "warn";
  }
  return "msg";
};

export interface LogTimingFragment {
  type: "task_start" | "task_end" | "prefill" | "decode" | "decode_progress" | "total" | "cache" | "ttft" | "queue" | "generic_speed" | "mtp";
  taskId?: string;
  speed?: number; // tokens/sec
  tokens?: number;
  timeMs?: number;
  msPerToken?: number;
  cachedTokens?: number;
  totalPromptTokens?: number;
  cacheHitRatio?: number;
  mtpAcceptedTokens?: number;
  mtpDraftTokens?: number;
  mtpAcceptRatio?: number;
  specBackend?: string;
}

/**
 * 解析 NInfer 时长字段（实测自 ninfer-serve.exe stderr done 行）：
 * - 亚秒 → `65.5 ms` / `389 ms`
 * - 秒级 → `2.1s`
 * - 超过 1 分钟 → 复合格式 `1m 51.9s` / `11m 6.14s`（甚至 `1h 2m 3.4s`）
 * 匹配失败返回 undefined。
 */
export function parseNinferDurationMs(raw: string): number | undefined {
  const m = raw
    .trim()
    .match(/^(?:(\d+(?:\.\d+)?)\s*h)?\s*(?:(\d+(?:\.\d+)?)\s*m(?!s))?\s*(?:(\d+(?:\.\d+)?)\s*(ms|s))?\s*$/i);
  if (!m || (m[1] == null && m[2] == null && m[3] == null)) return undefined;
  let ms = 0;
  if (m[1] != null) ms += parseFloat(m[1]) * 3600000;
  if (m[2] != null) ms += parseFloat(m[2]) * 60000;
  if (m[3] != null) ms += m[4] && m[4].toLowerCase() === "ms" ? parseFloat(m[3]) : parseFloat(m[3]) * 1000;
  // Math.round 消除 2.1s → 2100.0000000000002 类浮点噪声
  return ms > 0 ? Math.round(ms) : undefined;
}

/**
 * 从 llama.cpp 日志行精准解析不同阶段的性能与缓存数据片段列表：
 * 单行日志可能同时包含多个指标（如完成时的 prompt eval time + eval time + total time）
 */
export function parseInferenceLogFragments(line: string): LogTimingFragment[] {
  const fragments: LogTimingFragment[] = [];

  // 剥离 ANSI 转义序列（终端彩色输出模式下避免污染正则匹配）
  line = line.replace(/\x1b\[[0-9;]*[A-Za-z]/g, "");

  // 提取 llama.cpp 任务 ID (例如 "task 3930" 或 "task: 3930" 或 "task 0")
  const taskMatch = line.match(/\btask(?:_id)?[:\s]+(\d+)\b/i);
  const taskId = taskMatch ? taskMatch[1] : undefined;

  // 0.1 Ninfer 原生请求启动感知（实测自 ninfer-serve.exe 控制台，stderr，" | " 分段）：
  // "req#12 started | openai-chat non-stream | 1 message | max output 256 | thinking low | preserve thinking"
  const ninferStartMatch = line.match(/\breq#(\d+)\s+started\b/i);
  if (ninferStartMatch) {
    fragments.push({
      type: "task_start",
      taskId: ninferStartMatch[1],
    });
    return fragments;
  }

  // 0.2 Ninfer 原生请求完成/终止感知（实测格式）：
  // "req#12 done | openai-chat | output limit | prompt 60 | output 256 | cache 0 (0.0%) | TTFT 65.5 ms | total 2.1s | prefill 937.3 tok/s | decode 123.2 tok/s | mtp accepted 176/287 (61.3%)"
  // 变体: total 可为 "620 ms"，超过 1 分钟转复合 "1m 51.9s"；排队时多出 "| queue 1m 49.7s |" 段且 TTFT 含排队；
  // cancelled / failed / rejected 终止行仅作 task_end 兜底
  const ninferDoneMatch = line.match(/\breq#(\d+)\s+done\b/i);
  const ninferEndMatch = ninferDoneMatch || line.match(/\breq#(\d+)\s+(?:cancelled|failed|rejected)\b/i);
  if (ninferEndMatch) {
    const reqId = ninferEndMatch[1];
    if (ninferDoneMatch) {
      const promptMatch = line.match(/\bprompt\s+(\d+)\b/i);
      const outputMatch = line.match(/\boutput\s+(\d+)\b/i);
      const cacheMatch = line.match(/\bcache\s+(\d+)\s*\(([^)]*)\)/i);
      // 时长字段实测格式（ninfer-serve stderr）: "TTFT 65.5 ms" / "total 2.1s" / "total 620 ms"
      // 超过 1 分钟的时长会转成复合格式 "1m 51.9s" / "11m 6.14s" —— 旧版单值正则必失配，导致墙钟回填虚高
      const durationAfter = (keyword: string): number | undefined => {
        const kw = line.match(new RegExp(`\\b${keyword}\\s+([^|]+)`, "i"));
        return kw ? parseNinferDurationMs(kw[1]) : undefined;
      };
      const ttftMs = durationAfter("TTFT");
      const totalTimeMs = durationAfter("total");
      const queueMs = durationAfter("queue");
      const prefillMatch = line.match(/\bprefill\s+([0-9.]+)\s*tok\/s/i);
      const decodeMatch = line.match(/\bdecode\s+([0-9.]+)\s*tok\/s/i);

      const promptTokens = promptMatch ? parseInt(promptMatch[1], 10) : undefined;
      const decodeTokens = outputMatch ? parseInt(outputMatch[1], 10) : undefined;
      const cachedTokens = cacheMatch ? parseInt(cacheMatch[1], 10) : 0;
      const cachePct = cacheMatch ? cacheMatch[2].match(/([0-9.]+)\s*%/) : null;
      const prefillTps = prefillMatch ? parseFloat(prefillMatch[1]) : undefined;
      const decodeTps = decodeMatch ? parseFloat(decodeMatch[1]) : undefined;
      // TTFT 含排队等待（实测 req#3: TTFT 1m49.8s = queue 1m49.7s + prefill 0.089s）；
      // 纯 prefill 计算时间 = TTFT − queue（与 NInfer 官方平台"处理时间"口径一致）
      const prefillComputeMs = ttftMs != null && queueMs != null ? Math.max(0, ttftMs - queueMs) : ttftMs;

      const cacheHitRatio = cachePct
        ? parseFloat(cachePct[1])
        : promptTokens && promptTokens > 0 ? (cachedTokens / promptTokens) * 100 : 0;
      const computedPrefill = promptTokens != null ? Math.max(0, promptTokens - cachedTokens) : undefined;
      const decodeTimeMs = totalTimeMs != null && ttftMs != null && totalTimeMs >= ttftMs
        ? Math.max(0, totalTimeMs - ttftMs)
        : decodeTokens && decodeTps && decodeTps > 0
        ? Math.round((decodeTokens / decodeTps) * 1000)
        : undefined;

      fragments.push({
        type: "cache",
        taskId: reqId,
        totalPromptTokens: promptTokens,
        cachedTokens,
        cacheHitRatio,
      });

      if (prefillTps != null || ttftMs != null || computedPrefill != null) {
        fragments.push({
          type: "prefill",
          taskId: reqId,
          tokens: computedPrefill,
          timeMs: prefillComputeMs,
          speed: prefillTps,
        });
      }

      if (ttftMs != null) {
        fragments.push({ type: "ttft", taskId: reqId, timeMs: Math.round(ttftMs) });
      }
      if (queueMs != null) {
        fragments.push({ type: "queue", taskId: reqId, timeMs: Math.round(queueMs) });
      }

      if (decodeTps != null || decodeTokens != null || decodeTimeMs != null) {
        fragments.push({
          type: "decode",
          taskId: reqId,
          tokens: decodeTokens,
          speed: decodeTps,
          timeMs: decodeTimeMs,
        });
      }

      if (totalTimeMs != null) {
        fragments.push({
          type: "total",
          taskId: reqId,
          timeMs: totalTimeMs,
          tokens: decodeTokens,
        });
      }

      // 草稿接受率（done 行实时给出 176/287 (61.3%)）；后端名随 --spec 变化
      // （mtp / dmtp / dflash / dflash2，与 ngram 混合时是 mixed speculation），放在数据片段之后，
      // 让 tracker 能优先归属到本轮正在跟踪的数据行
      const specMatch = line.match(/\b(d?mtp|dflash2?|mixed speculation)\s+accepted\s+(\d+)\s*\/\s*(\d+)\s*\(([0-9.]+)\s*%\)/i);
      if (specMatch) {
        fragments.push({
          type: "mtp",
          taskId: reqId,
          specBackend: specMatch[1].toLowerCase(),
          mtpAcceptedTokens: parseInt(specMatch[2], 10),
          mtpDraftTokens: parseInt(specMatch[3], 10),
          mtpAcceptRatio: parseFloat(specMatch[4]),
        });
      }
    }

    fragments.push({
      type: "task_end",
      taskId: reqId,
    });
    return fragments;
  }

  // 0.25 Ninfer 周期吞吐面板行（--log-stats-interval-ms，会话级 5s 窗口聚合，非单请求粒度）：
  // "throughput | 5.0s | prefill 12.0 tok/s (60 tok) | decode 50.9 tok/s (255 tok) | running 0 | batch 1.00 | host 1.1% (55.7 ms)"
  // 显式忽略：防止落入下方 generic_speed 兜底，把聚合速率误写入当前轮次
  if (/\bthroughput\s*\|/.test(line)) {
    return fragments;
  }

  // 0.26 PolyStrata 原生日志解析（[strata] 前缀）：
  // - 完成汇总: "[strata] request prompt 51200 cached 26624 output 6120 prompt_read 2450 ms total 50120 ms prefill 10031.0 tok/s decode 128.4 tok/s, drafts accepted 1950 of 2840"
  // - Prefill 进度: "[strata] reading the prompt: 12,000 of 51,200 tokens, 5 s so far"
  // - Decode 进度: "[strata] thinking: 4809 of max 130694 tokens, 129.0 tok/s, 41 s"
  if (/^\s*\[strata\]/i.test(line)) {
    // A. 单轮完成汇总行
    if (/^\s*\[strata\]\s+request\s+prompt\b/i.test(line)) {
      const promptMatch = line.match(/\bprompt\s+(\d+)\b/i);
      const cachedMatch = line.match(/\bcached\s+(\d+)\b/i);
      const outputMatch = line.match(/\boutput\s+(\d+)\b/i);
      const promptReadMatch = line.match(/\bprompt_read\s+([0-9.]+)\s*ms\b/i);
      const totalMatch = line.match(/\btotal\s+([0-9.]+)\s*ms\b/i);
      const prefillMatch = line.match(/\bprefill\s+([0-9.]+)\s*tok\/s\b/i);
      const decodeMatch = line.match(/\bdecode\s+([0-9.]+)\s*tok\/s\b/i);
      const draftsMatch = line.match(/\bdrafts\s+accepted\s+(\d+)\s+of\s+(\d+)\b/i);

      const promptTokens = promptMatch ? parseInt(promptMatch[1], 10) : undefined;
      const cachedTokens = cachedMatch ? parseInt(cachedMatch[1], 10) : 0;
      const decodeTokens = outputMatch ? parseInt(outputMatch[1], 10) : undefined;
      const promptReadMs = promptReadMatch ? Math.round(parseFloat(promptReadMatch[1])) : undefined;
      const totalTimeMs = totalMatch ? Math.round(parseFloat(totalMatch[1])) : undefined;
      const prefillTps = prefillMatch ? parseFloat(prefillMatch[1]) : undefined;
      const decodeTps = decodeMatch ? parseFloat(decodeMatch[1]) : undefined;

      const cacheHitRatio = promptTokens && promptTokens > 0 ? (cachedTokens / promptTokens) * 100 : 0;
      const computedPrefill = promptTokens != null ? Math.max(0, promptTokens - cachedTokens) : undefined;
      const decodeTimeMs = totalTimeMs != null && promptReadMs != null && totalTimeMs >= promptReadMs
        ? Math.max(0, totalTimeMs - promptReadMs)
        : decodeTokens && decodeTps && decodeTps > 0
          ? Math.round((decodeTokens / decodeTps) * 1000)
          : undefined;

      fragments.push({
        type: "cache",
        totalPromptTokens: promptTokens,
        cachedTokens,
        cacheHitRatio,
      });

      if (prefillTps != null || promptReadMs != null || computedPrefill != null) {
        fragments.push({
          type: "prefill",
          tokens: computedPrefill,
          timeMs: promptReadMs,
          speed: prefillTps,
        });
      }

      if (promptReadMs != null) {
        fragments.push({ type: "ttft", timeMs: promptReadMs });
      }

      if (decodeTps != null || decodeTokens != null || decodeTimeMs != null) {
        fragments.push({
          type: "decode",
          tokens: decodeTokens,
          speed: decodeTps,
          timeMs: decodeTimeMs,
        });
      }

      if (totalTimeMs != null) {
        fragments.push({
          type: "total",
          timeMs: totalTimeMs,
          tokens: decodeTokens,
        });
      }

      if (draftsMatch) {
        const accepted = parseInt(draftsMatch[1], 10);
        const offered = parseInt(draftsMatch[2], 10);
        if (offered > 0) {
          fragments.push({
            type: "mtp",
            // [strata] 汇总行不携带具体草稿后端名（MTP / DFlash 2 / DMTP），不写死 specBackend，交由分析页按当前运行预设展示
            mtpAcceptedTokens: accepted,
            mtpDraftTokens: offered,
            mtpAcceptRatio: Number(((accepted / offered) * 100).toFixed(1)),
          });
        }
      }

      fragments.push({ type: "task_end" });
      return fragments;
    }

    // B. 实时 Prefill 进度行：
    // - 有实际进度: "[strata] reading the prompt: 12,000 of 51,200 tokens, 5 s so far"
    // - 刚开始尚无进度(无 of): "[strata] reading the prompt: 51,200 tokens, 1 s so far"（数字是总 prompt，不可误算成已读速率）
    const strataPrefillMatch = line.match(/^\s*\[strata\]\s+reading\s+the\s+prompt:\s*([\d,]+)(?:\s+of\s+([\d,]+))?\s+tokens,\s*([0-9.]+)\s*s\b/i);
    if (strataPrefillMatch) {
      const hasProgress = Boolean(strataPrefillMatch[2]);
      const firstCount = parseInt(strataPrefillMatch[1].replace(/,/g, ""), 10);
      const totalTokens = strataPrefillMatch[2] ? parseInt(strataPrefillMatch[2].replace(/,/g, ""), 10) : firstCount;
      const elapsedSec = parseFloat(strataPrefillMatch[3]);
      if (totalTokens > 0) {
        fragments.push({
          type: "cache",
          totalPromptTokens: totalTokens,
        });
      }
      if (hasProgress) {
        const speed = elapsedSec > 0 && firstCount > 0 ? Number((firstCount / elapsedSec).toFixed(1)) : undefined;
        fragments.push({
          type: "prefill",
          tokens: firstCount,
          timeMs: elapsedSec > 0 ? Math.round(elapsedSec * 1000) : undefined,
          speed,
        });
      }
      return fragments;
    }

    // C. 实时 Decode / 思考 / 回答 / 工具调用进度行（每秒输出）
    // 覆盖全部 server.py phase：thinking / answering / writing a tool call: <tool> / tool call complete / 首字过渡态 reading the prompt
    const strataDecodeMatch = line.match(
      /^\s*\[strata\]\s+(?:thinking|answering|tool\s+call[^:]*|reading\s+the\s+prompt|writing(?:\s+a\s+tool\s+call:\s*.+?)?):\s*([\d,]+)\s+of\s+(?:max|budget)\b[^,]*,\s*([0-9.]+)\s*tok\/s/i,
    );
    if (strataDecodeMatch) {
      fragments.push({
        type: "decode_progress",
        tokens: parseInt(strataDecodeMatch[1].replace(/,/g, ""), 10),
        speed: parseFloat(strataDecodeMatch[2]),
      });
      return fragments;
    }

    // D. 请求完成前端汇总行（"[strata] done: 6120 tokens in 50 s (128.4 tok/s) (stop, cancel=False)..."）
    // 注意：正常请求结束时此行早于 echo_requests 输出的 "[strata] request prompt ..." 约 0~200ms，
    // 因此仅作非终结进度更新（不发 task_end），避免把一轮拆成两轮；若异常/取消未触发 request 行，
    // 由空闲兜底超时自动收尾归档，确保至少保留产出 token 与速率。
    const strataDoneMatch = line.match(
      /^\s*\[strata\]\s+done:\s*([\d,]+)\s+tokens\s+in\s+([0-9.]+)\s*s\s*\(([^)]*)\)/i,
    );
    if (strataDoneMatch) {
      const doneTokens = parseInt(strataDoneMatch[1].replace(/,/g, ""), 10);
      const speedMatch = strataDoneMatch[3].match(/([0-9.]+)\s*tok\/s/i);
      const speed = speedMatch ? parseFloat(speedMatch[1]) : undefined;
      if (doneTokens > 0 || speed != null) {
        fragments.push({
          type: "decode_progress",
          tokens: doneTokens > 0 ? doneTokens : undefined,
          speed,
        });
      }
      return fragments;
    }

    // E. 其他 [strata] 信息/配置行直接忽略，避免落入通用速度正则污染指标
    return fragments;
  }

  // 0.3 任务分配/启动感知（例如 "slot launch_slot_: id 0 | task 0 | processing task"）
  if (/slot\s+launch_slot_.*?processing\s+task|launch_slot_:.*?task\s+\d+/i.test(line)) {
    fragments.push({
      type: "task_start",
      taskId,
    });
  }

  // 0.5 任务完成感知（例如 "slot release_slot_: id 0 | task 0" 或 "HTTP/1.1 200 OK"）
  // 排除状态/健康/模型列表轮询的 HTTP 200 access log（如 GET /status、GET /slots），防止截断正在推理的轮次
  const isProbeHttp200 = /"(?:GET|HEAD|OPTIONS)\s+\/(?:status|slots|health|api\/health|props|stats|metrics|models|v1\/models|v1\/status)(?:\?[^"]*)?\s+HTTP\/1\.[01]"\s+200\b/i.test(line);
  if (!isProbeHttp200 && /slot\s+release_slot_|release_slot_:.*?task\s+\d+|request\s+finished|HTTP\/1\.[01]\s+200/i.test(line)) {
    fragments.push({
      type: "task_end",
      taskId,
    });
  }

  // 1. slot print_timing 生成进度/实时吞吐（llama-server 正在生成中每 ~3 秒打印一次）
  // 例如: "slot print_timing: id 0 | task 0 | n_gen = 413, tg = 45.55 t/s, tg_3s = 46.35 t/s"
  const slotGenMatch = line.match(/n_gen\s*=\s*(\d+).*?\btg\s*=\s*([0-9.]+)\s*(?:tokens?|toks?|runs?|t)?(?:\/|\s+per\s+)?(?:seconds?|secs?|s)\b/i);
  if (slotGenMatch) {
    fragments.push({
      type: "decode_progress",
      taskId,
      tokens: parseInt(slotGenMatch[1], 10),
      speed: parseFloat(slotGenMatch[2]),
    });
  }

  // 2. Prefill / Prompt Eval 吞吐与耗时
  // 格式 A (完整与自适应): "prompt eval time = 120.40 ms / 62 tokens ( 1.94 ms per token, 514.95 tokens per second)"
  // 兼容: "tokens per second" / "tokens/s" / "t/s" / "runs/s" / "ms/t" 等变体
  const promptMatch = line.match(/prompt\s+eval\s+time\s*=\s*([0-9.]+)\s*ms(?:\s*\/\s*([0-9]+)\s*(?:tokens?|runs?))?(?:\s*\(\s*([0-9.]+)\s*ms(?:\s*per\s*token|\/t)?(?:,\s*([0-9.]+)\s*(?:tokens?|toks?|runs?|t)?(?:\/|\s+per\s+)?(?:seconds?|secs?|s)?)?\))?/i);
  // 新版 llama.cpp（仅当预热超过 3 秒时打印，短请求没有这行）:
  // "prompt processing, n_tokens = 512, progress = 0.42, t = 4.20 s / 121.90 tokens per second"
  const promptProgressMatch = !promptMatch
    ? line.match(/prompt\s+processing,\s*n_tokens\s*=\s*(\d+).*?\bt\s*=\s*([0-9.]+)\s*s\s*\/\s*([0-9.]+)\s*(?:tokens?|toks?|runs?|t)?(?:\/|\s+per\s+)?(?:seconds?|secs?|s)\b/i)
    : null;
  if (promptMatch) {
    const timeMs = parseFloat(promptMatch[1]);
    const tokens = promptMatch[2] ? parseInt(promptMatch[2], 10) : undefined;
    const msPerToken = promptMatch[3] ? parseFloat(promptMatch[3]) : undefined;
    let speed = promptMatch[4] ? parseFloat(promptMatch[4]) : undefined;
    if (speed == null && tokens && timeMs > 0) {
      speed = (tokens / timeMs) * 1000;
    }
    fragments.push({
      type: "prefill",
      taskId,
      timeMs,
      tokens,
      msPerToken,
      speed,
    });
  } else if (promptProgressMatch) {
    const tokens = parseInt(promptProgressMatch[1], 10);
    const timeMs = parseFloat(promptProgressMatch[2]) * 1000;
    fragments.push({
      type: "prefill",
      taskId,
      tokens,
      timeMs,
      speed: parseFloat(promptProgressMatch[3]),
    });
  }

  // 格式 B: "slot print_timing: ... prompt_eval: n_tokens = 62, t = 120.40 ms, speed = 514.95 t/s" 或包含 n_prompt 与 t_prompt_ms
  const slotPromptMatch = line.match(/(?:n_prompt|n_tokens)\s*=\s*(\d+).*?(?:t_prompt_ms|t)\s*=\s*([0-9.]+)\s*ms.*?(?:speed|pp|tg)\s*=\s*([0-9.]+)\s*(?:tokens?|toks?|runs?|t)?(?:\/|\s+per\s+)?(?:seconds?|secs?|s)\b/i)
    || line.match(/(?:t_prompt_ms|t)\s*=\s*([0-9.]+)\s*ms.*?(?:n_prompt|n_tokens)\s*=\s*(\d+).*?(?:speed|pp|tg)\s*=\s*([0-9.]+)\s*(?:tokens?|toks?|runs?|t)?(?:\/|\s+per\s+)?(?:seconds?|secs?|s)\b/i);
  if (slotPromptMatch && !promptMatch && !promptProgressMatch) {
    const isTokensFirst = !slotPromptMatch[0].startsWith("t");
    const tokens = parseInt(isTokensFirst ? slotPromptMatch[1] : slotPromptMatch[2], 10);
    const timeMs = parseFloat(isTokensFirst ? slotPromptMatch[2] : slotPromptMatch[1]);
    fragments.push({
      type: "prefill",
      taskId,
      tokens,
      timeMs,
      speed: parseFloat(slotPromptMatch[3]),
    });
  }

  // 3. Decode / Eval 逐字生成吞吐与耗时（前缀绝不能包含 prompt）
  // 格式 A: "eval time = 2450.12 ms / 80 runs ( 30.63 ms per token, 32.65 tokens per second)" (兼容 tokens/sec, toks/sec, t/s)
  const decodeMatch = line.match(/(?<!prompt\s+)\beval\s+time\s*=\s*([0-9.]+)\s*ms(?:\s*\/\s*([0-9]+)\s*(?:tokens?|runs?))?(?:\s*\(\s*([0-9.]+)\s*ms(?:\s*per\s*token|\/t)?(?:,\s*([0-9.]+)\s*(?:tokens?|toks?|runs?|t)?(?:\/|\s+per\s+)?(?:seconds?|secs?|s)?)?\))?/i);
  if (decodeMatch) {
    const timeMs = parseFloat(decodeMatch[1]);
    const tokens = decodeMatch[2] ? parseInt(decodeMatch[2], 10) : undefined;
    const msPerToken = decodeMatch[3] ? parseFloat(decodeMatch[3]) : undefined;
    let speed = decodeMatch[4] ? parseFloat(decodeMatch[4]) : undefined;
    if (speed == null && tokens && timeMs > 0) {
      speed = (tokens / timeMs) * 1000;
    }
    fragments.push({
      type: "decode",
      taskId,
      timeMs,
      tokens,
      msPerToken,
      speed,
    });
  }

  // 4. KV Cache 命中与 Slot 缓存状态
  // 格式 A: "processing: 512 tokens (450 cached)" 或 "prompt: 512 tokens (450 cached"
  const cacheSlotMatch = line.match(/(?:processing:|prompt:?)\s*([0-9]+)\s*tokens?\s*\(\s*([0-9]+)\s*cached/i);
  if (cacheSlotMatch) {
    const total = parseInt(cacheSlotMatch[1], 10);
    const cached = parseInt(cacheSlotMatch[2], 10);
    fragments.push({
      type: "cache",
      taskId,
      totalPromptTokens: total,
      cachedTokens: cached,
      cacheHitRatio: total > 0 ? (cached / total) * 100 : 0,
    });
  }

  // 格式 B: "n_past = 450, n_prompt = 512" (n_past 是 KV 缓存复用数, n_prompt 是总提示词数)
  const slotPastMatch = line.match(/\bn_past\s*=\s*(\d+).*?\b(?:n_prompt|n_tokens)\s*=\s*(\d+)/i)
    || line.match(/\b(?:n_prompt|n_tokens)\s*=\s*(\d+).*?\bn_past\s*=\s*(\d+)/i);
  if (slotPastMatch && !cacheSlotMatch) {
    const isPastFirst = slotPastMatch[0].includes("n_past");
    const cached = parseInt(isPastFirst ? slotPastMatch[1] : slotPastMatch[2], 10);
    const total = parseInt(isPastFirst ? slotPastMatch[2] : slotPastMatch[1], 10);
    fragments.push({
      type: "cache",
      taskId,
      totalPromptTokens: total,
      cachedTokens: cached,
      cacheHitRatio: total > 0 ? (cached / total) * 100 : 0,
    });
  }

  // 格式 C: "prompt evaluated, 512 tokens, 450 tokens cached" 或 "prompt evaluated: 512 tokens, 450 cached"
  const cacheEvalMatch = line.match(/prompt\s+evaluated:?\s*([0-9]+)\s*tokens?,?\s*([0-9]+)\s*(?:tokens?\s*)?cached/i);
  if (cacheEvalMatch && !cacheSlotMatch && !slotPastMatch) {
    const total = parseInt(cacheEvalMatch[1], 10);
    const cached = parseInt(cacheEvalMatch[2], 10);
    fragments.push({
      type: "cache",
      taskId,
      totalPromptTokens: total,
      cachedTokens: cached,
      cacheHitRatio: total > 0 ? (cached / total) * 100 : 0,
    });
  }

  // 格式 D: "cached 450 tokens (87.89% cache hit)"
  const cacheHitMatch = line.match(/cached\s*([0-9]+)\s*tokens?\s*\(([0-9.]+)%\s*cache\s*hit\)/i);
  if (cacheHitMatch) {
    const cached = parseInt(cacheHitMatch[1], 10);
    const ratio = parseFloat(cacheHitMatch[2]);
    fragments.push({
      type: "cache",
      taskId,
      cachedTokens: cached,
      cacheHitRatio: ratio,
    });
  }

  // 格式 E: debug-slot "[debug] slot 0: prefix match 95% (cached 8192/8192 tokens)"
  const debugSlotMatch = line.match(/prefix\s+match\s+([0-9.]+)%\s*\(cached\s+(\d+)\/(\d+)\s+tokens\)/i);
  if (debugSlotMatch) {
    fragments.push({
      type: "cache",
      taskId,
      cacheHitRatio: parseFloat(debugSlotMatch[1]),
      cachedTokens: parseInt(debugSlotMatch[2], 10),
      totalPromptTokens: parseInt(debugSlotMatch[3], 10),
    });
  }

  // 格式 F（当前 llama.cpp 默认 INFO 日志，不依赖 --verbose）:
  // "selected slot by LCP similarity, f_sim_best = 0.873 (> 0.100 thold), f_keep = 0.910"
  // f_sim 是命中前缀占本次提示词的比例，即 KV 缓存命中率
  const lcpMatch = line.match(/selected\s+slot\s+by\s+LCP\s+similarity,\s*f_sim(?:_best)?\s*=\s*([0-9.]+)/i);
  if (lcpMatch && !debugSlotMatch) {
    const ratio = Math.min(1, Math.max(0, parseFloat(lcpMatch[1])));
    fragments.push({
      type: "cache",
      taskId,
      cacheHitRatio: ratio * 100,
    });
  }

  // 5. 总耗时
  // 格式 A: "total time = 2600.00 ms / 142 tokens" 或 "total time = 52.89 s"
  const totalMatch = line.match(/(?:^|[^\w])total\s+time\s*=\s*([0-9.]+)\s*(ms|s)(?:\s*\/\s*([0-9]+)\s*(?:tokens?|runs?))?/i);
  if (totalMatch) {
    const isSeconds = totalMatch[2].toLowerCase() === "s";
    const val = parseFloat(totalMatch[1]);
    fragments.push({
      type: "total",
      taskId,
      timeMs: isSeconds ? val * 1000 : val,
      tokens: totalMatch[3] ? parseInt(totalMatch[3], 10) : undefined,
    });
  }

  // 5.5 MTP / 投机解码接受率（llama.cpp b11877 任务结束日志）：
  // "slot release_slot_: id 0 | task 0 | draft acceptance = 0.61500 (  176 accepted /  287 generated), mean len =  2.09"
  // 仅含完整计数的行可解析；restore checkpoint 变体没有数字，直接忽略
  const draftAcceptMatch = line.match(/draft\s+acceptance\s*=\s*([0-9.]+)\s*\(\s*(\d+)\s+accepted\s*\/\s*(\d+)\s+generated\s*\)/i);
  if (draftAcceptMatch) {
    const drafted = parseInt(draftAcceptMatch[3], 10);
    if (drafted > 0) {
      fragments.push({
        type: "mtp",
        taskId,
        mtpAcceptedTokens: parseInt(draftAcceptMatch[2], 10),
        mtpDraftTokens: drafted,
        mtpAcceptRatio: parseFloat((parseFloat(draftAcceptMatch[1]) * 100).toFixed(1)),
      });
    }
  }

  // 5.6 Basalt 控制台请求摘要行：
  // "[server] s1 done  pp=96/89c 0.1s  tg=1720 119.6t/s acc=65% dl=2.9  ttft=0.1s  end=stop  hit=89.7%  pcie=39.3%"
  // "[server] live | s1 tg=21005/131072 208.6t/s | total 209t/s"
  // "[server] s1 live  tg=320 212.4t/s ..."
  if (line.includes("[server]")) {
    const basaltDone = line.match(/\[server\]\s+s(\d+)\s+done\b/i);
    const basaltLive = basaltDone
      ? null
      : (line.match(/\[server\]\s+live\s*\|\s*s(\d+)\b/i) ?? line.match(/\[server\]\s+s(\d+)\s+live\b/i));
    const matchedSlot = basaltDone ?? basaltLive;
    if (matchedSlot) {
      const slotTask = `basalt-s${matchedSlot[1]}`;
      let tgTokens = 0;
      let tgDurMs = 0;
      let ppDurMs = 0;
      let ttftMs: number | null = null;

      if (basaltDone) {
        const ppMatch = line.match(/\bpp=(\d+)(?:\/(\d+)c)?(?:\s+([0-9.]+)(ms|s))?/i);
        if (ppMatch) {
          const totalPp = parseInt(ppMatch[1], 10);
          const cachedPp = ppMatch[2] ? parseInt(ppMatch[2], 10) : 0;
          const newPp = Math.max(0, totalPp - cachedPp);
          if (totalPp > 0) {
            fragments.push({
              type: "cache",
              taskId: slotTask,
              cachedTokens: cachedPp,
              totalPromptTokens: totalPp,
              cacheHitRatio: parseFloat(((cachedPp / totalPp) * 100).toFixed(1)),
            });
          }
          if (ppMatch[3] && ppMatch[4]) {
            const durVal = parseFloat(ppMatch[3]);
            ppDurMs = ppMatch[4].toLowerCase() === "s" ? durVal * 1000 : durVal;
            if (newPp > 0 && ppDurMs > 0) {
              fragments.push({
                type: "prefill",
                taskId: slotTask,
                tokens: newPp,
                timeMs: ppDurMs,
                speed: parseFloat((newPp / (ppDurMs / 1000)).toFixed(1)),
              });
            }
          }
        }
        const ttftMatch = line.match(/\bttft=([0-9.]+)(ms|s)\b/i);
        if (ttftMatch) {
          const v = parseFloat(ttftMatch[1]);
          ttftMs = ttftMatch[2].toLowerCase() === "s" ? v * 1000 : v;
          if (ttftMs > 0) {
            fragments.push({
              type: "ttft",
              taskId: slotTask,
              timeMs: Math.round(ttftMs),
            });
          }
        }
      }

      const tgMatch = line.match(/\btg=(\d+)(?:\/\d+)?\s+([0-9.]+)\s*t\/s/i);
      if (tgMatch) {
        tgTokens = parseInt(tgMatch[1], 10);
        const speed = parseFloat(tgMatch[2]);
        tgDurMs = speed > 0 ? (tgTokens / speed) * 1000 : 0;
        fragments.push({
          type: basaltDone ? "decode" : "decode_progress",
          taskId: slotTask,
          tokens: tgTokens,
          speed,
          timeMs: tgDurMs > 0 ? Math.round(tgDurMs) : undefined,
        });
      }

      if (basaltDone) {
        const totalMs = Math.round((ttftMs ?? ppDurMs) + tgDurMs);
        if (totalMs > 0) {
          fragments.push({
            type: "total",
            taskId: slotTask,
            timeMs: totalMs,
          });
        }
        const accMatch = line.match(/\bacc=([0-9.]+)%/i);
        if (accMatch) {
          const ratio = parseFloat(accMatch[1]);
          const dlMatch = line.match(/\bdl=([0-9.]+)/i);
          const dl = dlMatch ? parseFloat(dlMatch[1]) : 0;
          let mtpAcceptedTokens: number | undefined;
          let mtpDraftTokens: number | undefined;
          if (tgTokens > 0 && dl > 1 && ratio > 0) {
            mtpAcceptedTokens = Math.max(1, Math.round((tgTokens * (dl - 1)) / dl));
            mtpDraftTokens = Math.max(mtpAcceptedTokens, Math.round(mtpAcceptedTokens / (ratio / 100)));
          }
          fragments.push({
            type: "mtp",
            taskId: slotTask,
            mtpAcceptRatio: ratio,
            mtpAcceptedTokens,
            mtpDraftTokens,
          });
        }
      }
      if (fragments.length > 0) {
        return fragments;
      }
    }
  }

  // 6. 通用 tokens/sec 或 t/s 兜底（仅在未识别出专用片段时）
  if (fragments.length === 0) {
    const genericMatch = line.match(/([0-9]+(?:\.[0-9]+)?)\s*(?:tokens?|toks?|runs?|t)(?:\/|\s+per\s+)(?:seconds?|secs?|s)\b/i)
      || line.match(/([0-9]+(?:\.[0-9]+)?)\s*t\/s\b/i);
    if (genericMatch) {
      fragments.push({
        type: "generic_speed",
        taskId,
        speed: parseFloat(genericMatch[1]),
      });
    }
  }

  return fragments;
}

export function parseInferenceLogLine(line: string): LogTimingFragment | null {
  const frags = parseInferenceLogFragments(line);
  return frags.length > 0 ? frags[0] : null;
}

/** 从 llama.cpp 日志行提取生成吞吐（如 "43.2 tokens/sec" 或 "66.42 t/s"），未匹配返回 null */
export function parseTokPerSec(line: string): number | null {
  const frags = parseInferenceLogFragments(line);
  let prefillSpeed: number | null = null;
  for (const frag of frags) {
    if (frag.type === "decode" || frag.type === "decode_progress" || frag.type === "generic_speed") {
      if (frag.speed != null) return frag.speed;
    }
    if (frag.type === "prefill" && frag.speed != null && prefillSpeed == null) {
      prefillSpeed = frag.speed;
    }
  }
  if (prefillSpeed != null) return prefillSpeed;
  const match = line.match(/([0-9]+(?:\.[0-9]+)?)\s*(?:tokens?|toks?|runs?|t)(?:\/|\s+per\s+)(?:seconds?|secs?|s)\b/i)
    || line.match(/([0-9]+(?:\.[0-9]+)?)\s*t\/s\b/i);
  return match ? Number(match[1]) : null;
}

/**
 * 推理指标聚合跟踪器：聚合单次问答中跨日志行输出的
 * Cache Hit -> Prompt Eval -> Token Eval -> Total Time，生成完整的单次推理画像与历史列表
 */
export class InferenceTracker {
  private current: Partial<InferenceMetrics> & { taskId?: string; lastUpdateAt?: number; taskStartTime?: number } = {};
  private history: InferenceMetrics[] = [];
  private maxHistory: number = 100;
  private lastCommittedTaskId: string | null = null;
  /** Ninfer /stats counters 差分基线：每次轮询刷新，用于把累计计数器换算为窗口内瞬时增量 */
  private ninferCounterBase: { at: number; decode: number | null; prefill: number | null; reused: number | null } | null = null;
  /** 当前 NInfer 引擎实例 id（--request-log-jsonl 的 server_start 事件） */
  private ninferInstanceId: string | null = null;
  /** 引擎启动时间锚点（reset 时刻）：早于它的 JSONL 记录视为旧实例残留，直接忽略 */
  private ninferLogSinceTs: number = 0;

  public hasActiveTurn(): boolean {
    return Boolean(this.current.id);
  }

  private currentHasData(): boolean {
    return (
      this.current.decodeTokens != null ||
      this.current.prefillTokens != null ||
      this.current.promptTokens != null ||
      this.current.cachedTokens != null ||
      this.current.cacheHitRatio != null ||
      this.current.decodeTps != null ||
      this.current.prefillTps != null
    );
  }

  public processLine(line: string): { updated: boolean; latest: InferenceMetrics | null; isTurnFinished: boolean } {
    const frags = parseInferenceLogFragments(line);
    if (!frags.length) return { updated: false, latest: this.getLatest(), isTurnFinished: false };

    const now = Date.now();
    let hasFinishedFrag = false;
    let latestOverride: InferenceMetrics | null = null;

    for (const frag of frags) {
      // 任务启动或 taskId 发生更迭：提交上一轮，开启新一轮
      // MTP 接受率是任务结束后的补充行，迟到的旧 taskId 不能触发轮次更迭
      if (frag.type !== "mtp" && (frag.type === "task_start" || (frag.taskId && this.current.taskId && frag.taskId !== this.current.taskId))) {
        if (frag.type === "task_start" && frag.taskId && this.current.taskId === frag.taskId) {
          // 同一请求重复的 task_start（如 /stats 轮询先建轮、随后 req#N started 日志才到达）：
          // 仅刷新心跳并沿用当前轮，避免把一次请求拆成两轮
          this.current.lastUpdateAt = now;
        } else {
          if (this.current.decodeTokens || this.current.prefillTokens || this.current.decodeTps || this.current.prefillTps) {
            this.commitCurrent();
          }
          this.current = {
            id: `inf-${now}-${Math.random().toString(36).slice(2, 6)}`,
            timestamp: now,
            taskId: frag.taskId,
            lastUpdateAt: now,
            taskStartTime: now,
            instanceId: this.ninferInstanceId ?? undefined,
          };
        }
      }

      // MTP 接受率只有引擎在任务收尾时给出（llama.cpp release 行 / NInfer done 行）：
      // 归属到正在跟踪且 taskId 匹配的轮次；否则回填最近一条同 taskId 的历史轮，
      // 绝不因迟到的补充行新开或提交轮次
      if (frag.type === "mtp") {
        const fields: Partial<InferenceMetrics> = {
          mtpAcceptedTokens: frag.mtpAcceptedTokens ?? null,
          mtpDraftTokens: frag.mtpDraftTokens ?? null,
          mtpAcceptRatio: frag.mtpAcceptRatio ?? null,
          ...(frag.specBackend ? { specBackend: frag.specBackend } : {}),
        };
        const currentHasData = this.currentHasData();
        const currentMatches =
          currentHasData && (frag.taskId == null || this.current.taskId == null || frag.taskId === this.current.taskId);
        if (currentMatches) {
          Object.assign(this.current, fields);
          this.current.lastUpdateAt = now;
        } else {
          const idx = frag.taskId != null ? this.history.findIndex((item) => item.taskId === frag.taskId) : -1;
          if (idx >= 0) {
            this.history[idx] = { ...this.history[idx], ...fields };
            latestOverride = this.history[idx];
          }
        }
        continue;
      }

      // task_end 只是收尾信号：没有活跃轮次时不能凭空创建空轮次（否则永远停在「推理中」）
      if (!this.current.id && frag.type !== "task_end") {
        this.current.id = `inf-${now}-${Math.random().toString(36).slice(2, 6)}`;
        this.current.timestamp = now;
        if (frag.taskId) this.current.taskId = frag.taskId;
        if (frag.type === "task_start") this.current.taskStartTime = now;
      } else if (this.current.id && frag.taskId && !this.current.taskId) {
        this.current.taskId = frag.taskId;
      }

      this.current.lastUpdateAt = now;

      if (frag.type === "cache") {
        if (frag.cachedTokens != null) this.current.cachedTokens = frag.cachedTokens;
        if (frag.totalPromptTokens != null) this.current.promptTokens = frag.totalPromptTokens;
        if (frag.cacheHitRatio != null) this.current.cacheHitRatio = frag.cacheHitRatio;
      } else if (frag.type === "prefill") {
        if (frag.tokens != null) this.current.prefillTokens = frag.tokens;
        if (frag.timeMs != null) this.current.prefillTimeMs = frag.timeMs;
        if (frag.speed != null) this.current.prefillTps = frag.speed;
        if (frag.timeMs != null) this.current.ttftMs = frag.timeMs;
        if (this.current.promptTokens == null && frag.tokens != null) {
          this.current.promptTokens = (this.current.cachedTokens || 0) + frag.tokens;
        }
      } else if (frag.type === "decode" || frag.type === "decode_progress") {
        if (frag.tokens != null) this.current.decodeTokens = frag.tokens;
        if (frag.speed != null) this.current.decodeTps = frag.speed;
        if (frag.timeMs != null) {
          this.current.decodeTimeMs = frag.timeMs;
        } else if (frag.tokens != null && frag.speed != null && frag.speed > 0) {
          this.current.decodeTimeMs = Math.round((frag.tokens / frag.speed) * 1000);
        }
        if (this.current.decodeStartAt == null && this.current.decodeTokens != null && this.current.decodeTokens > 0) {
          const rate = this.current.decodeTps;
          this.current.decodeStartAt =
            rate != null && rate > 0
              ? Math.round(now - (this.current.decodeTokens / rate) * 1000)
              : now;
        }
        // 如果是从任务启动到第一次收到生成心跳，计算实际首字延迟（TTFT）与预热耗时
        if (this.current.taskStartTime && this.current.ttftMs == null) {
          const elapsed = Math.max(1, now - this.current.taskStartTime);
          this.current.ttftMs = elapsed;
          if (this.current.prefillTimeMs == null) {
            this.current.prefillTimeMs = elapsed;
          }
          if (this.current.promptTokens && this.current.prefillTps == null) {
            this.current.prefillTps = parseFloat(((this.current.promptTokens / (elapsed / 1000))).toFixed(1));
          }
        }
      } else if (frag.type === "total") {
        if (frag.timeMs != null) this.current.totalTimeMs = frag.timeMs;
        if (frag.tokens != null && this.current.decodeTokens == null) {
          this.current.decodeTokens = frag.tokens;
        }
      } else if (frag.type === "ttft") {
        // NInfer done 行的权威 TTFT（含排队等待）；覆盖 prefill 片段兜底设置的近似值
        if (frag.timeMs != null) this.current.ttftMs = frag.timeMs;
      } else if (frag.type === "queue") {
        if (frag.timeMs != null) this.current.queueMs = frag.timeMs;
      } else if (frag.type === "generic_speed") {
        if (this.current.decodeTps == null && frag.speed != null) {
          this.current.decodeTps = frag.speed;
        }
      }

      if (frag.type === "decode" || frag.type === "total" || frag.type === "task_end") {
        hasFinishedFrag = true;
      }
    }

    // 明确收到正式结束日志（eval time、total time 或 release_slot / 200 OK），且有数据时，立即归档本轮
    if (hasFinishedFrag && (this.current.decodeTokens || this.current.prefillTokens || this.current.promptTokens || this.current.decodeTps)) {
      const taskStart = this.current.taskStartTime || this.current.timestamp || now;
      const elapsed = Math.max(1, now - taskStart);
      if (this.current.totalTimeMs == null) {
        this.current.totalTimeMs = elapsed;
      }
      if (this.current.decodeTokens && this.current.decodeTps == null && (elapsed >= 200 || this.current.decodeTokens <= 2)) {
        const decodeElapsed = Math.max(1, elapsed - (this.current.prefillTimeMs || 0));
        const calculated = parseFloat(((this.current.decodeTokens / (decodeElapsed / 1000))).toFixed(1));
        if (calculated <= 3000) {
          this.current.decodeTps = calculated;
        }
      }
      const finished = this.commitCurrent();
      return { updated: true, latest: finished || this.getLatest(), isTurnFinished: true };
    }

    if (latestOverride) {
      return { updated: true, latest: latestOverride, isTurnFinished: false };
    }

    // 实时更新当前快照
    const snapshot = this.buildMetricsSnapshot();
    return { updated: true, latest: snapshot, isTurnFinished: false };
  }

  /**
   * 从 llama-server 原生 /slots 端点注入真实底层状态（跨越终端日志缺失限制）
   */
  public updateFromSlot(data: {
    taskId?: string | number;
    promptTokens?: number;
    cachedTokens?: number;
    cacheHitRatio?: number;
    decodeTokens?: number;
    prefillTps?: number;
    prefillTimeMs?: number;
    decodeTps?: number;
    isProcessing?: boolean;
  }): { updated: boolean; latest: InferenceMetrics | null; isTurnFinished?: boolean } {
    const now = Date.now();
    const strTaskId = data.taskId != null ? String(data.taskId) : undefined;

    // 1. 如果当前没有处于处理中状态（isProcessing === false）：
    if (!data.isProcessing) {
      // 场景 A：当前并没有正在进行的活跃轮次，或者该任务已经归档过了 -> 直接忽略，杜绝死循环生成幽灵轮次！
      if (!this.current.id || (strTaskId && strTaskId === this.lastCommittedTaskId)) {
        return { updated: false, latest: this.getLatest() };
      }

      // 场景 B：之前确实在跟踪该轮次（this.current.id 存在），收到 isProcessing === false 意味着刚刚结束
      if (this.current.id && (this.current.decodeTokens || this.current.promptTokens || this.current.decodeTps || this.current.prefillTps)) {
        const taskStart = this.current.taskStartTime || this.current.timestamp || now;
        const elapsed = Math.max(1, now - taskStart);
        if (this.current.totalTimeMs == null) {
          this.current.totalTimeMs = elapsed;
        }
        if (this.current.decodeTokens && this.current.decodeTps == null && (elapsed >= 200 || this.current.decodeTokens <= 2)) {
          const decodeElapsed = Math.max(1, elapsed - (this.current.prefillTimeMs || 0));
          const calculated = parseFloat(((this.current.decodeTokens / (decodeElapsed / 1000))).toFixed(1));
          if (calculated <= 3000) {
            this.current.decodeTps = calculated;
          }
        }
        const finished = this.commitCurrent();
        return { updated: true, latest: finished || this.getLatest(), isTurnFinished: true };
      }

      return { updated: false, latest: this.getLatest() };
    }

    // 2. 当前处于活跃推理状态（isProcessing === true）：
    // 若 taskId 发生了更迭，先归档上一轮
    if (strTaskId && this.current.taskId && strTaskId !== this.current.taskId) {
      if (this.current.decodeTokens || this.current.prefillTokens || this.current.decodeTps || this.current.prefillTps || this.current.promptTokens) {
        this.commitCurrent();
      }
      this.current = {
        id: `inf-${now}-${Math.random().toString(36).slice(2, 6)}`,
        timestamp: now,
        taskId: strTaskId,
        lastUpdateAt: now,
        taskStartTime: now,
        instanceId: this.ninferInstanceId ?? undefined,
      };
    }

    // 开启新一轮跟踪
    if (!this.current.id) {
      this.current.id = `inf-${now}-${Math.random().toString(36).slice(2, 6)}`;
      this.current.timestamp = now;
      this.current.taskStartTime = now;
      if (strTaskId) this.current.taskId = strTaskId;
    }

    let changed = false;

    if (data.promptTokens != null && data.promptTokens > 0 && this.current.promptTokens !== data.promptTokens) {
      this.current.promptTokens = data.promptTokens;
      changed = true;
    }
    if (data.cachedTokens != null && this.current.cachedTokens !== data.cachedTokens) {
      this.current.cachedTokens = data.cachedTokens;
      changed = true;
    }
    if (data.cacheHitRatio != null && this.current.cacheHitRatio !== data.cacheHitRatio) {
      this.current.cacheHitRatio = data.cacheHitRatio;
      changed = true;
    }
    if (data.decodeTokens != null && data.decodeTokens > 0 && (this.current.decodeTokens == null || data.decodeTokens > this.current.decodeTokens)) {
      this.current.decodeTokens = data.decodeTokens;
      // llama.cpp 只给当前任务的 predicted_n：按速率反推 Decode 起点，供生成中本轮均值使用
      if (this.current.decodeStartAt == null) {
        const rate = data.decodeTps != null && data.decodeTps > 0 ? data.decodeTps : this.current.decodeTps;
        if (rate != null && rate > 0) {
          this.current.decodeStartAt = Math.round(now - (data.decodeTokens / rate) * 1000);
        }
      }
      changed = true;
    }
    // 预热指标以 /slots 为准：短提示词不会打印 prompt processing 行，只有端点有完整数值
    if (data.prefillTps != null && data.prefillTps > 0 && this.current.prefillTps !== data.prefillTps) {
      this.current.prefillTps = data.prefillTps;
      changed = true;
    }
    if (data.prefillTimeMs != null && data.prefillTimeMs > 0 && this.current.prefillTimeMs !== data.prefillTimeMs) {
      this.current.prefillTimeMs = data.prefillTimeMs;
      changed = true;
    }
    if (data.decodeTps != null && data.decodeTps > 0 && this.current.decodeTps !== data.decodeTps) {
      this.current.decodeTps = data.decodeTps;
      changed = true;
    }

    // 智能补全预热速率：已有提示词 Token 数量，且有测量出的预热延迟
    if (this.current.promptTokens && this.current.prefillTimeMs && this.current.prefillTps == null && this.current.prefillTimeMs > 0) {
      this.current.prefillTps = parseFloat(((this.current.promptTokens / (this.current.prefillTimeMs / 1000))).toFixed(1));
      changed = true;
    }

    if (!changed) {
      return { updated: false, latest: this.getLatest() };
    }

    this.current.lastUpdateAt = now;
    const snapshot = this.buildMetricsSnapshot();
    return { updated: true, latest: snapshot, isTurnFinished: false };
  }

  /**
   * 从 Ninfer 原生 /stats 与 /slots 端点同步实时指标
   * 注意（实测结论）：/stats 的 throughput_tokens_per_second 是自引擎启动以来的累计平均值，
   * 并非当前瞬时速率，直接写入轮次会把"历史平均"误当"本轮速率"造成数据失真；
   * 这里改用 counters（committed_decode_tokens / computed_prefill_tokens / reused_prompt_tokens）
   * 的轮询差分计算窗口内真实速率与增量，单请求的最终精确值仍以 done 日志行为准。
   */
  public updateFromNinfer(data: {
    stats?: any;
    slots?: any;
  }): { updated: boolean; latest: InferenceMetrics | null; isTurnFinished?: boolean } {
    const stats = data.stats;
    const slots = data.slots;
    const now = Date.now();

    const isSlotProcessing = Array.isArray(slots) && slots.some((s: any) => s.is_processing);
    const reqs = stats?.requests;
    const isProcessing = Boolean(isSlotProcessing || (reqs && (reqs.running > 0 || reqs.prefilling > 0 || reqs.decode_ready > 0)));

    // 计数器差分基线：无论忙闲每次轮询都刷新，保证差分窗口不跨越请求边界混入上一请求数据
    const counters = stats?.counters;
    const cDecode = typeof counters?.committed_decode_tokens === "number" ? counters.committed_decode_tokens : null;
    const cPrefill = typeof counters?.computed_prefill_tokens === "number" ? counters.computed_prefill_tokens : null;
    const cReused = typeof counters?.reused_prompt_tokens === "number" ? counters.reused_prompt_tokens : null;
    const prevBase = this.ninferCounterBase;
    this.ninferCounterBase = { at: now, decode: cDecode, prefill: cPrefill, reused: cReused };

    if (!isProcessing) {
      if (!this.current.id) {
        return { updated: false, latest: this.getLatest() };
      }
      if (this.current.decodeTokens || this.current.promptTokens || this.current.prefillTokens || this.current.cachedTokens || this.current.decodeTps || this.current.prefillTps) {
        const taskStart = this.current.taskStartTime || this.current.timestamp || now;
        const elapsed = Math.max(1, now - taskStart);
        if (this.current.totalTimeMs == null) {
          this.current.totalTimeMs = elapsed;
        }
        const finished = this.commitCurrent();
        return { updated: true, latest: finished || this.getLatest(), isTurnFinished: true };
      }
      // 空轮清理：done 日志行已归档、轮询又短暂探到处理态落回时遗留的无数据轮，直接清空避免幻影活跃轮
      this.current = {};
      return { updated: false, latest: this.getLatest() };
    }

    if (!this.current.id) {
      // 兜底开轮：日志路径错过 req#N started 行时（如日志级别关闭）由轮询建轮；
      // 不设 taskId，随后到达的 req#N started 会以更迭语义自然接管空轮
      this.current.id = `inf-${now}-${Math.random().toString(36).slice(2, 6)}`;
      this.current.timestamp = now;
      this.current.taskStartTime = now;
      this.current.instanceId = this.ninferInstanceId ?? undefined;
    }

    // 处理期间持续刷新心跳：即使计数器短暂无增量（长 prefill、排队等），
    // 也不会被 App 层的 checkIdleTimeout 当作停更而把一次生成误切成多轮
    this.current.lastUpdateAt = now;

    let changed = false;
    if (prevBase) {
      const dtSec = Math.max(0.05, (now - prevBase.at) / 1000);
      const dDecode = cDecode != null && prevBase.decode != null ? cDecode - prevBase.decode : 0;
      const dPrefill = cPrefill != null && prevBase.prefill != null ? cPrefill - prevBase.prefill : 0;
      const dReused = cReused != null && prevBase.reused != null ? cReused - prevBase.reused : 0;
      if (dDecode > 0) {
        this.current.decodeTokens = (this.current.decodeTokens || 0) + dDecode;
        // Decode 起点取上一个采样时刻：增量实际产生于 (prevBase.at, now] 窗口内
        if (this.current.decodeStartAt == null) this.current.decodeStartAt = prevBase.at;
        const tps = dDecode / dtSec;
        if (tps > 0 && tps <= 5000) {
          this.current.decodeTps = parseFloat(tps.toFixed(1));
        }
        changed = true;
      }
      if (dPrefill > 0) {
        this.current.prefillTokens = (this.current.prefillTokens || 0) + dPrefill;
        changed = true;
      }
      if (dReused > 0) {
        this.current.cachedTokens = (this.current.cachedTokens || 0) + dReused;
        changed = true;
      }
    }

    if (!changed) {
      return { updated: false, latest: this.getLatest() };
    }

    const snapshot = this.buildMetricsSnapshot();
    return { updated: true, latest: snapshot, isTurnFinished: false };
  }

  /**
   * NInfer 原生 --request-log-jsonl 结构化记录合并（与 NInfer 官方监测平台同数据源）。
   * request_done 事件携带全精度 timings / tokens / queue 指标，作为权威值覆盖 stderr 文本解析结果；
   * server_start 事件用于锁定当前引擎实例 id（stderr 轮次据此打戳，引擎重启后互不串扰）。
   */
  public applyNinferRequestLog(records: unknown[]): { updated: boolean; latest: InferenceMetrics | null } {
    let updated = false;
    let latest: InferenceMetrics | null = null;
    const num = (v: unknown): number | null => (typeof v === "number" && isFinite(v) ? v : null);
    for (const rec of records) {
      if (!rec || typeof rec !== "object") continue;
      const r = rec as Record<string, any>;
      const instanceId = typeof r.server_instance_id === "string" ? r.server_instance_id : undefined;
      const ts = typeof r.timestamp_unix_ms === "number" ? r.timestamp_unix_ms : 0;
      if (r.event === "server_start") {
        if (instanceId) this.ninferInstanceId = instanceId;
        continue;
      }
      if (r.event !== "request_done") continue; // request_start / throughput 记录暂不消费
      // 轮转重读时旧实例残留记录直接忽略（允许 2s 时钟容差）
      if (this.ninferLogSinceTs && ts && ts < this.ninferLogSinceTs - 2000) continue;
      const req = r.request || {};
      const res = r.result || {};
      const t = r.timings_seconds || {};
      const et = r.engine_timing || {};
      const taskId = req.request_id != null ? String(req.request_id) : undefined;
      if (!taskId) continue;
      const ttftMs = num(t.ttft);
      const totalMs = num(t.total);
      const queueMs = num(et.queue_wait_seconds);
      const decodeMs = num(t.decode);
      const prefillMs = num(t.prefill);
      const promptTokens = num(res.prompt_tokens);
      const cachedTokens = num(res.prefix_cache_hit_tokens) ?? 0;
      const decodeTokens = num(res.completion_tokens);
      const thinkingTokens = num(res.model_thinking_tokens);
      const computedPrefill = num(res.computed_prefill_tokens)
        ?? (promptTokens != null ? Math.max(0, promptTokens - cachedTokens) : null);
      // MTP 投机统计：request_done.speculative（NInfer 官方监测平台同源）
      const spec = r.speculative && typeof r.speculative === "object" ? (r.speculative as Record<string, unknown>) : null;
      const specAccepted = num(spec?.accepted_tokens);
      const specDrafted = num(spec?.drafted_tokens);
      // backend 随 --spec 变化（mtp / dflash / dflash2），none 表示本轮没有模型草稿
      const hasSpec = typeof spec?.backend === "string" && spec.backend !== "none" && specDrafted != null && specDrafted > 0;
      const exact: Partial<InferenceMetrics> = {
        taskId,
        instanceId: instanceId ?? null,
        promptTokens,
        cachedTokens,
        cacheHitRatio: promptTokens != null && promptTokens > 0 ? parseFloat(((cachedTokens / promptTokens) * 100).toFixed(1)) : null,
        prefillTokens: computedPrefill,
        prefillTimeMs: prefillMs != null ? Math.round(prefillMs * 1000) : null,
        prefillTps: prefillMs != null && prefillMs > 0 && computedPrefill != null ? parseFloat((computedPrefill / prefillMs).toFixed(1)) : null,
        ttftMs: ttftMs != null ? Math.round(ttftMs * 1000) : null,
        queueMs: queueMs != null ? Math.round(queueMs * 1000) : null,
        decodeTokens,
        thinkingTokens,
        decodeTimeMs: decodeMs != null ? Math.round(decodeMs * 1000) : null,
        decodeTps: decodeMs != null && decodeMs > 0 && decodeTokens != null ? parseFloat((decodeTokens / decodeMs).toFixed(1)) : null,
        totalTimeMs: totalMs != null ? Math.round(totalMs * 1000) : null,
        mtpAcceptedTokens: hasSpec ? specAccepted : null,
        mtpDraftTokens: hasSpec ? specDrafted : null,
        mtpAcceptRatio: hasSpec && specAccepted != null ? parseFloat(((specAccepted / (specDrafted as number)) * 100).toFixed(1)) : null,
        specBackend: hasSpec ? String(spec?.backend).toLowerCase() : null,
      };

      // 1) 活跃轮次同实例同 taskId（或轮询兜底开的无 taskId 轮，开始时间早于本 done 记录）：
      //    就地覆盖为权威值后立即归档（done 已落地），避免随后兜底归档出重复轮次
      const currentMatches =
        this.current.taskId === taskId && (this.current.instanceId == null || this.current.instanceId === instanceId)
        || (this.current.taskId == null && this.current.taskStartTime != null && ts > 0 && this.current.taskStartTime <= ts);
      if (currentMatches) {
        this.current = { ...this.current, ...exact, timestamp: this.current.timestamp };
        const finished = this.commitCurrent();
        if (finished) {
          updated = true;
          latest = finished;
        }
        continue;
      }
      // 2) 已归档轮次（stderr 先建）：权威覆盖，保留原 id/timestamp（React key 稳定）
      const idx = this.history.findIndex((h) => h.taskId === taskId && (h.instanceId == null || h.instanceId === instanceId));
      if (idx >= 0) {
        const prev = this.history[idx];
        this.history[idx] = { ...prev, ...exact, timestamp: prev.timestamp, instanceId: prev.instanceId ?? exact.instanceId ?? null };
        updated = true;
        latest = this.history[idx];
        continue;
      }
      // 3) stderr 完全没跟上的请求（日志级别关闭 / 中途接管）：补录为已完成轮次
      const added: InferenceMetrics = {
        id: `inf-jsonl-${instanceId ?? "x"}-${taskId}`,
        timestamp: ts || Date.now(),
        ...exact,
      } as InferenceMetrics;
      this.history = [added, ...this.history].slice(0, this.maxHistory);
      updated = true;
      latest = added;
    }
    return { updated, latest };
  }

  /**
   * 空闲超时保底检查：若超过指定毫秒数（默认 3 秒）未收到任何 Token 增量，自动归档结算当前未完成轮次
   */
  public checkIdleTimeout(maxIdleMs: number = 3000): { updated: boolean; latest: InferenceMetrics | null } {
    if (!this.current.id || (!this.current.decodeTokens && !this.current.promptTokens && !this.current.decodeTps)) {
      return { updated: false, latest: this.getLatest() };
    }
    const now = Date.now();
    const last = this.current.lastUpdateAt || this.current.timestamp || now;
    if (now - last >= maxIdleMs) {
      const taskStart = this.current.taskStartTime || this.current.timestamp || now;
      const elapsed = Math.max(1, last - taskStart);
      if (this.current.totalTimeMs == null) {
        this.current.totalTimeMs = elapsed;
      }
      if (this.current.decodeTokens && this.current.decodeTps == null && (elapsed >= 200 || this.current.decodeTokens <= 2)) {
        const decodeElapsed = Math.max(1, elapsed - (this.current.prefillTimeMs || 0));
        const calculated = parseFloat(((this.current.decodeTokens / (decodeElapsed / 1000))).toFixed(1));
        if (calculated <= 3000) {
          this.current.decodeTps = calculated;
        }
      }
      const finished = this.commitCurrent();
      return { updated: true, latest: finished || this.getLatest() };
    }
    return { updated: false, latest: this.getLatest() };
  }

  /**
   * 显式提交归档当前活跃轮次
   */
  public commitActiveTurn(): { updated: boolean; latest: InferenceMetrics | null } {
    if (this.current.decodeTokens || this.current.promptTokens || this.current.decodeTps || this.current.prefillTps) {
      const now = Date.now();
      const taskStart = this.current.taskStartTime || this.current.timestamp || now;
      const elapsed = Math.max(1, now - taskStart);
      if (this.current.totalTimeMs == null) {
        this.current.totalTimeMs = elapsed;
      }
      const finished = this.commitCurrent();
      return { updated: true, latest: finished || this.getLatest() };
    }
    return { updated: false, latest: this.getLatest() };
  }

  private buildMetricsSnapshot(): InferenceMetrics {
    const promptCount = this.current.promptTokens ?? this.current.prefillTokens ?? null;
    const cachedCount = this.current.cachedTokens ?? null;
    let ratio = this.current.cacheHitRatio;
    if (ratio == null && cachedCount != null && promptCount && promptCount > 0) {
      ratio = (cachedCount / promptCount) * 100;
    }

    return {
      id: this.current.id || `inf-${Date.now()}`,
      timestamp: this.current.timestamp || Date.now(),
      // 快照新鲜度：长生成中 timestamp 不变，只有 lastUpdateAt 持续推进
      updatedAt: this.current.lastUpdateAt ?? this.current.timestamp ?? Date.now(),
      taskId: this.current.taskId,
      instanceId: this.current.instanceId ?? null,
      decodeTps: this.current.decodeTps ?? null,
      decodeTokens: this.current.decodeTokens ?? null,
      decodeStartAt: this.current.decodeStartAt ?? null,
      decodeTimeMs: this.current.decodeTimeMs ?? null,
      prefillTps: this.current.prefillTps ?? null,
      prefillTokens: this.current.prefillTokens ?? null,
      prefillTimeMs: this.current.prefillTimeMs ?? null,
      cachedTokens: cachedCount,
      promptTokens: promptCount,
      cacheHitRatio: ratio != null ? parseFloat(ratio.toFixed(1)) : null,
      ttftMs: this.current.ttftMs ?? this.current.prefillTimeMs ?? null,
      queueMs: this.current.queueMs ?? null,
      thinkingTokens: this.current.thinkingTokens ?? null,
      mtpAcceptedTokens: this.current.mtpAcceptedTokens ?? null,
      mtpDraftTokens: this.current.mtpDraftTokens ?? null,
      mtpAcceptRatio: this.current.mtpAcceptRatio ?? null,
      specBackend: this.current.specBackend ?? null,
      totalTimeMs: this.current.totalTimeMs ?? (
        (this.current.prefillTimeMs || 0) + (this.current.decodeTimeMs || 0) || null
      ),
    };
  }

  private commitCurrent(): InferenceMetrics | null {
    if (this.current.taskId) {
      this.lastCommittedTaskId = this.current.taskId;
    }
    // 只有当至少有一个实际有效数据时才进入历史记录，杜绝全 null 的空轮次
    if (!this.current.decodeTokens && !this.current.prefillTokens && !this.current.decodeTps && !this.current.prefillTps && this.current.cacheHitRatio == null) {
      this.current = {};
      return null;
    }

    const complete = this.buildMetricsSnapshot();
    this.history = [complete, ...this.history.filter((item) => item.id !== complete.id)].slice(0, this.maxHistory);
    this.current = {};
    return complete;
  }

  public getLatest(): InferenceMetrics | null {
    if (this.current.decodeTps || this.current.decodeTokens || this.current.prefillTps || this.current.prefillTokens || this.current.promptTokens || this.current.cacheHitRatio != null || this.current.cachedTokens) {
      return this.buildMetricsSnapshot();
    }
    return this.history[0] || null;
  }

  public getHistory(): InferenceMetrics[] {
    return [...this.history];
  }

  public reset(): void {
    this.current = {};
    this.history = [];
    this.lastCommittedTaskId = null;
    this.ninferCounterBase = null;
    this.ninferInstanceId = null;
    this.ninferLogSinceTs = Date.now();
  }
}

export interface RealtimeThroughputInput {
  /** 本次采样时刻（毫秒时间戳） */
  now: number;
  /** 引擎当前是否有请求在处理（空闲时输出 0 并重置差分基线） */
  active: boolean;
  /** 累计解码 token 数（NInfer /stats 计数器或 llama /slots 当前任务 predicted_n） */
  decodeTokens: number | null;
  /** 累计预热 token 数（NInfer /stats 计数器或 llama /slots 当前任务 prompt_n） */
  prefillTokens: number | null;
  /** llama.cpp 任务标识：任务切换时重置差分，避免跨任务串数 */
  taskKey?: string | null;
  /** 端点给出的 Prefill 速率（llama /slots.timings.prompt_per_second），用于不足 1 秒的快速预热 */
  prefillRateHint?: number | null;
}

/**
 * 每秒实时吞吐采样器：对引擎累计计数器做差分得到 1 秒粒度的真实速率。
 * NInfer 用 /stats.counters（跨请求累计，无需任务键），llama.cpp 用 /slots 的任务级
 * predicted_n / prompt_n（换任务时基线重置），兼容 ninfer_kvmem 与 llama-kvmem 分支。
 */
export interface LlamaSlotSample {
  active: boolean;
  decodeTokens: number | null;
  prefillTokens: number | null;
  taskKey: string | null;
  prefillRateHint: number | null;
}

/**
 * 从 llama.cpp /slots 提取实时计数。
 * 新版 llama.cpp（b11877 起）的 n_prompt_tokens 是上下文总长度：每生成一个 token 都会 push 进 slot.prompt.tokens，
 * 拿它做差分会让 Prefill 曲线跟着 Decode 走；必须使用 n_prompt_tokens_processed（仅本轮实际计算的提示词）。
 */
export function extractLlamaSlotSample(data: unknown): LlamaSlotSample {
  const list = Array.isArray(data)
    ? data
    : data && typeof data === "object" && Array.isArray((data as any).value)
      ? (data as any).value
      : [];
  const busy = list.filter((slot: any) => slot?.is_processing);
  if (!busy.length) {
    return { active: false, decodeTokens: null, prefillTokens: null, taskKey: null, prefillRateHint: null };
  }
  const timingsOf = (slot: any) => (slot?.timings && typeof slot.timings === "object" ? slot.timings : null);
  const num = (value: unknown) => (typeof value === "number" && Number.isFinite(value) ? value : 0);
  let decodeTokens = 0;
  let prefillTokens = 0;
  for (const slot of busy) {
    const timings = timingsOf(slot);
    decodeTokens += num(timings?.predicted_n ?? slot?.next_token?.[0]?.n_decoded ?? slot?.n_decoded ?? slot?.predicted_n ?? slot?.generated);
    prefillTokens += num(slot?.n_prompt_tokens_processed ?? timings?.prompt_n ?? slot?.prompt_n ?? slot?.prefill_done);
  }
  const firstBusy = busy[0];
  const basaltPrefillHint =
    busy.length === 1 && typeof firstBusy?.prefill_done === "number" && typeof firstBusy?.prompt_ms === "number" && firstBusy.prompt_ms > 0
      ? Math.max(0, firstBusy.prefill_done - num(firstBusy.reused)) / (firstBusy.prompt_ms / 1000)
      : null;
  const rateHint = busy.length === 1
    ? (timingsOf(firstBusy)?.prompt_per_second ?? firstBusy?.prompt_per_second ?? basaltPrefillHint)
    : null;
  return {
    active: true,
    decodeTokens,
    prefillTokens,
    taskKey: busy.map((slot: any) => String(slot?.id_task ?? slot?.started ?? "")).join(","),
    prefillRateHint: typeof rateHint === "number" && Number.isFinite(rateHint) && rateHint > 0 ? rateHint : null,
  };
}

/**
 * 从 PolyStrata（原版与 KVMem）的 /metrics（及旧版 /status 降级）提取实时累计计数器。
 * - /metrics.totals 在请求结束后累加 output_tokens / (prompt_tokens - reused)，
 *   进行中再叠加 live.generated 与 live.prompt_read（或进入 generating 后的新增 prompt），
 *   构造跨越「预热 → 生成 → 空闲」全局单调递增计数器，使 1s 实时 Prefill / Decode 曲线
 *   在长预热、首秒、收尾及 <2s 短请求下都能完整采样，不再恒为 0。
 */
export function extractPolystrataMetricsSample(
  metrics: unknown,
  fallbackStatus?: unknown,
): Omit<RealtimeThroughputInput, "now"> {
  const num = (value: unknown): number => (typeof value === "number" && Number.isFinite(value) ? value : 0);
  const optNum = (value: unknown): number | null => (typeof value === "number" && Number.isFinite(value) ? value : null);

  const m = metrics && typeof metrics === "object" ? (metrics as Record<string, any>) : null;
  const live = m?.live && typeof m.live === "object" ? (m.live as Record<string, any>) : null;
  const totals = m?.totals && typeof m.totals === "object" ? (m.totals as Record<string, any>) : null;

  if (live && totals) {
    const state = typeof live.state === "string" ? live.state.toLowerCase() : "";
    const slots = Array.isArray(live.slots) ? (live.slots as Array<Record<string, any>>) : null;
    const busySlots = slots ? slots.filter((s) => s && s.state && s.state !== "idle") : null;
    const active = Boolean(
      state === "reading"
      || state === "generating"
      || (typeof live.running === "number" && live.running > 0)
      || (busySlots && busySlots.length > 0),
    );

    const baseDecode = optNum(totals.output_tokens);
    const totalPrompt = optNum(totals.prompt_tokens);
    const basePrefill = totalPrompt != null ? Math.max(0, totalPrompt - num(totals.reused)) : null;

    let liveDecode = 0;
    let livePrefill = 0;
    if (active) {
      if (busySlots && busySlots.length > 0) {
        for (const slot of busySlots) {
          liveDecode += num(slot.generated);
          if (slot.state === "reading") {
            livePrefill += num(slot.prompt_read);
          } else {
            livePrefill += num(slot.prompt_tokens);
          }
        }
      } else {
        liveDecode = num(live.generated);
        const reused = num(live.reused);
        if (state === "reading") {
          // reading 阶段 live.prompt_read 为 null 表示尚未收到首块进度，必须记 0 避免把总长误当已读
          const read = optNum(live.prompt_read);
          livePrefill = read != null ? Math.max(0, read - reused) : 0;
        } else {
          // generating 阶段 prompt 已读完（live.prompt_read 会被置为 null），以本轮新增 prompt 计数
          const promptTok = optNum(live.prompt_tokens);
          livePrefill = promptTok != null ? Math.max(0, promptTok - reused) : 0;
        }
      }
    }

    // 短 Prefill（<1s）在首个 generating 采样点一次性跳变：用引擎本轮实测 prefill_tok_s_mean 避免摊平到 1s 被低估；
    // 长 Prefill（reading 阶段）走逐秒 Δtokens/Δt 反映实时速率变化。
    const prefillMean = optNum(live.prefill_tok_s_mean);
    const prefillRateHint = active && state === "generating" && prefillMean != null && prefillMean > 0
      ? prefillMean
      : null;

    return {
      active,
      decodeTokens: baseDecode != null ? baseDecode + liveDecode : (active ? liveDecode : null),
      prefillTokens: basePrefill != null ? basePrefill + livePrefill : (active ? livePrefill : null),
      prefillRateHint,
    };
  }

  // 兼容降级：旧版 PolyStrata 无 /metrics 时退回 /status（保留结束后的最终 generated 以支持尾段补发）
  const st = fallbackStatus && typeof fallbackStatus === "object" ? (fallbackStatus as Record<string, any>) : null;
  const busy = Boolean(st?.busy);
  const generated = optNum(st?.generated);
  return {
    active: busy,
    decodeTokens: generated,
    prefillTokens: null,
    prefillRateHint: null,
  };
}

export class RealtimeThroughputSampler {
  private base: { at: number; decode: number | null; prefill: number | null; taskKey: string | null } | null = null;

  public reset(): void {
    this.base = null;
  }

  public sample(input: RealtimeThroughputInput): RealtimeTpsSample {
    const decode = typeof input.decodeTokens === "number" && Number.isFinite(input.decodeTokens) ? input.decodeTokens : null;
    const prefill = typeof input.prefillTokens === "number" && Number.isFinite(input.prefillTokens) ? input.prefillTokens : null;
    const hint = typeof input.prefillRateHint === "number" && Number.isFinite(input.prefillRateHint) && input.prefillRateHint > 0
      ? input.prefillRateHint
      : null;
    const taskKey = input.taskKey ?? null;
    const zero: RealtimeTpsSample = { t: input.now, decodeTps: 0, prefillTps: 0 };
    const rebase = () => {
      this.base = { at: input.now, decode, prefill, taskKey };
    };
    // 快速预热（<1s）在首个采样点就已完成：直接采用端点速率，避免差分窗口漏掉整段预热
    const fastPrefill = hint != null && (prefill ?? 0) > 0 ? capRate(hint, 100000) : 0;

    if (!input.active) {
      // 请求可能在两个采样点之间就结束（短请求、或收尾不足 1s 的尾段）：
      // 累计计数器在空闲采样点仍包含尾部增量，先补发这一 tick 的速率再重置基线，避免整段突发被静默丢弃。
      // llama.cpp 空闲时 /slots 不返回计数（decode/prefill 为 null），天然不会误报。
      const prev = this.base;
      const idleDtSec = prev ? (input.now - prev.at) / 1000 : 0;
      const hasDecode = decode != null && prev?.decode != null;
      const hasPrefill = prefill != null && prev?.prefill != null;
      if (
        !prev ||
        prev.taskKey !== taskKey ||
        !(idleDtSec > 0) ||
        idleDtSec > 3 ||
        (!hasDecode && !hasPrefill)
      ) {
        rebase();
        return zero;
      }
      const dDecode = hasDecode ? decode - prev.decode! : 0;
      const dPrefill = hasPrefill ? prefill - prev.prefill! : 0;
      rebase();
      if (dDecode < 0 || dPrefill < 0) return zero;
      return {
        t: input.now,
        decodeTps: dDecode > 0 ? capRate(dDecode / idleDtSec, 10000) : 0,
        prefillTps: dPrefill > 0 ? capRate(dPrefill / idleDtSec, 100000) : 0,
      };
    }

    const prev = this.base;
    if (!prev) {
      rebase();
      return zero;
    }
    if (prev.taskKey !== taskKey) {
      rebase();
      return { t: input.now, decodeTps: 0, prefillTps: fastPrefill };
    }

    const dtSec = (input.now - prev.at) / 1000;
    if (!(dtSec > 0) || dtSec > 3) {
      rebase();
      return zero;
    }

    const dDecode = decode != null && prev.decode != null ? decode - prev.decode : 0;
    const dPrefill = prefill != null && prev.prefill != null ? prefill - prev.prefill : 0;
    rebase();

    // 计数器回退（引擎重启 / 槽位复用）时只重新建立基线，绝不上报负速率
    if (dDecode < 0 || dPrefill < 0) return zero;

    return {
      t: input.now,
      decodeTps: dDecode > 0 ? capRate(dDecode / dtSec, 10000) : 0,
      prefillTps: dPrefill > 0 ? capRate(hint ?? dPrefill / dtSec, 100000) : 0,
    };
  }
}

function capRate(value: number, max: number): number {
  return Math.round(Math.min(Math.max(0, value), max) * 10) / 10;
}

export type RoundStatus =
  | "generating"       // 正在生成
  | "complete"         // 完整推理 (has valid decode and prefill/ttft)
  | "decode-only"      // 仅 Decode 有效 (has valid decode, but no prefill/ttft)
  | "prefill-only"     // 仅 Prefill 有效 (has valid prefill, but no decode)
  | "context-kv"       // 上下文 / KV 操作 (no throughput, but has prompt/cached tokens or KV Cache activity)
  | "no-throughput";   // 无有效吞吐数据

/**
 * 根据单次推理数据建立语义化轮次分类：
 * 绝不将缺少吐字时间或无吞吐数据的轮次误判为 0 tok/s，而是区分完整推理、仅Decode、仅Prefill、上下文/KV操作、无吞吐数据
 */
export function classifyRoundStatus(
  item: InferenceMetrics,
  isLive: boolean = false
): RoundStatus {
  if (isLive) return "generating";

  const hasDecode = item.decodeTps != null && item.decodeTps > 0;
  const hasPrefill = item.prefillTps != null && item.prefillTps > 0;
  const hasTtft = item.ttftMs != null && item.ttftMs > 0;

  if (hasDecode && (hasPrefill || hasTtft)) {
    return "complete";
  }
  if (hasDecode) {
    return "decode-only";
  }
  if (hasPrefill) {
    return "prefill-only";
  }

  // 上下文 / KV 操作：没有生成吞吐，但有明显的缓存命中或上下文计算记录
  const hasCacheActivity =
    (item.cachedTokens != null && item.cachedTokens > 0) ||
    (item.cacheHitRatio != null && item.cacheHitRatio > 0);
  const hasContextActivity =
    (item.promptTokens != null && item.promptTokens > 0) &&
    (!item.decodeTokens || item.decodeTokens === 0);

  if (hasCacheActivity || hasContextActivity) {
    return "context-kv";
  }

  return "no-throughput";
}

export interface InferenceSessionStats {
  turns: number;
  totalTokens: number;
  totalPromptTokens: number;

  // Decode 统计：平均值为会话总产出 ÷ 总 Decode 耗时（按耗时加权，等价于「总 token ÷ 总时间」）
  avgDecodeTps: number | null;
  validDecodeTurns: number;
  peakDecodeTps: number | null;
  peakDecodeTurnOrder: number | null;

  // Prefill 统计：平均值为会话总预热 token ÷ 总预热耗时
  avgPrefillTps: number | null;
  validPrefillTurns: number;
  peakPrefillTps: number | null;
  peakPrefillTurnOrder: number | null;

  // TTFT 统计（仅统计有效延迟 > 0）
  avgTtftMs: number | null;
  validTtftTurns: number;
  minTtftMs: number | null;
  minTtftTurnOrder: number | null;

  // KV Cache 统计
  avgCacheHitRatio: number | null;
  validCacheTurns: number;
}

export type InferenceFilterType = "all" | "complete" | "decode" | "prefill";

/**
 * 判断单次推理记录是否符合指定的性能筛选维度：
 * - all: 全部轮次
 * - complete: 完整推理（同时具有有效的 Decode 与 Prefill 速率）
 * - decode: 具备有效 Decode 速率
 * - prefill: 具备有效 Prefill 速率
 */
export function matchesInferenceFilter(
  item: InferenceMetrics,
  live: boolean,
  filter: InferenceFilterType
): boolean {
  if (filter === "all") return true;

  const hasDecode = item.decodeTps != null && item.decodeTps > 0;
  const hasPrefill = item.prefillTps != null && item.prefillTps > 0;

  switch (filter) {
    case "complete":
      return hasDecode && hasPrefill;
    case "decode":
      return hasDecode;
    case "prefill":
      return hasPrefill;
    default:
      return true;
  }
}

/** 投机后端名 → 卡片标题里的算法名；未识别（llama.cpp 外部草稿、混合投机）时返回 null 回退通用标题 */
export function specAlgorithmLabel(backend?: string | null): string | null {
  switch (backend) {
    case "mtp": return "MTP";
    case "dmtp": return "DMTP";
    case "dflash": return "DFlash";
    case "dflash2": return "DFlash 2";
    default: return null;
  }
}

/**
 * 生成中轮次的本轮累计均值（已产出 tokens ÷ 已 Decode 耗时）。
 * 首字后 3 秒内样本过小、易被瞬时抖动带偏，返回 null 由调用方回退瞬时速率。
 */
export function liveRoundDecodeTps(item: InferenceMetrics, now: number = Date.now()): number | null {
  if (item.decodeTokens == null || item.decodeTokens <= 0 || item.decodeStartAt == null) return null;
  const elapsedMs = (item.updatedAt ?? now) - item.decodeStartAt;
  if (elapsedMs < 3000) return null;
  const tps = item.decodeTokens / (elapsedMs / 1000);
  return tps > 0 && tps <= 5000 ? parseFloat(tps.toFixed(1)) : null;
}

export function computeSessionStats(
  history: InferenceMetrics[],
  orders?: number[]
): InferenceSessionStats {
  const totalRounds = history.length;
  if (!totalRounds) {
    return {
      turns: 0,
      totalTokens: 0,
      totalPromptTokens: 0,
      avgDecodeTps: null,
      validDecodeTurns: 0,
      peakDecodeTps: null,
      peakDecodeTurnOrder: null,
      avgPrefillTps: null,
      validPrefillTurns: 0,
      peakPrefillTps: null,
      peakPrefillTurnOrder: null,
      avgTtftMs: null,
      validTtftTurns: 0,
      minTtftMs: null,
      minTtftTurnOrder: null,
      avgCacheHitRatio: null,
      validCacheTurns: 0,
    };
  }

  let totalGenTokens = 0;
  let totalPrompt = 0;

  let sumDecodeTps = 0;
  let countDecodeTps = 0;
  let pooledDecodeTokens = 0;
  let pooledDecodeMs = 0;
  let peakDecodeTps: number | null = null;
  let peakDecodeTurnOrder: number | null = null;

  let sumPrefillTps = 0;
  let countPrefillTps = 0;
  let pooledPrefillTokens = 0;
  let pooledPrefillMs = 0;
  let peakPrefillTps: number | null = null;
  let peakPrefillTurnOrder: number | null = null;

  let sumTtftMs = 0;
  let countTtftMs = 0;
  let minTtftMs: number | null = null;
  let minTtftTurnOrder: number | null = null;

  let sumCacheHit = 0;
  let countCacheHit = 0;

  for (let index = 0; index < totalRounds; index++) {
    const item = history[index];
    const order = orders && orders[index] != null ? orders[index] : totalRounds - index;

    if (item.decodeTokens) totalGenTokens += item.decodeTokens;
    if (item.promptTokens) totalPrompt += item.promptTokens;

    // Decode: 仅统计有效吞吐 > 0；同时累计 tokens 与耗时用于加权平均
    if (item.decodeTps != null && item.decodeTps > 0) {
      sumDecodeTps += item.decodeTps;
      countDecodeTps++;
      if (peakDecodeTps === null || item.decodeTps > peakDecodeTps) {
        peakDecodeTps = item.decodeTps;
        peakDecodeTurnOrder = order;
      }
      // 缺耗时（如 llama.cpp / 生成中轮次）时按 tokens ÷ 速率反推，保证加权口径一致
      const decodeMs = item.decodeTimeMs != null && item.decodeTimeMs > 0
        ? item.decodeTimeMs
        : item.decodeTokens != null && item.decodeTokens > 0
        ? (item.decodeTokens / item.decodeTps) * 1000
        : 0;
      if (item.decodeTokens != null && item.decodeTokens > 0 && decodeMs > 0) {
        pooledDecodeTokens += item.decodeTokens;
        pooledDecodeMs += decodeMs;
      }
    }

    // Prefill: 仅统计有效吞吐 > 0；同样按总 token ÷ 总耗时加权
    if (item.prefillTps != null && item.prefillTps > 0) {
      sumPrefillTps += item.prefillTps;
      countPrefillTps++;
      if (peakPrefillTps === null || item.prefillTps > peakPrefillTps) {
        peakPrefillTps = item.prefillTps;
        peakPrefillTurnOrder = order;
      }
      const prefillMs = item.prefillTimeMs != null && item.prefillTimeMs > 0
        ? item.prefillTimeMs
        : item.prefillTokens != null && item.prefillTokens > 0
        ? (item.prefillTokens / item.prefillTps) * 1000
        : 0;
      if (item.prefillTokens != null && item.prefillTokens > 0 && prefillMs > 0) {
        pooledPrefillTokens += item.prefillTokens;
        pooledPrefillMs += prefillMs;
      }
    }

    // TTFT: 仅统计有效延迟 > 0
    if (item.ttftMs != null && item.ttftMs > 0) {
      sumTtftMs += item.ttftMs;
      countTtftMs++;
      if (minTtftMs === null || item.ttftMs < minTtftMs) {
        minTtftMs = item.ttftMs;
        minTtftTurnOrder = order;
      }
    }

    // Cache Hit Ratio: 仅统计数值有效
    if (item.cacheHitRatio !== null && item.cacheHitRatio !== undefined && Number.isFinite(item.cacheHitRatio)) {
      sumCacheHit += item.cacheHitRatio;
      countCacheHit++;
    }
  }

  // 会话均值优先用「总 token ÷ 总耗时」：轮次长短差异大时，算术平均会被短轮次带偏
  const pooledAvg = (tokens: number, ms: number): number | null =>
    tokens > 0 && ms > 0 ? parseFloat((tokens / (ms / 1000)).toFixed(1)) : null;

  return {
    turns: totalRounds,
    totalTokens: totalGenTokens,
    totalPromptTokens: totalPrompt,
    avgDecodeTps: pooledAvg(pooledDecodeTokens, pooledDecodeMs)
      ?? (countDecodeTps ? parseFloat((sumDecodeTps / countDecodeTps).toFixed(1)) : null),
    validDecodeTurns: countDecodeTps,
    peakDecodeTps: peakDecodeTps !== null ? parseFloat((peakDecodeTps as number).toFixed(2)) : null,
    peakDecodeTurnOrder,
    avgPrefillTps: pooledAvg(pooledPrefillTokens, pooledPrefillMs)
      ?? (countPrefillTps ? parseFloat((sumPrefillTps / countPrefillTps).toFixed(1)) : null),
    validPrefillTurns: countPrefillTps,
    peakPrefillTps: peakPrefillTps !== null ? parseFloat((peakPrefillTps as number).toFixed(2)) : null,
    peakPrefillTurnOrder,
    avgTtftMs: countTtftMs ? parseFloat((sumTtftMs / countTtftMs).toFixed(1)) : null,
    validTtftTurns: countTtftMs,
    minTtftMs,
    minTtftTurnOrder,
    avgCacheHitRatio: countCacheHit ? parseFloat((sumCacheHit / countCacheHit).toFixed(1)) : null,
    validCacheTurns: countCacheHit,
  };
}

/** 版本号比较（兼容 v 前缀与不同段数）：release 比 current 新时返回 true */
export function isNewerVersion(release: string, current: string): boolean {
  const nums = (value: string) => value.replace(/^v/i, "").split(".").map((seg) => parseInt(seg, 10) || 0);
  const releaseNums = nums(release);
  const currentNums = nums(current);
  const maxLen = Math.max(releaseNums.length, currentNums.length);
  for (let index = 0; index < maxLen; index++) {
    const left = releaseNums[index] ?? 0;
    const right = currentNums[index] ?? 0;
    if (left !== right) return left > right;
  }
  // 各段数值相等（含版本相同）不算更新；带预发布后缀（-beta 等）的一方按旧版处理
  const releasePre = /[-+]/.test(release.replace(/^v/i, ""));
  const currentPre = /[-+]/.test(current.replace(/^v/i, ""));
  return !releasePre && currentPre;
}

/** 统一格式化引擎后端与 CUDA 版本标识：如 "CUDA 12.4"、"CUDA 12"、"Vulkan"、"CPU" 及 ninfer 分支标签 */
export function formatEngineBackend(
  backend?: string | null,
  cudaVersion?: string | null,
  engineType?: EngineType | string | null,
): string {
  const b = (backend || "cuda").toLowerCase();
  let base = "CUDA";
  if (b.includes("cuda")) {
    if (cudaVersion && cudaVersion.trim()) {
      const v = cudaVersion.trim().replace(/^cuda[-_]?/i, "").replace(/^cu/i, "");
      base = `CUDA ${v}`;
    } else {
      const match = b.match(/(?:cuda[-_]?|cu)(\d+(?:\.\d+)?)/i);
      base = match && match[1] ? `CUDA ${match[1]}` : "CUDA";
    }
  } else if (b === "hip" || b === "rocm") {
    base = "HIP";
  } else if (b === "vulkan") {
    base = "Vulkan";
  } else if (b === "cpu") {
    base = "CPU";
  } else {
    base = backend?.toUpperCase() || "CUDA";
  }

  if (engineType === "basalt") {
    return base.toLowerCase().includes("basalt") ? base : `${base} · Basalt`;
  }
  if (engineType === "polystrata_kvmem") {
    return base.toLowerCase().includes("kvmem") ? base : `${base} · PolyStrata KVMem`;
  }
  if (engineType === "polystrata") {
    return base.toLowerCase().includes("polystrata") ? base : `${base} · PolyStrata`;
  }
  if (engineType === "ninfer_kvmem") {
    return base.toLowerCase().includes("kvmem") ? base : `${base} · KVMem`;
  }
  if (engineType === "ninfer") {
    return base.toLowerCase().includes("ninfer") ? base : `${base} · NInfer`;
  }
  return base;
}

/** 统一写入系统剪贴板（优先 navigator.clipboard，异常或不支持时回退 writeClipboard） */
export async function copyTextToClipboard(text: string): Promise<boolean> {
  try {
    if (typeof navigator !== "undefined" && navigator.clipboard?.writeText) {
      await navigator.clipboard.writeText(text);
      return true;
    }
  } catch {}
  try {
    await writeClipboard(text);
    return true;
  } catch {}
  return false;
}

/** 格式化日志列表为纯文本字符串（每行格式为：[HH:mm:ss] [SYS/OUT/ERR/WRN] log line） */
export function formatLogsPlainText(logs: LlamaLogPayload[]): string {
  return logs
    .map((log) => {
      const kind = lineKind(log.stream, log.line);
      const tag = kind === "err" ? "ERR" : kind === "warn" ? "WRN" : kind === "system" ? "SYS" : "OUT";
      return `${timeLabel(log.timestamp)} [${tag}] ${log.line}`;
    })
    .join("\n");
}

export const DEFAULT_SHORTCUTS: Required<ShortcutsConfig> = {
  enabled: false,
  toggleWindow: "Alt+Shift+C",
  startServer: "Alt+Shift+S",
  stopServer: "Alt+Shift+X",
  switchEngine: "Alt+Shift+E",
};

/** 将 "Alt+Shift+C" 格式化为参考图片风格的 "Alt + Shift + C" */
export function formatShortcutDisplay(shortcut?: string): string {
  if (!shortcut || !shortcut.trim()) return "";
  return shortcut
    .split("+")
    .map((s) => s.trim())
    .filter(Boolean)
    .map((s) => (s === "Super" ? "Win" : s))
    .join(" + ");
}

/** 把组合键拆分为数组，如 "Alt+Shift+C" -> ["Alt", "Shift", "C"] */
export function parseShortcutParts(shortcut?: string): string[] {
  if (!shortcut || !shortcut.trim()) return [];
  return shortcut
    .split("+")
    .map((s) => s.trim())
    .filter(Boolean)
    .map((s) => (s === "Super" ? "Win" : s));
}

/** 检查键盘事件是否匹配指定的快捷键字符串（不区分大小写，规范修饰键） */
export function isKeyboardEventMatchingShortcut(e: KeyboardEvent, shortcutStr?: string): boolean {
  if (!shortcutStr || !shortcutStr.trim()) return false;
  const { shortcut } = formatShortcutFromEvent(e);
  if (!shortcut) return false;
  return shortcut.toLowerCase() === shortcutStr.trim().toLowerCase();
}

/** 规范化键盘事件为主按键名（不含修饰键） */
export function getBaseKeyFromEvent(e: KeyboardEvent): string | null {
  const code = e.code;
  if (/^F([1-9]|1[0-2])$/.test(code)) {
    return code;
  }
  if (code.startsWith("Key") && code.length === 4) {
    return code.slice(3).toUpperCase();
  }
  if (code.startsWith("Digit") && code.length === 6) {
    return code.slice(5);
  }
  if (code.startsWith("Numpad") && code.length === 7) {
    return code.slice(6);
  }
  switch (code) {
    case "Space": return "Space";
    case "Enter": case "NumpadEnter": return "Enter";
    case "Tab": return "Tab";
    case "Backspace": return "Backspace";
    case "Delete": return "Delete";
    case "ArrowUp": return "Up";
    case "ArrowDown": return "Down";
    case "ArrowLeft": return "Left";
    case "ArrowRight": return "Right";
    case "Home": return "Home";
    case "End": return "End";
    case "PageUp": return "PageUp";
    case "PageDown": return "PageDown";
    case "Insert": return "Insert";
    case "Escape": return "Escape";
    default:
      if (e.key && e.key.length === 1 && !["Control", "Alt", "Shift", "Meta"].includes(e.key)) {
        return e.key.toUpperCase();
      }
      return null;
  }
}

/** 从键盘事件解析标准快捷键组合字符串，修饰键按 Ctrl+Alt+Shift+Super 顺序排列 */
export function formatShortcutFromEvent(e: KeyboardEvent): { shortcut: string | null; isModifierOnly: boolean; keyName?: string } {
  const isModifierKey = ["Control", "Alt", "Shift", "Meta"].includes(e.key);
  if (isModifierKey) {
    return { shortcut: null, isModifierOnly: true };
  }

  const baseKey = getBaseKeyFromEvent(e);
  if (!baseKey) {
    return { shortcut: null, isModifierOnly: false };
  }

  const modifiers: string[] = [];
  if (e.ctrlKey) modifiers.push("Ctrl");
  if (e.altKey) modifiers.push("Alt");
  if (e.shiftKey) modifiers.push("Shift");
  if (e.metaKey) modifiers.push("Super");

  const isFunctionKey = /^F([1-9]|1[0-2])$/.test(baseKey);
  if (!isFunctionKey && modifiers.length === 0) {
    return { shortcut: null, isModifierOnly: false, keyName: baseKey };
  }

  modifiers.push(baseKey);
  return { shortcut: modifiers.join("+"), isModifierOnly: false, keyName: baseKey };
}


