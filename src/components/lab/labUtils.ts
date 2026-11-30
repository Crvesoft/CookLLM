export function normalizePathKey(p: string): string {
  return p.trim().replace(/\//g, "\\").toLowerCase();
}

/** 仅展示上一级文件夹与文件名，减少列表长路径视觉噪音 */
export function compactFilePath(p: string): string {
  const parts = p.trim().split(/[/\\]/).filter(Boolean);
  if (parts.length <= 2) return p.trim();
  const sep = p.includes("\\") ? "\\" : "/";
  return `${parts[parts.length - 2]}${sep}${parts[parts.length - 1]}`;
}

export function formatDuration(sec?: number): string {
  if (!sec || sec <= 0) return "";
  if (sec < 60) return `${sec}s`;
  const m = Math.floor(sec / 60);
  const s = sec % 60;
  return s > 0 ? `${m}m ${s}s` : `${m}m`;
}

export function formatHistoryTime(ts: number): string {
  try {
    return new Date(ts).toLocaleString();
  } catch {
    return String(ts);
  }
}
