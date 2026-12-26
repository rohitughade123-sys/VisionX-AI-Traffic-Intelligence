export const api = async (url: string, opt?: RequestInit) => {
  let r: Response;
  try {
    r = await fetch("/api" + url, { credentials: "same-origin", ...opt });
  } catch {
    throw new Error("Cannot reach the backend API. Is it running on port 8000?");
  }
  if (!r.ok) {
    const body = await r.json().catch(() => ({}));
    throw new Error(body.detail || r.statusText || `HTTP ${r.status}`);
  }
  return r.json();
};

export const fmt = (s: number) => {
  const sec = Math.max(0, Number.isFinite(s) ? s : 0);
  return `${Math.floor(sec / 60)}:${String(Math.floor(sec % 60)).padStart(2, "0")}`;
};

export const color = (tid: number) => `hsl(${(tid * 47) % 360} 82% 62%)`;

export const lq = (l: number[]) =>
  l.length === 4 ? `?lx1=${l[0]}&ly1=${l[1]}&lx2=${l[2]}&ly2=${l[3]}` : "";

export const VEH = ["bicycle", "car", "motorcycle", "bus", "truck"];

export const card =
  "rounded-xl border border-zinc-800/90 bg-zinc-900/80 p-3.5 shadow-sm transition-colors";

export const btn =
  "inline-flex items-center gap-1.5 rounded-lg border border-zinc-700/80 bg-zinc-900 px-2.5 py-1.5 text-xs font-medium text-zinc-200 transition hover:border-zinc-600 hover:bg-zinc-800 disabled:cursor-not-allowed disabled:opacity-45";

export const btnPrimary =
  "inline-flex items-center gap-1.5 rounded-lg bg-sky-500 px-3 py-1.5 text-xs font-semibold text-zinc-950 shadow-sm transition hover:bg-sky-400 disabled:cursor-not-allowed disabled:opacity-45";

export const statusBadge = (status: string) => {
  switch (status) {
    case "confirmed":
      return "border-emerald-500/40 bg-emerald-500/15 text-emerald-300";
    case "probable":
      return "border-sky-500/40 bg-sky-500/15 text-sky-300";
    case "uncertain":
      return "border-amber-500/40 bg-amber-500/15 text-amber-300";
    case "unreadable":
      return "border-zinc-700 bg-zinc-800/80 text-zinc-400";
    default:
      return "border-zinc-800 bg-zinc-900 text-zinc-500";
  }
};
