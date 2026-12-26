import { useEffect, useState } from "react";
import { AlertTriangle, CheckCircle2, Globe2, HelpCircle, ScanText } from "lucide-react";
import { api, btn, btnPrimary, card, color, fmt, statusBadge } from "../api";

interface Props {
  v: any;
  vehicles: any[];
  plates: any[];
  pst: any;
  pid: number | null;
  setPid: (id: number | null) => void;
  demoOnly: boolean;
  onScan: (region: string, fallback: boolean) => void;
  onSeek: (t: number) => void;
  onOpenVehicle: (tid: number) => void;
}

export default function PlatesPanel({
  v,
  vehicles,
  plates,
  pst,
  pid,
  setPid,
  demoOnly,
  onScan,
  onSeek,
  onOpenVehicle,
}: Props) {
  const [regionHint, setRegionHint] = useState("");
  const [useFallback, setUseFallback] = useState(true);
  const [reads, setReads] = useState<any[]>([]);
  const [filter, setFilter] = useState("all");

  const pdetail = plates.find((p) => p.id === pid) || null;

  useEffect(() => {
    if (!v || !pdetail) {
      setReads([]);
      return;
    }
    api(`/videos/${v.id}/plates/${pdetail.tid}/reads`)
      .then(setReads)
      .catch(() => setReads([]));
  }, [v?.id, pdetail?.tid]);

  const recognised = plates.filter((p) => p.status === "confirmed" || p.status === "probable").length;
  const uncertain = plates.filter((p) => p.status === "uncertain").length;
  const unreadable = plates.filter((p) => p.status === "unreadable").length;

  const filtered = plates.filter((p) => {
    if (filter === "recognised") return p.status === "confirmed" || p.status === "probable";
    if (filter === "unreadable") return p.status === "uncertain" || p.status === "unreadable";
    return true;
  });

  return (
    <div className="space-y-4">
      <div className={`${card} flex flex-wrap items-center justify-between gap-3`}>
        <div className="flex flex-wrap items-center gap-2.5">
          {!demoOnly && (
            <>
              <button
                className={btnPrimary}
                disabled={pst?.state === "running" || vehicles.length === 0}
                onClick={() => onScan(regionHint, useFallback)}
              >
                <ScanText size={13} />
                {plates.length ? "Re-scan Number Plates" : "Scan Number Plates"}
              </button>
              <select
                className="rounded-lg border border-zinc-700 bg-zinc-950 px-2 py-1.5 text-xs text-zinc-200"
                value={regionHint}
                onChange={(e) => setRegionHint(e.target.value)}
                title="Optional region hint (auto-detects Indian & international formats by default)"
              >
                <option value="">Region: Auto (Indian + Intl)</option>
                <option value="IN">Prefer India (Standard / BH)</option>
                <option value="TR">Prefer Turkey</option>
                <option value="GB">Prefer UK</option>
                <option value="US-CA">Prefer North America</option>
                <option value="EU-FR-IT">Prefer EU</option>
              </select>
              <label className="inline-flex cursor-pointer items-center gap-1.5 text-xs text-zinc-400">
                <input
                  type="checkbox"
                  checked={useFallback}
                  onChange={(e) => setUseFallback(e.target.checked)}
                />
                PaddleOCR fallback
              </label>
            </>
          )}
          <span className="text-xs text-zinc-400">
            Dedicated plate detector + vehicle association + multi-frame consensus OCR.
          </span>
        </div>

        <div className="flex items-center gap-3">
          {pst?.state === "running" && (
            <div className="flex items-center gap-2">
              <div className="h-2 w-36 overflow-hidden rounded-full bg-zinc-800">
                <div
                  className="h-full bg-sky-500 transition-all"
                  style={{ width: `${Math.round((pst.progress || 0) * 100)}%` }}
                />
              </div>
              <span className="text-xs text-sky-300">
                {pst.stage || "Scanning"} ({Math.round((pst.progress || 0) * 100)}%)
              </span>
            </div>
          )}
        </div>
      </div>

      {pst?.state === "failed" && (
        <div className="rounded-xl border border-red-800/80 bg-red-950/60 p-3 text-xs text-red-200">
          Plate scan failed: {pst.error}
        </div>
      )}

      {plates.length > 0 && (
        <div className="grid grid-cols-3 gap-3">
          <div className={card}>
            <div className="text-[11px] uppercase text-zinc-500">Valid Plate Detections</div>
            <div className="mt-1 text-2xl font-semibold text-zinc-100">{plates.length}</div>
          </div>
          <div className={card}>
            <div className="text-[11px] uppercase text-zinc-500">Successfully Recognised</div>
            <div className="mt-1 text-2xl font-semibold text-emerald-400">{recognised}</div>
          </div>
          <div className={card}>
            <div className="text-[11px] uppercase text-zinc-500">Unreadable / Uncertain</div>
            <div className="mt-1 text-2xl font-semibold text-zinc-400">
              {unreadable + uncertain}
            </div>
          </div>
        </div>
      )}

      {pdetail && (
        <div className={`${card} border-sky-500/40`}>
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap items-center gap-2">
              <span className="text-base font-semibold text-zinc-100">
                Vehicle <span style={{ color: color(pdetail.tid) }}>#{pdetail.tid}</span> ({pdetail.cls})
              </span>
              <span
                className={`inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[11px] font-medium uppercase ${statusBadge(
                  pdetail.status
                )}`}
              >
                {pdetail.status === "confirmed" || pdetail.status === "probable" ? (
                  <CheckCircle2 size={11} />
                ) : pdetail.status === "uncertain" ? (
                  <AlertTriangle size={11} />
                ) : (
                  <HelpCircle size={11} />
                )}
                {pdetail.status}
              </span>
              {pdetail.region_label && (
                <span className="inline-flex items-center gap-1 rounded-full border border-zinc-700 bg-zinc-800 px-2 py-0.5 text-[11px] text-zinc-200">
                  <Globe2 size={11} /> {pdetail.region_label}
                </span>
              )}
            </div>
            <div className="flex flex-wrap gap-2">
              <button
                className={btnPrimary}
                onClick={() => {
                  onSeek(pdetail.t);
                  window.scrollTo({ top: 0, behavior: "smooth" });
                }}
              >
                Jump to {fmt(pdetail.t)}
              </button>
              <button className={btn} onClick={() => onOpenVehicle(pdetail.tid)}>
                Inspect vehicle #{pdetail.tid}
              </button>
            </div>
          </div>

          <div className="grid gap-4 lg:grid-cols-[1.3fr_1fr]">
            <div>
              <div className="mb-1 text-xs text-zinc-500">
                Best context frame (green: vehicle, yellow: plate) · timestamp {fmt(pdetail.t)}
              </div>
              <img
                className="w-full rounded-lg border border-zinc-800 bg-black"
                src={`/api/plates/${pdetail.id}/frame`}
                alt={`Context frame for vehicle ${pdetail.tid}`}
              />
            </div>

            <div className="space-y-3">
              <div className="grid grid-cols-2 gap-2">
                <div>
                  <div className="mb-1 text-xs text-zinc-500">Plate crop</div>
                  <img
                    className="h-24 w-full rounded-lg border border-zinc-800 bg-black object-contain"
                    src={`/api/plates/${pdetail.id}/crop`}
                    alt="Plate crop"
                  />
                </div>
                <div>
                  <div className="mb-1 text-xs text-zinc-500">Associated vehicle</div>
                  <img
                    className="h-24 w-full rounded-lg border border-zinc-800 bg-black object-contain"
                    src={`/api/videos/${v.id}/tracks/${pdetail.tid}/crop`}
                    alt={`Vehicle #${pdetail.tid}`}
                  />
                </div>
              </div>

              {pdetail.readable && pdetail.text ? (
                <div className="rounded-lg border border-emerald-500/30 bg-zinc-950 p-3">
                  <div className="font-mono text-2xl font-bold tracking-wider text-zinc-50">
                    {pdetail.text}
                  </div>
                  <div className="mt-1.5 grid grid-cols-2 gap-2 text-xs text-zinc-400">
                    <div>
                      Plate detection conf:{" "}
                      <span className="font-medium text-zinc-200">
                        {((pdetail.det_conf || 0) * 100).toFixed(0)}%
                      </span>
                    </div>
                    <div>
                      OCR conf:{" "}
                      <span className="font-medium text-emerald-300">
                        {(pdetail.ocr_conf * 100).toFixed(0)}%
                      </span>
                    </div>
                    <div>
                      Multi-frame agreement:{" "}
                      <span className="font-medium text-zinc-200">
                        {(pdetail.agreement * 100).toFixed(0)}%
                      </span>
                    </div>
                    <div>
                      Evidence:{" "}
                      <span className="font-medium text-zinc-200">
                        {pdetail.frames_used}/{pdetail.frames_detected} frames
                      </span>
                    </div>
                  </div>
                  {pdetail.corrections?.length > 0 && (
                    <div className="mt-2 text-[11px] text-sky-300">
                      Position-aware fixes:{" "}
                      {pdetail.corrections
                        .map((c: any) => `pos ${c.pos + 1}: ${c.from}→${c.to}`)
                        .join(", ")}
                    </div>
                  )}
                </div>
              ) : (
                <div className="rounded-lg border border-amber-800/70 bg-amber-950/40 p-3 text-xs text-amber-200">
                  <div className="font-mono text-base font-semibold text-amber-300">
                    {pdetail.status === "uncertain" && pdetail.text
                      ? `${pdetail.text} (UNCERTAIN)`
                      : "UNREADABLE"}
                  </div>
                  <div className="mt-1 text-zinc-300">
                    Plate detection conf: {((pdetail.det_conf || 0) * 100).toFixed(0)}% · OCR conf:{" "}
                    {(pdetail.ocr_conf * 100).toFixed(0)}%
                  </div>
                  <div className="mt-1">
                    {pdetail.reason || "Plate detected, but not reliably readable in this footage."}
                  </div>
                </div>
              )}

              {reads.length > 0 && (
                <div>
                  <div className="mb-1 text-[11px] uppercase tracking-wide text-zinc-500">
                    Multi-frame evidence ({reads.length} sampled crops)
                  </div>
                  <div className="grid max-h-40 grid-cols-3 gap-1.5 overflow-y-auto pr-1">
                    {reads.slice(0, 9).map((r) => (
                      <button
                        key={r.id}
                        onClick={() => onSeek(r.t)}
                        className="rounded border border-zinc-800 bg-zinc-950 p-1 text-left hover:border-sky-500/50"
                      >
                        <img
                          loading="lazy"
                          className="h-10 w-full rounded bg-black object-contain"
                          src={`/api/plates/${r.id}/crop`}
                          alt=""
                        />
                        <div className="mt-0.5 truncate font-mono text-[10px] text-zinc-200">
                          {r.norm_text || "UNREADABLE"}
                        </div>
                        <div className="text-[10px] text-zinc-500">
                          {fmt(r.t)} · det {(r.det_conf * 100).toFixed(0)}% · ocr{" "}
                          {(r.ocr_conf * 100).toFixed(0)}%
                        </div>
                      </button>
                    ))}
                  </div>
                </div>
              )}
            </div>
          </div>
        </div>
      )}

      {plates.length > 0 && (
        <div className="flex flex-wrap items-center gap-2">
          {[
            ["all", `All Valid Plates (${plates.length})`],
            ["recognised", `Recognised (${recognised})`],
            ["unreadable", `Unreadable / Uncertain (${unreadable + uncertain})`],
          ].map(([k, label]) => (
            <button
              key={k}
              className={`${btn} ${filter === k ? "border-sky-500 text-sky-300" : ""}`}
              onClick={() => setFilter(k)}
            >
              {label}
            </button>
          ))}
        </div>
      )}

      <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2 md:grid-cols-3 xl:grid-cols-4">
        {filtered.map((p) => (
          <button
            key={p.tid}
            onClick={() => setPid(p.id)}
            className={`${card} text-left hover:border-zinc-700 ${
              pid === p.id ? "border-sky-500 bg-zinc-900" : ""
            }`}
          >
            <div className="flex items-center justify-between gap-2">
              <span className="text-xs font-medium">
                <span style={{ color: color(p.tid) }}>#{p.tid}</span> {p.cls}
              </span>
              <span
                className={`rounded-full border px-1.5 py-0.5 text-[10px] font-medium uppercase ${statusBadge(
                  p.status
                )}`}
              >
                {p.status}
              </span>
            </div>
            <img
              loading="lazy"
              className="mt-2 h-16 w-full rounded-md bg-black object-contain"
              src={`/api/plates/${p.id}/crop`}
              alt={`Plate for vehicle ${p.tid}`}
            />
            <div className="mt-2 flex items-baseline justify-between gap-2">
              {p.readable && p.text ? (
                <span className="font-mono text-base font-semibold tracking-wide text-zinc-100">
                  {p.text}
                </span>
              ) : (
                <span className="font-mono text-xs font-medium text-amber-400">UNREADABLE</span>
              )}
              <span className="text-[11px] text-zinc-400">
                OCR {(p.ocr_conf * 100).toFixed(0)}%
              </span>
            </div>
            <div className="mt-0.5 flex items-center justify-between text-[11px] text-zinc-500">
              <span>
                {fmt(p.t)} · det {((p.det_conf || 0) * 100).toFixed(0)}%
              </span>
              {p.region_code && <span className="text-zinc-400">{p.region_code}</span>}
            </div>
          </button>
        ))}
      </div>
    </div>
  );
}
