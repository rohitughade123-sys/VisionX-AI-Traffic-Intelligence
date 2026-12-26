import { Car, Compass, Play, ScanText, Sparkles, X } from "lucide-react";
import { btn, btnPrimary, fmt } from "../api";

interface Props {
  demos: any[];
  open: boolean;
  onClose: () => void;
  onSelect: (videoId: string, initialTab?: string) => void;
}

export default function TryDemoModal({ demos, open, onClose, onSelect }: Props) {
  if (!open) return null;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4 backdrop-blur-sm"
      onClick={onClose}
    >
      <div
        className="max-h-[90vh] w-full max-w-5xl overflow-y-auto rounded-2xl border border-zinc-800 bg-zinc-950 p-6 shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="mb-5 flex items-start justify-between gap-4">
          <div>
            <div className="inline-flex items-center gap-1.5 rounded-full border border-sky-500/30 bg-sky-500/10 px-2.5 py-0.5 text-[11px] font-medium text-sky-300">
              <Sparkles size={12} /> Curated Precomputed Demonstrations
            </div>
            <h2 className="mt-2 text-xl font-semibold text-zinc-100">
              Explore VisionX — Three Specialized Demos
            </h2>
            <p className="mt-1 text-xs text-zinc-400">
              Each scenario showcases a distinct computer-vision capability using genuine precomputed
              VisionX outputs — no upload required.
            </p>
          </div>
          <button className={btn} onClick={onClose} aria-label="Close demo modal">
            <X size={14} />
          </button>
        </div>

        {demos.length === 0 ? (
          <div className="rounded-xl border border-zinc-800 bg-zinc-900/60 p-6 text-center text-xs text-zinc-400">
            No curated demo scenarios are registered yet.
          </div>
        ) : (
          <div className="grid gap-4 lg:grid-cols-3">
            {demos.map((d) => {
              const isPlates = Boolean(d.plates_enabled);
              const isTracking = !isPlates && d.default_tab === "vehicles";
              return (
                <div
                  key={d.slug}
                  className="flex flex-col justify-between rounded-xl border border-zinc-800 bg-zinc-900/70 p-4 transition hover:border-sky-500/60"
                >
                  <div>
                    <div className="flex items-center justify-between gap-2">
                      <span
                        className={`inline-flex items-center gap-1.5 rounded-md px-2 py-0.5 text-[11px] font-medium ${
                          isPlates
                            ? "bg-amber-500/15 text-amber-300"
                            : isTracking
                            ? "bg-emerald-500/15 text-emerald-300"
                            : "bg-sky-500/15 text-sky-300"
                        }`}
                      >
                        {isPlates ? (
                          <ScanText size={12} />
                        ) : isTracking ? (
                          <Car size={12} />
                        ) : (
                          <Compass size={12} />
                        )}
                        {d.subtitle || d.badge}
                      </span>
                      <span className="text-[11px] text-zinc-500">
                        {d.video?.width}×{d.video?.height} · {fmt(d.video?.duration || 0)}
                      </span>
                    </div>

                    <h3 className="mt-3 text-base font-semibold text-zinc-100">{d.title}</h3>
                    <p className="mt-1 text-xs leading-relaxed text-zinc-400">{d.description}</p>

                    {isPlates ? (
                      <div className="mt-3 grid grid-cols-3 gap-2 rounded-lg border border-zinc-800/80 bg-zinc-950/60 p-2 text-center">
                        <div>
                          <div className="text-sm font-semibold text-zinc-100">
                            {d.stats?.plates_detected ?? 0}
                          </div>
                          <div className="text-[10px] uppercase tracking-wide text-zinc-500">
                            Valid Plates
                          </div>
                        </div>
                        <div>
                          <div className="text-sm font-semibold text-emerald-400">
                            {d.stats?.plates_recognised ?? 0}
                          </div>
                          <div className="text-[10px] uppercase tracking-wide text-zinc-500">
                            Recognised
                          </div>
                        </div>
                        <div>
                          <div className="text-sm font-semibold text-zinc-400">
                            {d.stats?.plates_unreadable ?? 0}
                          </div>
                          <div className="text-[10px] uppercase tracking-wide text-zinc-500">
                            Unreadable
                          </div>
                        </div>
                      </div>
                    ) : (
                      <div className="mt-3 grid grid-cols-3 gap-2 rounded-lg border border-zinc-800/80 bg-zinc-950/60 p-2 text-center">
                        <div>
                          <div className="text-sm font-semibold text-zinc-100">
                            {d.stats?.tracks ?? 0}
                          </div>
                          <div className="text-[10px] uppercase tracking-wide text-zinc-500">
                            Tracks
                          </div>
                        </div>
                        <div>
                          <div className="text-sm font-semibold text-sky-400">
                            {d.stats?.vehicles ?? 0}
                          </div>
                          <div className="text-[10px] uppercase tracking-wide text-zinc-500">
                            Vehicles
                          </div>
                        </div>
                        <div>
                          <div className="text-sm font-semibold text-emerald-400">
                            {d.stats?.people ?? 0}
                          </div>
                          <div className="text-[10px] uppercase tracking-wide text-zinc-500">
                            People
                          </div>
                        </div>
                      </div>
                    )}

                    {d.highlights?.length > 0 && (
                      <ul className="mt-3 space-y-1 text-[11px] text-zinc-400">
                        {d.highlights.map((h: string, i: number) => (
                          <li key={i} className="flex items-center gap-1.5">
                            <span className="h-1 w-1 shrink-0 rounded-full bg-sky-400" /> {h}
                          </li>
                        ))}
                      </ul>
                    )}
                  </div>

                  <div className="mt-4 flex items-center justify-between gap-2 border-t border-zinc-800/80 pt-3">
                    {d.source_url ? (
                      <a
                        href={d.source_url}
                        target="_blank"
                        rel="noreferrer"
                        className="truncate text-[11px] text-zinc-500 hover:text-zinc-300 hover:underline"
                      >
                        {d.source_credit || "Source"}
                      </a>
                    ) : (
                      <span />
                    )}
                    <button
                      className={btnPrimary}
                      onClick={() => {
                        onSelect(d.video_id, d.default_tab || "overview");
                        onClose();
                      }}
                    >
                      <Play size={12} /> Launch
                    </button>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
}
