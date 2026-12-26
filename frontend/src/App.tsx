import { useEffect, useRef, useState } from "react";
import {
  Car,
  Cpu,
  Crosshair,
  Download,
  Eye,
  Flame,
  LayoutDashboard,
  Pause,
  Play,
  Route,
  ScanText,
  Sparkles,
  Square,
  Trash2,
  Upload,
  Users,
} from "lucide-react";
import { api, btn, btnPrimary, card, color, fmt, lq, VEH } from "./api";
import AnalyticsPanel from "./components/AnalyticsPanel";
import PlatesPanel from "./components/PlatesPanel";
import TryDemoModal from "./components/TryDemoModal";

export default function App() {
  const [videos, setVideos] = useState<any[]>([]);
  const [demos, setDemos] = useState<any[]>([]);
  const [demoModal, setDemoModal] = useState(false);
  const [v, setV] = useState<any>(null);
  const [dets, setDets] = useState<any>({});
  const [plateBoxes, setPlateBoxes] = useState<any>({});
  const [showPlateBoxes, setShowPlateBoxes] = useState(true);
  const [speed, setSpeed] = useState(1);
  const [tracks, setTracks] = useState<any[]>([]);
  const [sel, setSel] = useState<number | null>(null);
  const [detail, setDetail] = useState<any>(null);
  const [cmp, setCmp] = useState<number | null>(null);
  const [an, setAn] = useState<any>(null);
  const [err, setErr] = useState("");
  const [t, setT] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [boxes, setBoxes] = useState(true);
  const [trails, setTrails] = useState(false);
  const [heat, setHeat] = useState(false);
  const [hidden, setHidden] = useState<Set<string>>(new Set());
  const [lineMode, setLineMode] = useState(false);
  const [line, setLine] = useState<number[]>([]);
  const [imgsz, setImgsz] = useState(640);
  const [sys, setSys] = useState<any>(null);
  const [tab, setTab] = useState("overview");
  const [carried, setCarried] = useState<any[]>([]);
  const [plates, setPlates] = useState<any[]>([]);
  const [pst, setPst] = useState<any>(null);
  const [pid, setPid] = useState<number | null>(null);

  const vd = useRef<HTMLVideoElement>(null);
  const cv = useRef<HTMLCanvasElement>(null);
  const S = useRef<any>({});
  const TR = useRef<Record<number, number[][]>>({});
  const TC = useRef<Record<number, string>>({});
  S.current = { dets, plateBoxes, showPlateBoxes, sel, boxes, trails, hidden, line, v };

  const fail = (e: any) => setErr(e.message || String(e));
  const refresh = () => api("/videos").then(setVideos).catch(fail);

  const load = (id: string, l: number[] = []) =>
    Promise.all([
      api(`/videos/${id}/detections`),
      api(`/videos/${id}/tracks`),
      api(`/videos/${id}/analytics${lq(l)}`),
    ])
      .then(([d, tr, a]) => {
        setDets(d.frames);
        setTracks(tr);
        setAn(a);
        TR.current = {};
        TC.current = {};
        for (const f in d.frames) {
          for (const x of d.frames[f]) {
            (TR.current[x[0]] ||= []).push([+f, (x[3] + x[5]) / 2, x[6]]);
            TC.current[x[0]] = x[1];
          }
        }
      })
      .catch(fail);

  const open = (id: string, initialTab = "overview") =>
    api(`/videos/${id}`)
      .then((x) => {
        const defSpeed = Number(x.default_speed || 1);
        const allowPlates = x.plates_enabled !== false;
        const safeTab = !allowPlates && initialTab === "plates" ? "overview" : initialTab;
        setV(x);
        setSpeed(defSpeed);
        if (vd.current) vd.current.playbackRate = defSpeed;
        setSel(null);
        setDetail(null);
        setDets({});
        setPlateBoxes({});
        setTracks([]);
        setAn(null);
        setLine([]);
        setT(0);
        setErr("");
        setCarried([]);
        setPlates([]);
        setPst(null);
        setPid(null);
        setTab(safeTab);
        if (x.status === "done") load(x.id, []);
      })
      .catch(fail);

  useEffect(() => {
    refresh();
    api("/system").then(setSys).catch(fail);
    api("/demos").then(setDemos).catch(() => {});
  }, []);

  useEffect(() => {
    if (v?.status !== "processing") return;
    const i = setInterval(
      () =>
        api(`/videos/${v.id}`)
          .then((x) => {
            setV(x);
            if (x.status !== "processing") {
              refresh();
              if (x.status === "done") load(x.id, []);
            }
          })
          .catch(fail),
      1000
    );
    return () => clearInterval(i);
  }, [v?.status, v?.id]);

  useEffect(() => {
    if (v && line.length === 4) {
      api(`/videos/${v.id}/analytics${lq(line)}`).then(setAn).catch(fail);
    }
  }, [line]);

  useEffect(() => {
    let raf = 0;
    const loop = () => {
      const c = cv.current;
      const p = vd.current;
      const s = S.current;
      if (c && p && s.v) {
        const W = p.clientWidth;
        const H = p.clientHeight;
        if (c.width !== W || c.height !== H) {
          c.width = W;
          c.height = H;
        }
        const g = c.getContext("2d")!;
        g.clearRect(0, 0, W, H);
        const k = W / s.v.width;
        const f = Math.round(p.currentTime * s.v.fps);

        if (s.trails) {
          for (const key in TR.current) {
            const tid = +key;
            if (s.hidden.has(TC.current[tid])) continue;
            const pts = TR.current[tid].filter(
              (q) => q[0] <= f && (tid === s.sel || q[0] > f - 90)
            );
            if (pts.length < 2) continue;
            g.strokeStyle = color(tid);
            g.lineWidth = tid === s.sel ? 3 : 1.5;
            g.beginPath();
            pts.forEach((q, idx) =>
              idx ? g.lineTo(q[1] * k, q[2] * k) : g.moveTo(q[1] * k, q[2] * k)
            );
            g.stroke();
          }
        }

        if (s.boxes) {
          for (const d of s.dets[f] || []) {
            const [tid, cls, conf, x1, y1, x2, y2] = d;
            if (s.hidden.has(cls)) continue;
            g.strokeStyle = color(tid);
            g.lineWidth = tid === s.sel ? 3.5 : 1.8;
            g.strokeRect(x1 * k, y1 * k, (x2 - x1) * k, (y2 - y1) * k);
            const label = `${cls} #${tid} ${(conf * 100) | 0}%`;
            g.font = "600 11px Inter, system-ui, sans-serif";
            const tw = g.measureText(label).width;
            const ly = Math.max(14, y1 * k - 4);
            g.fillStyle = "rgba(9,9,11,0.72)";
            g.fillRect(x1 * k, ly - 11, tw + 6, 13);
            g.fillStyle = color(tid);
            g.fillText(label, x1 * k + 3, ly - 1);
          }
        }

        if (s.v?.plates_enabled !== false && s.showPlateBoxes) {
          // Match exact frame or nearest sampled frame within ±4 frames for smooth plate box overlay
          let pbs = s.plateBoxes[f];
          if (!pbs) {
            for (let df = 1; df <= 4 && !pbs; df++) {
              pbs = s.plateBoxes[f - df] || s.plateBoxes[f + df];
            }
          }
          for (const pb of pbs || []) {
            const [_tid, px1, py1, px2, py2, _dc, plabel] = pb;
            g.strokeStyle = "#facc15";
            g.lineWidth = 2.4;
            g.strokeRect(px1 * k, py1 * k, (px2 - px1) * k, (py2 - py1) * k);
            if (plabel) {
              g.font = "700 11px ui-monospace, monospace";
              const tw = g.measureText(plabel).width;
              const ly = Math.min(H - 4, py2 * k + 14);
              g.fillStyle = "rgba(9,9,11,0.85)";
              g.fillRect(px1 * k, ly - 11, tw + 8, 13);
              g.fillStyle = plabel === "UNREADABLE" ? "#fbbf24" : "#4ade80";
              g.fillText(plabel, px1 * k + 4, ly - 1);
            }
          }
        }

        if (s.line.length >= 2) {
          g.strokeStyle = "#facc15";
          g.lineWidth = 2.5;
          g.beginPath();
          g.moveTo(s.line[0] * W, s.line[1] * H);
          if (s.line.length === 4) g.lineTo(s.line[2] * W, s.line[3] * H);
          else g.arc(s.line[0] * W, s.line[1] * H, 4, 0, 7);
          g.stroke();
        }
      }
      raf = requestAnimationFrame(loop);
    };
    raf = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(raf);
  }, []);

  const select = (tid: number, jump: boolean) => {
    setSel(tid);
    setCmp(null);
    const c = TC.current[tid];
    if (c === "person") setTab("people");
    else if (VEH.includes(c)) setTab("vehicles");
    api(`/videos/${v.id}/tracks/${tid}`)
      .then((d) => {
        setDetail(d);
        if (jump && vd.current) vd.current.currentTime = d.first_t;
      })
      .catch(fail);
  };

  const seek = (s: number) => {
    if (vd.current) vd.current.currentTime = s;
  };

  const clickCanvas = (e: React.MouseEvent) => {
    const r = cv.current!.getBoundingClientRect();
    const x = (e.clientX - r.left) / r.width;
    const y = (e.clientY - r.top) / r.height;
    if (lineMode) {
      const nl = [...line, x, y];
      setLine(nl);
      if (nl.length === 4) setLineMode(false);
      return;
    }
    const f = Math.round(vd.current!.currentTime * v.fps);
    const px = x * v.width;
    const py = y * v.height;
    const hit = (dets[f] || [])
      .filter((d: any) => !hidden.has(d[1]) && px >= d[3] && px <= d[5] && py >= d[4] && py <= d[6])
      .sort((a: any, b: any) => (a[5] - a[3]) * (a[6] - a[4]) - (b[5] - b[3]) * (b[6] - b[4]))[0];
    if (hit) select(hit[0], false);
  };

  const upload = (f?: File) => {
    if (!f) return;
    const fd = new FormData();
    fd.append("file", f);
    setErr("");
    api("/videos", { method: "POST", body: fd })
      .then((x) => {
        refresh();
        open(x.id);
      })
      .catch(fail);
  };

  const removeUpload = (x: any, e: React.MouseEvent) => {
    e.stopPropagation();
    if (!window.confirm(`Permanently delete "${x.name}" and all its generated crops, plates, and records?`)) {
      return;
    }
    api(`/videos/${x.id}`, { method: "DELETE" })
      .then(() => {
        if (v?.id === x.id) {
          setV(null);
          setDets({});
          setTracks([]);
          setAn(null);
          setPlates([]);
        }
        refresh();
      })
      .catch(fail);
  };

  const start = () =>
    api(`/videos/${v.id}/analyze?imgsz=${imgsz}`, { method: "POST" })
      .then(() => {
        setV({ ...v, status: "processing", progress: 0 });
        setDets({});
        setTracks([]);
        setAn(null);
        setPlates([]);
      })
      .catch(fail);

  const loadX = (id: string, platesAllowed: boolean) => {
    api(`/videos/${id}/carried`).then(setCarried).catch(() => {});
    if (!platesAllowed) {
      setPlates([]);
      setPlateBoxes({});
      setPst(null);
      setPid(null);
      return;
    }
    api(`/videos/${id}/plates`)
      .then((ps) => {
        setPlates(ps);
        if (ps.length > 0) setPid((prev) => prev ?? ps[0].id);
      })
      .catch(() => {});
    api(`/videos/${id}/plate-boxes`)
      .then((pb) => setPlateBoxes(pb.frames || {}))
      .catch(() => setPlateBoxes({}));
    api(`/videos/${id}/plates/status`).then(setPst).catch(() => {});
  };

  useEffect(() => {
    if (v?.status === "done") loadX(v.id, v.plates_enabled !== false);
  }, [v?.id, v?.status, v?.plates_enabled]);

  useEffect(() => {
    if (!v || pst?.state !== "running") return;
    const i = setInterval(
      () =>
        api(`/videos/${v.id}/plates/status`)
          .then((s) => {
            setPst(s);
            if (s.state !== "running") {
              api(`/videos/${v.id}/plates`).then((ps) => {
                setPlates(ps);
                if (ps.length > 0) setPid(ps[0].id);
              });
            }
          })
          .catch(fail),
      1000
    );
    return () => clearInterval(i);
  }, [pst?.state, v?.id]);

  const scanPlates = (region: string, fallback: boolean) => {
    const qs = new URLSearchParams();
    if (region) qs.set("region", region);
    qs.set("fallback", fallback ? "true" : "false");
    api(`/videos/${v.id}/plates/scan?${qs.toString()}`, { method: "POST" })
      .then(() => setPst({ state: "running", progress: 0, stage: "Starting" }))
      .catch(fail);
  };

  const classes = Array.from(new Set(tracks.map((x) => x.cls)));
  const base = v ? `/api/videos/${v.id}` : "";
  const demoOnly = Boolean(sys?.demo_only);
  const people = tracks.filter((x) => x.cls === "person");
  const vehicles = tracks.filter((x) => VEH.includes(x.cls));
  const plateVehicles = tracks.filter((x) => ["car", "motorcycle", "bus", "truck"].includes(x.cls));

  const lowres = (x: any) =>
    !x || (x.cls === "person" ? x.max_w < 40 || x.max_h < 80 : x.max_w < 60 || x.max_h < 40);

  const segsOf = (tid: number) => {
    const out: number[][] = [];
    for (const p of TR.current[tid] || []) {
      const l = out[out.length - 1];
      if (l && p[0] - l[1] <= v.fps) l[1] = p[0];
      else out.push([p[0], p[0]]);
    }
    return out;
  };

  const thumb = (x: any) => (
    <button
      key={x.tid}
      onClick={() => select(x.tid, true)}
      className={`${card} text-left hover:border-zinc-700 ${sel === x.tid ? "border-sky-500" : ""}`}
    >
      <img
        loading="lazy"
        className="h-28 w-full rounded-md bg-black object-contain"
        src={`${base}/tracks/${x.tid}/crop`}
        onError={(e) => ((e.target as HTMLImageElement).style.visibility = "hidden")}
      />
      <div className="mt-1.5 text-xs font-medium">
        <span style={{ color: color(x.tid) }}>#{x.tid}</span> {x.cls}
      </div>
      <div className="text-[11px] text-zinc-500">
        {fmt(x.first_t)}–{fmt(x.last_t)} · {(x.max_conf * 100).toFixed(0)}%
      </div>
      {lowres(x) && <div className="text-[11px] text-amber-400">low resolution</div>}
    </button>
  );

  const timeline = (list: any[]) => (
    <div className={card}>
      <div className="mb-2 text-[11px] uppercase tracking-wide text-zinc-500">
        Appearance timeline (click any bar to jump)
      </div>
      <div className="space-y-1">
        {list.slice(0, 35).map((x) => (
          <div key={x.tid} className="flex items-center gap-2">
            <span className="w-10 text-xs font-medium" style={{ color: color(x.tid) }}>
              #{x.tid}
            </span>
            <div className="relative h-4 flex-1 rounded bg-zinc-800/60">
              {segsOf(x.tid).map((s, i) => (
                <div
                  key={i}
                  className="absolute top-0 h-4 cursor-pointer rounded-sm opacity-90 hover:opacity-100"
                  style={{
                    left: `${(s[0] / Math.max(1, v.frames)) * 100}%`,
                    width: `${Math.max(0.5, ((s[1] - s[0] + 1) / Math.max(1, v.frames)) * 100)}%`,
                    background: color(x.tid),
                  }}
                  onClick={() => {
                    select(x.tid, false);
                    seek(s[0] / v.fps);
                  }}
                />
              ))}
            </div>
          </div>
        ))}
      </div>
      {list.length > 35 && (
        <div className="mt-1.5 text-[11px] text-zinc-500">
          Showing first 35 of {list.length} tracks.
        </div>
      )}
    </div>
  );

  const own =
    tab === "overview" ||
    (tab === "people" && detail?.cls === "person") ||
    (tab === "vehicles" && VEH.includes(detail?.cls));

  const inspector =
    detail && detail.tid === sel && sel !== null && own ? (
      <div className={`${card} border-sky-500/40`}>
        <div className="mb-2 text-base font-semibold capitalize">
          {detail.cls} <span style={{ color: color(sel) }}>#{sel}</span>
        </div>
        {lowres(tracks.find((x) => x.tid === sel)) && (
          <div className="mb-3 rounded-lg border border-amber-800/70 bg-amber-950/50 p-2 text-xs text-amber-200">
            Low resolution in the footage. Enlarging only magnifies existing pixels.
          </div>
        )}
        <div className="grid gap-3 md:grid-cols-2">
          <div>
            <div className="mb-1 text-xs text-zinc-500">Enlarged crop</div>
            <img
              className="max-h-72 w-full rounded-lg bg-black object-contain"
              src={`${base}/tracks/${sel}/crop${cmp !== null ? `?frame=${cmp}` : ""}`}
            />
          </div>
          <div>
            <div className="mb-1 text-xs text-zinc-500">Context frame</div>
            <img
              className="max-h-72 w-full rounded-lg bg-black object-contain"
              src={`${base}/tracks/${sel}/frame${cmp !== null ? `?frame=${cmp}` : ""}`}
            />
          </div>
        </div>
        <div className="mt-3 grid gap-3 md:grid-cols-2">
          <div className="space-y-1 text-xs text-zinc-400">
            <div>
              First seen {fmt(detail.first_t)} · last seen {fmt(detail.last_t)} · visible{" "}
              {detail.visible_seconds.toFixed(1)}s
            </div>
            <div>
              Confidence max {(detail.max_conf * 100).toFixed(0)}% · avg{" "}
              {(detail.avg_conf * 100).toFixed(0)}% · {detail.frames} frames
            </div>
            <div>
              First box [{detail.first_box.join(", ")}] · last box [{detail.last_box.join(", ")}]
            </div>
            {cmp !== null && (
              <button className={btn} onClick={() => setCmp(null)}>
                Back to best frame
              </button>
            )}
            {v?.plates_enabled !== false && VEH.includes(detail.cls) && (
              <div className="pt-2">
                <div className="text-[11px] uppercase text-zinc-500">Number plate consensus</div>
                {plates
                  .filter((p) => p.tid === sel)
                  .map((p) => (
                    <div key={p.tid} className="mt-1 flex items-center gap-2">
                      <img className="h-8 rounded bg-black" src={`/api/plates/${p.id}/crop`} />
                      <button
                        className="text-sky-400 hover:underline"
                        onClick={() => {
                          setPid(p.id);
                          setTab("plates");
                        }}
                      >
                        {p.readable && p.text ? (
                          <span className="font-mono font-semibold text-zinc-100">{p.text}</span>
                        ) : (
                          "UNREADABLE"
                        )}
                      </button>
                      <span className="text-[11px] uppercase text-zinc-400">
                        {p.status} · {(p.ocr_conf * 100).toFixed(0)}%
                      </span>
                    </div>
                  ))}
                {!plates.some((p) => p.tid === sel) && (
                  <div className="mt-0.5 text-zinc-500">
                    No plate detected yet. Run a scan in the Number Plates tab.
                  </div>
                )}
              </div>
            )}
          </div>
          <div>
            <div className="mb-1 text-xs text-zinc-500">Movement trajectory</div>
            <svg
              viewBox={`0 0 ${v.width} ${v.height}`}
              className="w-full rounded-lg border border-zinc-800 bg-black"
              style={{ aspectRatio: `${v.width}/${v.height}` }}
            >
              <polyline
                fill="none"
                stroke={color(sel)}
                strokeWidth={Math.max(2, v.width / 180)}
                points={detail.trail.map((p: any) => `${p[0]},${p[1]}`).join(" ")}
              />
              <circle cx={detail.trail[0][0]} cy={detail.trail[0][1]} r={v.width / 85} fill="#4ade80" />
              <circle
                cx={detail.trail[detail.trail.length - 1][0]}
                cy={detail.trail[detail.trail.length - 1][1]}
                r={v.width / 85}
                fill="#f87171"
              />
            </svg>
          </div>
        </div>
      </div>
    ) : null;

  const platesEnabled = v?.plates_enabled !== false;
  const tabs: [string, string, any][] = [
    ["overview", "Overview & Analytics", LayoutDashboard],
    ["vehicles", `Vehicles (${vehicles.length})`, Car],
    ...(platesEnabled ? ([["plates", `Number Plates (${plates.length})`, ScanText]] as [string, string, any][]) : []),
    ["people", `People (${people.length})`, Users],
  ];

  return (
    <div className="min-h-screen bg-zinc-950 text-sm text-zinc-200 lg:grid lg:grid-cols-[260px_1fr]">
      <TryDemoModal
        demos={demos}
        open={demoModal}
        onClose={() => setDemoModal(false)}
        onSelect={(id, initTab) => open(id, initTab)}
      />

      <aside className="flex flex-col gap-3 border-b border-zinc-800/90 bg-zinc-950 p-4 lg:sticky lg:top-0 lg:h-screen lg:overflow-y-auto lg:border-b-0 lg:border-r">
        <div className="flex items-center justify-between">
          <div>
            <div className="text-lg font-bold tracking-tight text-zinc-100">
              VISION<span className="text-sky-400">X</span>
            </div>
            <div className="text-[11px] text-zinc-500">Traffic Intelligence & ANPR</div>
          </div>
          <span className="rounded-full border border-sky-500/30 bg-sky-500/10 px-2 py-0.5 text-[10px] font-semibold text-sky-300">
            v2.0
          </span>
        </div>

        <button
          className={`${btnPrimary} w-full justify-center py-2.5 text-xs`}
          onClick={() => setDemoModal(true)}
        >
          <Sparkles size={14} /> Try Demo
        </button>

        {!demoOnly && (
          <label className={`${btn} w-full cursor-pointer justify-center py-2`}>
            <Upload size={14} /> Upload Video
            <input
              type="file"
              accept="video/*"
              hidden
              onChange={(e) => upload(e.target.files?.[0])}
            />
          </label>
        )}

        {v?.status === "done" && (
          <nav className="flex flex-col gap-1 border-t border-zinc-800/80 pt-3">
            {tabs.map(([k, l, I]) => (
              <button
                key={k}
                className={`${btn} justify-start ${
                  tab === k ? "border-sky-500/70 bg-sky-500/10 text-sky-300" : ""
                }`}
                onClick={() => setTab(k)}
              >
                <I size={13} /> {l}
              </button>
            ))}
          </nav>
        )}

        <div className="mt-1 text-[11px] font-medium uppercase tracking-wider text-zinc-500">
          Curated Demos
        </div>
        <div className="space-y-1.5">
          {videos
            .filter((x) => x.is_demo)
            .map((x) => {
              const demo = demos.find((d) => d.video_id === x.id);
              return (
                <button
                  key={x.id}
                  onClick={() => open(x.id, demo?.default_tab || "overview")}
                  className={`w-full rounded-lg border p-2.5 text-left transition ${
                    v?.id === x.id
                      ? "border-sky-500/80 bg-zinc-900"
                      : "border-zinc-800/80 bg-zinc-900/40 hover:border-zinc-700"
                  }`}
                >
                  <div className="flex items-center justify-between gap-1">
                    <span className="truncate text-xs font-medium text-zinc-100">
                      {demo ? demo.title : x.name}
                    </span>
                    <span className="shrink-0 rounded bg-sky-500/15 px-1.5 py-0.5 text-[9px] font-semibold uppercase text-sky-300">
                      Demo
                    </span>
                  </div>
                  <div className="mt-0.5 text-[11px] text-zinc-500">
                    {demo?.subtitle ? `${demo.subtitle} · ` : ""}
                    {fmt(x.duration)} · {x.width}×{x.height}
                  </div>
                </button>
              );
            })}
        </div>

        {!demoOnly && (
          <>
            <div className="mt-2 text-[11px] font-medium uppercase tracking-wider text-zinc-500">
              My Local Uploads
            </div>
            <div className="space-y-1.5">
              {videos.filter((x) => !x.is_demo).length === 0 ? (
                <div className="rounded-lg border border-dashed border-zinc-800 p-2.5 text-[11px] text-zinc-500">
                  Private to this browser session. Upload a video above to analyze locally.
                </div>
              ) : (
                videos
                  .filter((x) => !x.is_demo)
                  .map((x) => (
                    <div
                      key={x.id}
                      onClick={() => open(x.id, "overview")}
                      role="button"
                      tabIndex={0}
                      className={`group flex cursor-pointer items-start justify-between gap-2 rounded-lg border p-2.5 text-left transition ${
                        v?.id === x.id
                          ? "border-sky-500/80 bg-zinc-900"
                          : "border-zinc-800/80 bg-zinc-900/40 hover:border-zinc-700"
                      }`}
                    >
                      <div className="min-w-0 flex-1">
                        <div className="truncate text-xs font-medium text-zinc-100">{x.name}</div>
                        <div className="mt-0.5 text-[11px] text-zinc-500">
                          {x.status} · {fmt(x.duration)} · {x.width}×{x.height}
                        </div>
                      </div>
                      <button
                        type="button"
                        onClick={(e) => removeUpload(x, e)}
                        title="Delete upload and all generated files"
                        className="shrink-0 rounded p-1 text-zinc-500 transition hover:bg-red-950/60 hover:text-red-400"
                        aria-label={`Delete ${x.name}`}
                      >
                        <Trash2 size={13} />
                      </button>
                    </div>
                  ))
              )}
            </div>
          </>
        )}

        {sys && (
          <div className="mt-auto border-t border-zinc-800/80 pt-3 text-[11px] text-zinc-500">
            <div className="flex items-center gap-1.5">
              <Cpu size={12} className="text-sky-400" />
              <span className="truncate">{sys.device || "CPU"}</span>
            </div>
            {sys.ocr_primary && (
              <div className="mt-0.5 truncate text-[10px] text-zinc-600">
                OCR: {sys.ocr_primary}
              </div>
            )}
          </div>
        )}
      </aside>

      <main className="min-w-0 space-y-4 p-4 lg:p-6">
        {err && (
          <div className="rounded-xl border border-red-800/80 bg-red-950/60 p-3 text-xs text-red-200">
            {err}
          </div>
        )}

        {!v && (
          <div className="mx-auto max-w-4xl space-y-6 py-8">
            <div className="rounded-2xl border border-zinc-800 bg-gradient-to-br from-zinc-900 via-zinc-950 to-sky-950/30 p-8">
              <div className="inline-flex items-center gap-1.5 rounded-full border border-sky-500/30 bg-sky-500/10 px-3 py-1 text-xs font-medium text-sky-300">
                <Sparkles size={13} /> Real-Time Computer Vision Pipeline
              </div>
              <h1 className="mt-4 text-3xl font-bold tracking-tight text-zinc-50">
                VisionX — Traffic Intelligence & Multi-Region ANPR
              </h1>
              <p className="mt-2 max-w-2xl text-sm leading-relaxed text-zinc-400">
                End-to-end video analysis powered by YOLO11, FPS-aware ByteTrack, confidence-voted
                vehicle classification, directional flow analytics, and multi-frame Indian +
                international license plate recognition.
              </p>
              <div className="mt-6 flex flex-wrap gap-3">
                <button
                  className={`${btnPrimary} px-4 py-2.5 text-sm`}
                  onClick={() => setDemoModal(true)}
                >
                  <Sparkles size={15} /> Try Interactive Demos
                </button>
                {!demoOnly && (
                  <label className={`${btn} cursor-pointer px-4 py-2.5 text-sm`}>
                    <Upload size={15} /> Upload Your Own Video
                    <input
                      type="file"
                      accept="video/*"
                      hidden
                      onChange={(e) => upload(e.target.files?.[0])}
                    />
                  </label>
                )}
              </div>
            </div>

            <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
              {[
                ["Object Detection", "YOLO11 detection across cars, bikes, buses, trucks, and pedestrians."],
                ["Multi-Object Tracking", "FPS-scaled ByteTrack with majority class voting to prevent ID switches."],
                ["Number Plate OCR", "Quality-scored multi-frame crops, fast-plate-ocr, and regional consensus."],
                ["Traffic Analytics", "Jitter-free counting lines, movement heatmaps, and per-second flow charts."],
              ].map(([title, desc]) => (
                <div key={title} className={card}>
                  <div className="font-semibold text-zinc-100">{title}</div>
                  <p className="mt-1 text-xs leading-relaxed text-zinc-400">{desc}</p>
                </div>
              ))}
            </div>
          </div>
        )}

        {v && (
          <>
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h1 className="text-lg font-semibold text-zinc-100">
                  {demos.find((d) => d.video_id === v.id)?.title || v.name}
                </h1>
                <div className="text-xs text-zinc-500">
                  {fmt(v.duration)} · {v.width}×{v.height} · {v.fps.toFixed(1)} fps · {v.frames} frames
                  {v.device ? ` · ${v.device}` : ""}
                </div>
              </div>
              <div className="flex flex-wrap items-center gap-2">
                {!demoOnly && (
                  <>
                    <select
                      className="rounded-lg border border-zinc-700 bg-zinc-900 px-2 py-1.5 text-xs"
                      value={imgsz}
                      onChange={(e) => setImgsz(+e.target.value)}
                    >
                      {[416, 640, 960].map((n) => (
                        <option key={n} value={n}>
                          Size {n}px
                        </option>
                      ))}
                    </select>
                    <button
                      className={btnPrimary}
                      disabled={v.status === "processing"}
                      onClick={start}
                    >
                      {v.status === "done" ? "Re-analyse" : "Start analysis"}
                    </button>
                  </>
                )}
                {v.status === "done" && (
                  <a className={btn} href={`/api/videos/${v.id}/annotated`}>
                    <Download size={13} /> Annotated MP4
                  </a>
                )}
              </div>
            </div>

            {v.status === "processing" && (
              <div className="h-2 overflow-hidden rounded-full bg-zinc-800">
                <div
                  className="h-full bg-sky-500 transition-all"
                  style={{ width: `${Math.round(v.progress * 100)}%` }}
                />
              </div>
            )}

            {v.status === "failed" && (
              <div className="rounded-xl border border-red-800/80 bg-red-950/60 p-3 text-xs text-red-200">
                Analysis failed: {v.error}
              </div>
            )}

            <div
              className="relative mx-auto w-full overflow-hidden rounded-xl border border-zinc-800 bg-black shadow-lg"
              style={{
                aspectRatio: `${v.width}/${v.height}`,
                maxWidth: `calc(68vh * ${v.width / v.height})`,
              }}
            >
              <video
                ref={vd}
                src={`/api/videos/${v.id}/file`}
                className="block h-full w-full"
                onLoadedMetadata={(e) => {
                  e.currentTarget.playbackRate = speed;
                }}
                onTimeUpdate={(e) => setT(e.currentTarget.currentTime)}
                onPlay={() => setPlaying(true)}
                onPause={() => setPlaying(false)}
                onError={() =>
                  setErr("This browser could not play the video stream. Try downloading the Annotated MP4.")
                }
              />
              {heat && (
                <img
                  src={`/api/videos/${v.id}/heatmap.png`}
                  className="pointer-events-none absolute inset-0 h-full w-full object-fill opacity-70"
                />
              )}
              <canvas
                ref={cv}
                onClick={clickCanvas}
                className={`absolute left-0 top-0 ${
                  lineMode ? "cursor-crosshair" : "cursor-pointer"
                }`}
              />
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <button
                className={btn}
                onClick={() => (playing ? vd.current?.pause() : vd.current?.play())}
              >
                {playing ? <Pause size={13} /> : <Play size={13} />}
                {playing ? "Pause" : "Play"}
              </button>
              <input
                type="range"
                className="min-w-40 flex-1 accent-sky-400"
                min={0}
                max={v.duration}
                step={0.04}
                value={t}
                onChange={(e) => seek(+e.target.value)}
              />
              <span className="w-24 text-right font-mono text-xs text-zinc-400">
                {fmt(t)} / {fmt(v.duration)}
              </span>
              {[0.25, 0.5, 0.75, 1, 1.25, 1.5, 2].map((s) => (
                <button
                  key={s}
                  className={`${btn} ${
                    speed === s ? "border-sky-500 bg-sky-500/15 text-sky-300" : ""
                  }`}
                  onClick={() => {
                    setSpeed(s);
                    if (vd.current) vd.current.playbackRate = s;
                  }}
                >
                  {s}x
                </button>
              ))}
            </div>

            {v.status === "done" && (
              <div className="flex flex-wrap items-center gap-2">
                <button className={btn} onClick={() => setBoxes(!boxes)}>
                  <Square size={12} /> Boxes {boxes ? "on" : "off"}
                </button>
                {platesEnabled && (
                  <button
                    className={`${btn} ${
                      showPlateBoxes ? "border-amber-500/70 text-amber-300" : ""
                    }`}
                    onClick={() => setShowPlateBoxes(!showPlateBoxes)}
                  >
                    <ScanText size={12} /> Plates {showPlateBoxes ? "on" : "off"}
                  </button>
                )}
                <button className={btn} onClick={() => setTrails(!trails)}>
                  <Route size={12} /> Trails {trails ? "on" : "off"}
                </button>
                <button className={btn} onClick={() => setHeat(!heat)}>
                  <Flame size={12} /> Heatmap {heat ? "on" : "off"}
                </button>
                <button
                  className={`${btn} ${lineMode ? "border-amber-400 text-amber-300" : ""}`}
                  onClick={() => {
                    setLine([]);
                    setLineMode(true);
                  }}
                >
                  <Crosshair size={12} /> {lineMode ? "Click 2 points…" : "Counting line"}
                </button>
                {classes.map((c) => (
                  <button
                    key={c}
                    className={`${btn} ${
                      hidden.has(c) ? "opacity-40" : "border-sky-600/70 text-sky-200"
                    }`}
                    onClick={() => {
                      const n = new Set(hidden);
                      n.has(c) ? n.delete(c) : n.add(c);
                      setHidden(n);
                    }}
                  >
                    <Eye size={12} /> {c}
                  </button>
                ))}
              </div>
            )}

            {v.status === "done" && (
              <>
                <div className="flex flex-wrap gap-1.5 border-b border-zinc-800 pb-2">
                  {tabs.map(([k, l, I]) => (
                    <button
                      key={k}
                      className={`${btn} ${
                        tab === k ? "border-sky-500 bg-sky-500/10 text-sky-300" : ""
                      }`}
                      onClick={() => setTab(k)}
                    >
                      <I size={13} /> {l}
                    </button>
                  ))}
                </div>

                {tab === "overview" && (
                  <div className="space-y-4">
                    {inspector}
                    <AnalyticsPanel an={an} />
                    <div className="text-xs font-medium uppercase tracking-wide text-zinc-500">
                      Detected objects ({tracks.filter((x) => !hidden.has(x.cls)).length})
                    </div>
                    <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-3 md:grid-cols-4 xl:grid-cols-6">
                      {tracks
                        .filter((x) => !hidden.has(x.cls))
                        .slice(0, 120)
                        .map(thumb)}
                    </div>
                  </div>
                )}

                {tab === "vehicles" && (
                  <div className="space-y-4">
                    <div className="grid grid-cols-2 gap-3 sm:grid-cols-5">
                      {[
                        ["All vehicles", vehicles.length],
                        ...["car", "motorcycle", "bus", "truck"].map((c) => [
                          c,
                          vehicles.filter((x) => x.cls === c).length,
                        ]),
                      ].map(([k, x]) => (
                        <div key={k as string} className={card}>
                          <div className="text-[11px] uppercase text-zinc-500">{k}</div>
                          <div className="mt-1 text-2xl font-semibold">{x}</div>
                        </div>
                      ))}
                    </div>
                    {inspector}
                    {vehicles.length > 0 && timeline(vehicles)}
                    <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-3 md:grid-cols-4 xl:grid-cols-6">
                      {vehicles.slice(0, 120).map(thumb)}
                    </div>
                  </div>
                )}

                {platesEnabled && tab === "plates" && (
                  <PlatesPanel
                    v={v}
                    vehicles={plateVehicles}
                    plates={plates}
                    pst={pst}
                    pid={pid}
                    setPid={setPid}
                    demoOnly={demoOnly}
                    onScan={scanPlates}
                    onSeek={seek}
                    onOpenVehicle={(tid) => select(tid, true)}
                  />
                )}

                {tab === "people" && (
                  <div className="space-y-4">
                    <div className="grid grid-cols-3 gap-3">
                      <div className={card}>
                        <div className="text-[11px] uppercase text-zinc-500">Unique people</div>
                        <div className="mt-1 text-2xl font-semibold">{people.length}</div>
                      </div>
                      <div className={card}>
                        <div className="text-[11px] uppercase text-zinc-500">Clearly visible</div>
                        <div className="mt-1 text-2xl font-semibold">
                          {people.filter((x) => !lowres(x)).length}
                        </div>
                      </div>
                      <div className={card}>
                        <div className="text-[11px] uppercase text-zinc-500">
                          With carried items
                        </div>
                        <div className="mt-1 text-2xl font-semibold">
                          {new Set(carried.map((c) => c.person)).size}
                        </div>
                      </div>
                    </div>
                    {inspector}
                    {people.length > 0 && timeline(people)}
                    <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-3 md:grid-cols-4 xl:grid-cols-6">
                      {people.slice(0, 120).map(thumb)}
                    </div>
                  </div>
                )}
              </>
            )}
          </>
        )}
      </main>
    </div>
  );
}
