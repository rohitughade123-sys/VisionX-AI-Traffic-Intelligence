import {
  Bar,
  BarChart,
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { card, fmt } from "../api";

export default function AnalyticsPanel({ an }: { an: any }) {
  if (!an || an.total_detections === 0) return null;

  return (
    <div className="space-y-3">
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-5">
        {[
          ["Total detections", an.total_detections.toLocaleString()],
          ["Unique tracks", an.unique_tracks],
          ["Vehicles", an.vehicles],
          ["People", an.people],
          [
            "Peak density",
            an.peak_second !== null && an.peak_second !== undefined
              ? `${an.peak_objects} @ ${fmt(an.peak_second)}`
              : "—",
          ],
        ].map(([k, val]) => (
          <div key={k as string} className={card}>
            <div className="text-[11px] uppercase tracking-wide text-zinc-500">{k}</div>
            <div className="mt-1 text-2xl font-semibold text-zinc-100">{val}</div>
          </div>
        ))}
      </div>

      <div className="grid gap-3 lg:grid-cols-2">
        <div className={`${card} h-64`}>
          <div className="mb-2 text-xs font-medium text-zinc-400">
            Unique tracks by object class (confidence-voted)
          </div>
          <ResponsiveContainer width="100%" height="88%">
            <BarChart data={an.by_class}>
              <CartesianGrid stroke="#27272a" strokeDasharray="3 3" vertical={false} />
              <XAxis dataKey="cls" stroke="#71717a" fontSize={11} />
              <YAxis stroke="#71717a" fontSize={11} allowDecimals={false} />
              <Tooltip
                contentStyle={{
                  background: "#09090b",
                  border: "1px solid #3f3f46",
                  borderRadius: "8px",
                  fontSize: "12px",
                }}
              />
              <Bar dataKey="tracks" fill="#38bdf8" radius={[4, 4, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>

        <div className={`${card} h-64`}>
          <div className="mb-2 text-xs font-medium text-zinc-400">
            Active objects, vehicles & people per second
          </div>
          <ResponsiveContainer width="100%" height="88%">
            <LineChart data={an.timeline}>
              <CartesianGrid stroke="#27272a" strokeDasharray="3 3" />
              <XAxis dataKey="s" stroke="#71717a" fontSize={11} tickFormatter={(v) => `${v}s`} />
              <YAxis stroke="#71717a" fontSize={11} allowDecimals={false} />
              <Tooltip
                contentStyle={{
                  background: "#09090b",
                  border: "1px solid #3f3f46",
                  borderRadius: "8px",
                  fontSize: "12px",
                }}
              />
              <Line dataKey="objects" name="All" stroke="#38bdf8" strokeWidth={2} dot={false} />
              <Line dataKey="vehicles" name="Vehicles" stroke="#fb923c" strokeWidth={2} dot={false} />
              <Line dataKey="people" name="People" stroke="#4ade80" strokeWidth={2} dot={false} />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </div>

      <div className={card}>
        <div className="mb-1 flex flex-wrap items-center justify-between gap-2">
          <div className="text-xs font-medium text-zinc-400">
            Counting line crossings (jitter-filtered with hysteresis band)
          </div>
          {an.line_totals && (
            <div className="flex gap-3 text-xs font-semibold">
              <span className="text-emerald-400">Entry (In): {an.line_totals.in}</span>
              <span className="text-rose-400">Exit (Out): {an.line_totals.out}</span>
            </div>
          )}
        </div>
        {an.line ? (
          Object.keys(an.line).length ? (
            <div className="mt-2 flex flex-wrap gap-2">
              {Object.entries(an.line).map(([c, x]: any) => (
                <div
                  key={c}
                  className="rounded-lg border border-zinc-800 bg-zinc-950 px-2.5 py-1 text-xs"
                >
                  <span className="font-medium capitalize text-zinc-200">{c}</span>:{" "}
                  <span className="text-emerald-400">in {x.in}</span> ·{" "}
                  <span className="text-rose-400">out {x.out}</span>
                </div>
              ))}
            </div>
          ) : (
            <div className="text-xs text-zinc-500">No crossings detected across the drawn line.</div>
          )
        ) : (
          <div className="text-xs text-zinc-500">
            Click “Counting line” above the player and click two points on the road to measure
            directional flow.
          </div>
        )}
      </div>
    </div>
  );
}
