import { useState } from "react";
import type { BusLine } from "../data/busData";
import type { PredictionResult } from "../services/api";

type MapLegendProps = {
  selectedLine?: BusLine;
  result: PredictionResult | null;
  lineColor: string;
};

const trafficLevels = [
  { label: "Low", color: "#22C55E", description: "Smooth traffic" },
  { label: "Medium", color: "#F59E0B", description: "Moderate delays" },
  { label: "High", color: "#EF4444", description: "Heavy congestion" },
];

export default function MapLegend({ selectedLine, result, lineColor }: MapLegendProps) {
  const [isOpen, setIsOpen] = useState(false);

  return (
    <div className="absolute left-4 top-4 z-20">
      <button
        type="button"
        onClick={() => setIsOpen((current) => !current)}
        className="inline-flex items-center justify-center rounded-full border border-slate-200 bg-white px-3 py-2 text-sm font-semibold text-slate-700 shadow-sm transition hover:bg-slate-100"
      >
        {isOpen ? "Close info" : "Show info"}
      </button>

      {isOpen && (
        <div className="mt-3 w-72 rounded-3xl border border-slate-200 bg-white/95 p-4 shadow-lg backdrop-blur-sm">
          <div className="mb-4 flex items-center justify-between gap-3">
            <div>
              <p className="text-xs font-semibold uppercase tracking-[0.24em] text-slate-500">
                Map legend
              </p>
              <p className="mt-2 text-sm font-semibold text-slate-900">
                {selectedLine ? `${selectedLine.number} · ${selectedLine.route}` : "Choose a line"}
              </p>
            </div>
            <span
              className="h-3.5 w-3.5 rounded-full"
              style={{ backgroundColor: lineColor }}
            />
          </div>

          <div className="space-y-3">
            {trafficLevels.map((item) => (
              <div key={item.label} className="flex items-center gap-3 rounded-2xl border border-slate-200 bg-slate-50 px-3 py-2">
                <span className="h-3.5 w-3.5 rounded-full" style={{ backgroundColor: item.color }} />
                <div className="text-sm">
                  <div className="font-semibold text-slate-900">{item.label}</div>
                  <div className="text-xs text-slate-500">{item.description}</div>
                </div>
              </div>
            ))}
          </div>

          {result && (
            <div className="mt-4 rounded-3xl border border-slate-200 bg-slate-50 p-3 text-sm text-slate-700">
              <div className="font-semibold text-slate-900">Live status</div>
              <div className="mt-3 space-y-2">
                <div className="flex items-center justify-between">
                  <span>Traffic</span>
                  <span className="font-semibold">{result.traffic}</span>
                </div>
                <div className="flex items-center justify-between">
                  <span>Weather</span>
                  <span className="font-semibold">{result.weather}</span>
                </div>
                <div className="flex items-center justify-between">
                  <span>Next bus</span>
                  <span className="font-semibold">{result.nextBusMinutes} min</span>
                </div>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
