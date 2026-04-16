import type { PredictionResult } from "../services/api";

type PredictionCardProps = {
  result: PredictionResult;
  lineText: string;
  stopText: string;
};

const crowdIcon = (category: string) =>
  category === "Available" ? "🟢" : category === "Crowded" ? "🟡" : "🔴";

function PredictionCard({ result, lineText, stopText }: PredictionCardProps) {
  return (
    <div className="space-y-3">
      {/* Top – crowd count + badge */}
      <div
        className="rounded-xl px-4 py-3 flex items-center justify-between gap-3"
        style={{
          backgroundColor: result.bgColor,
          border: `1px solid ${result.borderColor}`,
        }}
      >
        <div>
          <div className="text-xs text-slate-500 font-medium mb-0.5">
            Estimated waiting
          </div>
          <div className="text-2xl font-bold text-slate-800">
            {result.peopleCount} people
          </div>
        </div>
        <div className="text-right shrink-0">
          <span
            className="inline-flex items-center gap-1.5 rounded-full bg-white/80 px-3 py-1 text-xs font-semibold text-slate-700"
            style={{ border: `1px solid ${result.borderColor}` }}
          >
            {crowdIcon(result.category)} {result.category}
          </span>
        </div>
      </div>

      {/* Route info */}
      <div className="grid grid-cols-2 gap-2 text-xs">
        <div className="rounded-xl bg-slate-50 border border-slate-100 px-3 py-2">
          <div className="text-slate-400 font-medium mb-0.5">Line</div>
          <div className="font-semibold text-slate-700 truncate">{lineText}</div>
        </div>
        <div className="rounded-xl bg-slate-50 border border-slate-100 px-3 py-2">
          <div className="text-slate-400 font-medium mb-0.5">Stop</div>
          <div className="font-semibold text-slate-700 truncate">{stopText}</div>
        </div>
      </div>

      {/* Delay */}
      <div className="rounded-xl bg-slate-50 border border-slate-100 px-3 py-2 flex items-center justify-between text-xs">
        <span className="text-slate-400 font-medium">Predicted delay</span>
        <span
          className={`font-bold text-sm ${
            result.predictedDelayMin <= 0.1
              ? "text-emerald-600"
              : result.predictedDelayMin <= 3
              ? "text-amber-600"
              : "text-red-600"
          }`}
        >
          {result.delayText}
        </span>
      </div>

      {/* Advice */}
      <div className="rounded-xl bg-sky-50 border border-sky-100 px-3 py-3">
        <div className="text-xs font-semibold text-sky-700 mb-1.5 flex items-center gap-1">
          💡 Recommendation
        </div>
        <p className="text-xs leading-5 text-slate-600">{result.advice}</p>
      </div>

      {/* Next arrivals */}
      <div className="rounded-xl bg-slate-50 border border-slate-100 px-3 py-2">
        <div className="text-xs font-semibold text-slate-600 mb-1.5">
          🚌 Next arrivals
        </div>
        <div className="flex gap-2">
          {result.nextArrivals.map((arrival, idx) => (
            <div
              key={idx}
              className="flex-1 rounded-lg bg-white border border-slate-200 px-2 py-1.5 text-center"
            >
              <div className="text-xs font-bold text-slate-800">
                {arrival.clockLabel}
              </div>
              <div className="text-xs text-sky-600 mt-0.5">{arrival.etaLabel}</div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}

export default PredictionCard;