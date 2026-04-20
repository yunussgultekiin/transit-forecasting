import type { PredictionResult } from "../services/api";

type PredictionCardProps = {
  result: PredictionResult;
};

function PredictionCard({ result }: PredictionCardProps) {
  const summary = result.explanations[0]?.summary?.trim() || result.advice;

  return (
    <div className="h-full">
      <div className="h-full overflow-y-auto rounded-xl border border-sky-100 bg-sky-50 px-4 py-4">
        <div className="mb-2 text-sm font-semibold text-sky-700">
          Prediction summary
        </div>

        <p className="text-sm leading-6 text-slate-600">{summary}</p>

        {result.nextArrivals && result.nextArrivals.length > 0 && (
          <div className="mt-5 border-t border-sky-200/60 pt-4">
            <h4 className="mb-3 text-xs font-bold uppercase tracking-wider text-sky-700">
              Next Arrivals
            </h4>
            <div className="flex flex-col gap-2.5">
              {result.nextArrivals.map((arrival, idx) => (
                <div key={idx} className="flex items-center justify-between rounded-lg bg-white/60 px-3 py-2 border border-sky-100/50">
                  <span className="text-sm font-semibold text-slate-700">
                    {arrival.clockLabel}
                  </span>
                  <span className="inline-flex items-center rounded-md bg-white px-2 py-1 text-xs font-bold text-sky-600 shadow-sm ring-1 ring-inset ring-sky-200">
                    {arrival.etaLabel}
                  </span>
                </div>
              ))}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

export default PredictionCard;