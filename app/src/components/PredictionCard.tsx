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
      </div>
    </div>
  );
}

export default PredictionCard;