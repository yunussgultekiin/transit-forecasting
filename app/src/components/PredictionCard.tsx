import type { PredictionResult } from "../services/api";

type PredictionCardProps = {
  result: PredictionResult;
  lineText: string;
  stopText: string;
};

function PredictionCard({
  result,
  lineText,
  stopText,
}: PredictionCardProps) {
  return (
    <div
      className="mt-6 rounded-2xl p-5"
      style={{
        backgroundColor: result.bgColor,
        border: `1px solid ${result.borderColor}`,
      }}
    >
      <div className="mb-2 text-sm text-slate-600">Estimated Crowding Result</div>

      <h2 className="mb-2 text-3xl font-bold text-slate-800">
        {result.peopleCount} people
      </h2>

      <div
        className="mb-4 inline-block rounded-full bg-white px-3 py-1 font-semibold text-slate-800"
        style={{ border: `1px solid ${result.borderColor}` }}
      >
        {result.category}
      </div>

      <div className="space-y-2 text-slate-700">
        <div>
          <strong>Line:</strong> {lineText}
        </div>
        <div>
          <strong>Stop:</strong> {stopText}
        </div>
        <div>
          <strong>Predicted Delay:</strong> {result.predictedDelayMin.toFixed(2)} min
        </div>
      </div>

      <div className="mt-4 rounded-xl bg-white/70 p-4 text-slate-800">
        <strong>Advice:</strong> {result.advice}
      </div>
    </div>
  );
}

export default PredictionCard;