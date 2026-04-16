import type { PredictionResult } from "../services/api";

type InfoCardsProps = {
  result: PredictionResult;
};

function InfoCards({ result }: InfoCardsProps) {
  return (
    <div className="mt-3 grid grid-cols-2 gap-2 sm:grid-cols-3 lg:grid-cols-5">
      <Card label="Hour" value={result.hour} />
      <Card
        label="Delay"
        value={result.delayText}
        valueClass={
          result.predictedDelayMin <= 0.1
            ? "text-emerald-600"
            : result.predictedDelayMin <= 3
            ? "text-amber-600"
            : "text-red-600"
        }
      />
      <Card label="Weather" value={result.weather} />
      <Card
        label="Traffic"
        value={result.traffic}
        valueClass={
          result.traffic === "Low"
            ? "text-emerald-600"
            : result.traffic === "Moderate"
            ? "text-amber-600"
            : "text-red-600"
        }
      />
      <Card label="Next Bus" value={`${result.nextBusMinutes} min`} />
    </div>
  );
}

function Card({
  label,
  value,
  valueClass = "text-slate-800",
}: {
  label: string;
  value: string;
  valueClass?: string;
}) {
  return (
    <div className="rounded-xl border border-slate-100 bg-slate-50 px-3 py-2.5">
      <div className="text-xs text-slate-400 font-medium">{label}</div>
      <div className={`mt-0.5 text-sm font-bold truncate ${valueClass}`}>
        {value}
      </div>
    </div>
  );
}

export default InfoCards;