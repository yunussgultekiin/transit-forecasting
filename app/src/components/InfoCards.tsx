import type { ExplanationSummary, PredictionResult } from "../services/api";

type InfoCardsProps = {
  result: PredictionResult;
};

function InfoCards({ result }: InfoCardsProps) {
  const delayHint = findExplanationSummary(result.explanations, [
    "delay explanation",
    "arrival",
  ]);

  const waitingHint = findExplanationSummary(result.explanations, [
    "waiting demand explanation",
    "crowd estimation",
    "crowd_estimation",
  ]);

  return (
    <div className="mt-3 grid grid-cols-2 gap-2 sm:grid-cols-3 lg:grid-cols-6">
      <Card
        label="Estimated waiting"
        value={`~${result.peopleCount} people`}
        hint={waitingHint}
      />
      <Card label="Hour" value={result.hour} />
      <Card
        label="Delay"
        value={result.delayText}
        hint={delayHint}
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

function findExplanationSummary(
  explanations: ExplanationSummary[],
  keywords: string[]
): string | undefined {
  const normalizedKeywords = keywords.map((item) => item.toLowerCase());

  const exactMatch = explanations.find((item) => {
    const haystack = `${item.title} ${item.modelName} ${item.modelLabel}`.toLowerCase();
    return normalizedKeywords.some((keyword) => haystack.includes(keyword));
  });

  return exactMatch?.summary;
}

function Card({
  label,
  value,
  valueClass = "text-slate-800",
  hint,
}: {
  label: string;
  value: string;
  valueClass?: string;
  hint?: string;
}) {
  return (
    <div className="min-h-[104px] rounded-xl border border-slate-100 bg-slate-50 px-3 py-2.5">
      <div className="text-xs font-medium text-slate-400">{label}</div>
      <div className={`mt-0.5 text-sm font-bold ${valueClass}`}>{value}</div>
      {hint ? (
        <div className="mt-1 text-[11px] leading-4 text-slate-500">{hint}</div>
      ) : null}
    </div>
  );
}

export default InfoCards;