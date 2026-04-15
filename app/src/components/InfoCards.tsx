import type { PredictionResult } from "../services/api";

type InfoCardsProps = {
  result: PredictionResult;
};

function InfoCards({ result }: InfoCardsProps) {
  const cardClass =
    "rounded-2xl border border-slate-200 bg-white p-4 shadow-sm";

  return (
    <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-5">
      <div className={cardClass}>
        <div className="text-sm text-slate-500">Hour</div>
        <div className="mt-1 text-xl font-bold text-slate-800">
          {result.hour}
        </div>
      </div>

      <div className={cardClass}>
        <div className="text-sm text-slate-500">Delay</div>
        <div className="mt-1 text-xl font-bold text-slate-800">
          {result.predictedDelayMin.toFixed(2)} min
        </div>
      </div>

      <div className={cardClass}>
        <div className="text-sm text-slate-500">Weather</div>
        <div className="mt-1 text-xl font-bold text-slate-800">
          {result.weather}
        </div>
      </div>

      <div className={cardClass}>
        <div className="text-sm text-slate-500">Traffic</div>
        <div className="mt-1 text-xl font-bold text-slate-800">
          {result.traffic}
        </div>
      </div>

      <div className={cardClass}>
        <div className="text-sm text-slate-500">Next Bus</div>
        <div className="mt-1 text-xl font-bold text-slate-800">
          {result.nextBusMinutes} min
        </div>
      </div>
    </div>
  );
}

export default InfoCards;