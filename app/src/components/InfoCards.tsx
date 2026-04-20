import { Users, Clock, Timer, Cloud, Gauge, BusFront } from "lucide-react";
import type { PredictionResult } from "../services/api";

type InfoCardsProps = {
  result: PredictionResult;
};

function InfoCards({ result }: InfoCardsProps) {
  return (
    <div className="mt-3 grid grid-cols-2 gap-2 sm:grid-cols-3 lg:grid-cols-6">
      <Card
        label="Waiting"
        value={`~${result.peopleCount}`}
        sub="people"
        icon={Users}
        accent="#6366f1"
      />
      <Card
        label="Hour"
        value={result.hour}
        icon={Clock}
        accent="#0ea5e9"
      />
      <Card
        label="Delay"
        value={result.delayText}
        icon={Timer}
        accent={
          result.predictedDelayMin <= 0.1
            ? "#22c55e"
            : result.predictedDelayMin <= 3
            ? "#f59e0b"
            : "#ef4444"
        }
        valueClass={
          result.predictedDelayMin <= 0.1
            ? "text-emerald-600"
            : result.predictedDelayMin <= 3
            ? "text-amber-600"
            : "text-red-600"
        }
      />
      <Card
        label="Weather"
        value={result.weather}
        icon={Cloud}
        accent="#64748b"
      />
      <Card
        label="Traffic"
        value={result.traffic}
        icon={Gauge}
        accent={
          result.traffic === "Low"
            ? "#22c55e"
            : result.traffic === "Moderate"
            ? "#f59e0b"
            : "#ef4444"
        }
        valueClass={
          result.traffic === "Low"
            ? "text-emerald-600"
            : result.traffic === "Moderate"
            ? "text-amber-600"
            : "text-red-600"
        }
      />
      <Card
        label="Next Bus"
        value={`${result.nextBusMinutes}`}
        sub="min"
        icon={BusFront}
        accent="#0ea5e9"
      />
    </div>
  );
}

type CardProps = {
  label: string;
  value: string;
  sub?: string;
  valueClass?: string;
  icon: React.ElementType;
  accent: string;
};

function Card({ label, value, sub, valueClass = "text-slate-800", icon: Icon, accent }: CardProps) {
  return (
    <div className="relative overflow-hidden rounded-xl border border-slate-100 bg-white px-3 py-3 shadow-sm transition-shadow hover:shadow-md">
      {/* Colored top accent bar */}
      <div
        className="absolute inset-x-0 top-0 h-[3px]"
        style={{ backgroundColor: accent }}
      />

      {/* Icon + label */}
      <div className="mt-0.5 flex items-center gap-1.5 mb-2">
        <div
          className="flex items-center justify-center rounded-md p-1"
          style={{ backgroundColor: accent + "18" }}
        >
          <Icon className="w-3 h-3" style={{ color: accent }} strokeWidth={2.2} />
        </div>
        <span className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">
          {label}
        </span>
      </div>

      {/* Value */}
      <div className="flex items-baseline gap-1">
        <span className={`text-base font-bold leading-none ${valueClass}`}>{value}</span>
        {sub && (
          <span className="text-[11px] font-medium text-slate-400">{sub}</span>
        )}
      </div>
    </div>
  );
}

export default InfoCards;