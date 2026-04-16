import { useCallback, useEffect, useState } from "react";
import { predictCrowd, type PredictionResult } from "./services/api";
import { busLines, getLineColor } from "./data/busData";
import BusForm from "./components/BusForm";
import InfoCards from "./components/InfoCards";
import PredictionCard from "./components/PredictionCard";
import { MapComponent } from "./components/MapComponent";
import "./index.css";

function App() {
  const [selectedLineId, setSelectedLineId] = useState("");
  const [selectedBoardingStop, setSelectedBoardingStop] = useState("");
  const [result, setResult] = useState<PredictionResult | null>(null);
  const [isLoading, setIsLoading] = useState(false);

  const selectedLine = busLines.find((line) => line.id === selectedLineId);
  const lineColor = selectedLine ? getLineColor(selectedLine.id) : "#2563eb";

  const handleLineChange = (value: string) => {
    setSelectedLineId(value);
    setSelectedBoardingStop("");
    setResult(null);
  };

  const handleStopChange = (value: string) => {
    setSelectedBoardingStop(value);
    setResult(null);
  };

  const runPrediction = useCallback(async () => {
    if (!selectedLine || !selectedBoardingStop) return;
    const selectedStop = selectedLine.stops.find(
      (stop) => stop.id === selectedBoardingStop
    );
    if (!selectedStop) return;
    setIsLoading(true);
    try {
      const prediction = await predictCrowd({
        lineId: selectedLine.id,
        stopId: selectedStop.id,
        stopSequence: selectedStop.sequence,
      });
      setResult(prediction);
    } catch (error) {
      console.error("Prediction failed:", error);
    } finally {
      setIsLoading(false);
    }
  }, [selectedLine, selectedBoardingStop]);

  const handlePredict = () => void runPrediction();

  useEffect(() => {
    if (!selectedLine || !selectedBoardingStop) return;
    const intervalId = window.setInterval(() => void runPrediction(), 30000);
    return () => window.clearInterval(intervalId);
  }, [selectedLine, selectedBoardingStop, runPrediction]);

  return (
    <div className="min-h-screen lg:h-screen lg:overflow-hidden bg-slate-50 p-3 lg:p-4">
      <div className="mx-auto max-w-7xl h-full grid gap-3 lg:grid-cols-[320px_minmax(0,1fr)] lg:h-full">

        {/* ── Sidebar ── */}
        <aside className="flex flex-col gap-3 lg:overflow-y-auto lg:min-h-0">

          {/* Header + Form */}
          <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm shrink-0">
            <p className="text-xs font-semibold uppercase tracking-widest text-slate-400">
              Sivas Bus Intelligence
            </p>
            <h1 className="mt-2 text-2xl font-semibold tracking-tight text-slate-900">
              Route prediction
            </h1>
            <p className="mt-1.5 text-sm leading-5 text-slate-500">
              Select a line and stop to preview crowding and arrival forecasts.
            </p>
            <div className="mt-4">
              <BusForm
                busLines={busLines}
                selectedLineId={selectedLineId}
                selectedBoardingStop={selectedBoardingStop}
                selectedLine={selectedLine}
                isLoading={isLoading}
                onLineChange={handleLineChange}
                onStopChange={handleStopChange}
                onPredict={handlePredict}
              />
            </div>
          </section>

          {/* Prediction card */}
          {result && (
            <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm shrink-0">
              <PredictionCard
                result={result}
                lineText={
                  selectedLine
                    ? `${selectedLine.number} · ${selectedLine.route}`
                    : "-"
                }
                stopText={
                  selectedLine?.stops.find(
                    (stop) => stop.id === selectedBoardingStop
                  )?.name ?? "-"
                }
              />
            </section>
          )}
        </aside>

        {/* ── Main ── */}
        <main className="flex flex-col gap-3 lg:min-h-0 lg:overflow-hidden">

          {/* Info cards + overview header */}
          <section className="rounded-2xl border border-slate-200 bg-white p-4 shadow-sm shrink-0">
            <div className="flex items-center justify-between gap-3">
              <div>
                <h2 className="text-base font-semibold text-slate-900">
                  Live route overview
                </h2>
                <p className="text-xs text-slate-500 mt-0.5">
                  Updates when a route and stop are selected.
                </p>
              </div>
              {selectedLine && (
                <div className="inline-flex items-center gap-2 rounded-full border border-slate-200 bg-slate-50 px-3 py-1.5 text-xs text-slate-700">
                  <span
                    className="h-2.5 w-2.5 rounded-full"
                    style={{ backgroundColor: lineColor }}
                  />
                  <span>{selectedLine.number}</span>
                </div>
              )}
            </div>

            {result ? (
              <InfoCards result={result} />
            ) : (
              <div className="mt-3 rounded-xl border border-dashed border-slate-200 bg-slate-50 p-4 text-xs text-slate-400">
                Predictions will appear here after you select a route and stop.
              </div>
            )}
          </section>

          {/* Map – fills remaining height */}
          <section className="min-h-[360px] lg:flex-1 lg:min-h-0 rounded-2xl overflow-hidden bg-white shadow-sm">
            <MapComponent
              selectedLineId={selectedLineId}
              selectedBoardingStop={selectedBoardingStop}
              result={result}
              selectedLine={selectedLine}
              lineColor={lineColor}
            />
          </section>
        </main>
      </div>
    </div>
  );
}

export default App;