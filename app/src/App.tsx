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
    const selectedStop = selectedLine.stops.find((stop) => stop.id === selectedBoardingStop);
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
    <div className="min-h-screen lg:h-screen lg:overflow-hidden bg-slate-100 p-3 lg:p-4">
      <div className="mx-auto max-w-7xl h-full grid gap-3 lg:grid-cols-[320px_minmax(0,1fr)] lg:h-full">

        {/* ── Sidebar ── */}
        <aside className="flex flex-col gap-3 lg:self-start lg:h-full lg:overflow-hidden">

          {/* Header + form card */}
          <section className="rounded-2xl border border-slate-200 bg-white shadow-sm shrink-0 overflow-hidden">
            {/* Colored top strip */}
            <div className="h-1 w-full" style={{ backgroundColor: lineColor, transition: "background-color 0.4s" }} />
            <div className="p-5">
              <p className="text-[10px] font-bold uppercase tracking-[0.22em] text-slate-400">
                Sivas Bus Intelligence
              </p>
              <h1 className="mt-2 text-2xl font-bold tracking-tight text-slate-900">
                Route prediction
              </h1>
              <p className="mt-1.5 text-sm leading-5 text-slate-500">
                Select a line and stop to preview crowding and arrival forecasts.
              </p>
              <div className="mt-5">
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
            </div>
          </section>

          {/* Prediction summary card */}
          {result && (
            <section className="rounded-2xl border border-slate-200 bg-white shadow-sm lg:flex-1 lg:min-h-0 overflow-hidden">
              <div className="h-1 w-full" style={{ backgroundColor: lineColor, transition: "background-color 0.4s" }} />
              <div className="p-5 h-full">
                <PredictionCard result={result} />
              </div>
            </section>
          )}
        </aside>

        {/* ── Main content ── */}
        <main className="flex flex-col gap-3 lg:min-h-0 lg:overflow-hidden">

          {/* Live route overview card */}
          <section className="rounded-2xl border border-slate-200 bg-white shadow-sm shrink-0 overflow-hidden">
            <div className="h-1 w-full" style={{ backgroundColor: lineColor, transition: "background-color 0.4s" }} />
            <div className="px-4 pt-4 pb-4">
              <div className="flex items-center justify-between gap-3">
                <div>
                  <h2 className="text-base font-bold text-slate-900">
                    Live route overview
                  </h2>
                  <p className="text-xs text-slate-400 mt-0.5">
                    Updates when a route and stop are selected.
                  </p>
                </div>
                {selectedLine && (
                  <div
                    className="inline-flex items-center gap-2 rounded-full border px-3 py-1.5 text-xs font-semibold"
                    style={{
                      borderColor: lineColor + "40",
                      backgroundColor: lineColor + "0e",
                      color: lineColor,
                    }}
                  >
                    <span
                      className="h-2 w-2 rounded-full"
                      style={{ backgroundColor: lineColor }}
                    />
                    {selectedLine.number}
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
            </div>
          </section>

          {/* Map card */}
          <section className="min-h-[360px] lg:flex-1 lg:min-h-0 rounded-2xl overflow-hidden bg-white shadow-sm border border-slate-200">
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