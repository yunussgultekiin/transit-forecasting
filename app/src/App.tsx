import { useCallback, useEffect, useState } from "react";
import { predictCrowd, type PredictionResult } from "./services/api";
import { busLines, getLineColor } from "./data/busData";
import BusForm from "./components/BusForm";
import InfoCards from "./components/InfoCards";
import PredictionCard from "./components/PredictionCard";
import { MapComponent } from "./components/MapComponent";
import './index.css'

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
    setResult(null);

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

  const handlePredict = () => {
    void runPrediction();
  };

  useEffect(() => {
    if (!selectedLine || !selectedBoardingStop) return;

    const intervalId = window.setInterval(() => {
      void runPrediction();
    }, 30000);

    return () => {
      window.clearInterval(intervalId);
    };
  }, [selectedLine, selectedBoardingStop, runPrediction]);

  return (
    <div className="min-h-screen bg-slate-50 p-4 sm:p-5 lg:h-screen lg:overflow-hidden lg:p-6">
      <div className="mx-auto grid max-w-7xl gap-4 lg:h-full lg:grid-cols-[360px_minmax(0,1fr)]">
        <aside className="space-y-4 lg:overflow-y-auto lg:pr-1">
          <section className="rounded-[28px] border border-slate-200 bg-white p-6 shadow-sm">
            <div className="mb-6">
              <p className="text-sm font-semibold uppercase tracking-[0.18em] text-slate-500">
                Sivas Bus Intelligence
              </p>
              <h1 className="mt-3 text-3xl font-semibold tracking-tight text-slate-900">
                Route prediction dashboard
              </h1>
              <p className="mt-3 text-sm leading-6 text-slate-600">
                Select a line and boarding stop to preview crowding, weather and next bus information.
              </p>
            </div>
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
          </section>

          {result && (
            <section className="rounded-[28px] border border-slate-200 bg-white p-6 shadow-sm">
              <PredictionCard
                result={result}
                lineText={selectedLine ? `${selectedLine.number} · ${selectedLine.route}` : "-"}
                stopText={selectedLine?.stops.find((stop) => stop.id === selectedBoardingStop)?.name ?? "-"}
              />
            </section>
          )}
        </aside>

        <main className="flex min-h-0 flex-col gap-4 lg:overflow-hidden">
          <section className="rounded-[28px] border border-slate-200 bg-white p-6 shadow-sm">
            <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
              <div>
                <h2 className="text-xl font-semibold text-slate-900">Live route overview</h2>
                <p className="mt-2 text-sm text-slate-600">
                  The map updates when a route and boarding stop are selected.
                </p>
              </div>

              {selectedLine && (
                <div className="inline-flex items-center gap-3 rounded-3xl border border-slate-200 bg-slate-50 px-4 py-2 text-sm text-slate-700">
                  <span className="h-3.5 w-3.5 rounded-full" style={{ backgroundColor: lineColor }} />
                  <span>{selectedLine.number}</span>
                </div>
              )}
            </div>

            {result ? (
              <InfoCards result={result} />
            ) : (
              <div className="mt-6 rounded-3xl border border-dashed border-slate-200 bg-slate-50 p-6 text-sm text-slate-500">
                Predictions will appear here after you select a route and boarding stop.
              </div>
            )}
          </section>

          <section className="min-h-[380px] flex-1 rounded-[28px] overflow-hidden bg-white shadow-sm">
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
