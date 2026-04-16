import type { BusLine } from "../data/busData";

type BusFormProps = {
  busLines: BusLine[];
  selectedLineId: string;
  selectedBoardingStop: string;
  selectedLine?: BusLine;
  isLoading: boolean;
  onLineChange: (value: string) => void;
  onStopChange: (value: string) => void;
  onPredict: () => void;
};

function BusForm({
  busLines,
  selectedLineId,
  selectedBoardingStop,
  selectedLine,
  isLoading,
  onLineChange,
  onStopChange,
  onPredict,
}: BusFormProps) {
  return (
    <div className="space-y-5">
      <div>
        <label className="block text-sm font-semibold text-slate-700">
          Select Bus Line
        </label>
        <select
          value={selectedLineId}
          onChange={(e) => onLineChange(e.target.value)}
          className="mt-3 w-full rounded-3xl border border-slate-300 bg-white px-4 py-3 text-sm text-slate-800 outline-none transition focus:border-sky-500 focus:ring-2 focus:ring-sky-200"
        >
          <option value="">Choose a line</option>
          {busLines.map((line) => (
            <option key={line.id} value={line.id}>
              {line.number} - {line.route}
            </option>
          ))}
        </select>
      </div>

      <div>
        <label className="block text-sm font-semibold text-slate-700">
          Select Boarding Stop
        </label>
        <select
          value={selectedBoardingStop}
          onChange={(e) => onStopChange(e.target.value)}
          disabled={!selectedLine}
          className="mt-3 w-full rounded-3xl border border-slate-300 bg-white px-4 py-3 text-sm text-slate-800 outline-none transition focus:border-sky-500 focus:ring-2 focus:ring-sky-200 disabled:cursor-not-allowed disabled:bg-slate-100"
        >
          <option value="">Choose a stop</option>
          {selectedLine?.stops.map((stop) => (
            <option key={stop.id} value={stop.id}>
              {stop.name}
            </option>
          ))}
        </select>
      </div>

      <button
        onClick={onPredict}
        disabled={!selectedLineId || !selectedBoardingStop || isLoading}
        className="w-full rounded-3xl bg-sky-600 px-4 py-3 text-sm font-semibold text-white transition hover:bg-sky-700 disabled:cursor-not-allowed disabled:bg-slate-300"
      >
        {isLoading ? "Checking bus status..." : "Check Bus Status"}
      </button>
    </div>
  );
}

export default BusForm;
