import axios from "axios";
import { predictCrowdMock } from "./mockApi";

export const api = axios.create({
  baseURL: import.meta.env.VITE_API_URL || "/api",
});

type PredictPayload = {
  lineId: string;
  stopId: string;
  stopSequence: number;
};

export type PredictionResult = {
  peopleCount: number;
  predictedDelayMin: number;
  category: string;
  bgColor: string;
  borderColor: string;
  advice: string;
  hour: string;
  weather: string;
  traffic: string;
  nextBusMinutes: number;
};

export const predictCrowd = async (
  payload: PredictPayload
): Promise<PredictionResult> => {
  if (import.meta.env.VITE_USE_MOCK === "true") {
    return predictCrowdMock(payload);
  }

  const [crowdResponse, arrivalResponse] = await Promise.all([
    api.post<{ predicted_passengers_waiting: number }>("/crowd/", {
      line_id: payload.lineId,
      stop_id: payload.stopId,
      event_time: new Date().toISOString(),
    }),
    api.post<{ predicted_delay_min: number }>("/arrival/", {
      line_id: payload.lineId,
      stop_id: payload.stopId,
      event_time: new Date().toISOString(),
    }),
  ]);

  const peopleCount = Math.max(
    0,
    Math.round(crowdResponse.data.predicted_passengers_waiting)
  );
  const predictedDelayMin = Number(arrivalResponse.data.predicted_delay_min.toFixed(2));
  const category =
    peopleCount <= 15 ? "Available" : peopleCount <= 30 ? "Crowded" : "Very Crowded";
  const bgColor = peopleCount <= 15 ? "#f0fdf4" : peopleCount <= 30 ? "#fff7ed" : "#fef2f2";
  const borderColor = peopleCount <= 15 ? "#bbf7d0" : peopleCount <= 30 ? "#fdba74" : "#fca5a5";
  const traffic =
    predictedDelayMin < 2 ? "Low" : predictedDelayMin < 5 ? "Medium" : "High";
  const nextBusMinutes = Math.max(1, Math.round(6 + predictedDelayMin));
  const advice =
    peopleCount <= 15
      ? "The stop looks comfortable now. Boarding the bus should be easier."
      : peopleCount <= 30
      ? "There is some crowding. Standing room may be likely."
      : "The stop looks very crowded. Waiting a bit may be more reasonable.";

  return {
    peopleCount,
    predictedDelayMin,
    category,
    bgColor,
    borderColor,
    advice,
    hour: "Now",
    weather: "Operational",
    traffic,
    nextBusMinutes,
  };
};
