import axios from "axios";
import { predictCrowdMock } from "./mockApi";

export const api = axios.create({
  baseURL: import.meta.env.VITE_API_URL || "",
});

type PredictPayload = {
  lineId: string;
  stopId: string;
  stopSequence: number;
};

export type PredictionResult = {
  peopleCount: number;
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
  if (import.meta.env.DEV || import.meta.env.VITE_USE_MOCK === "true") {
    return predictCrowdMock(payload);
  }

  const response = await api.post<PredictionResult>("/predict", payload);
  return response.data;
};
