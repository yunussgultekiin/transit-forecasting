import type { PredictionResult } from "./api";

type PredictPayload = {
  lineId: string;
  stopId: string;
  stopSequence: number;
};

const hourOptions = ["08:00", "09:30", "12:15", "17:45", "19:10"];
const weatherOptions = ["Sunny", "Cloudy", "Rainy"];
const trafficOptions = ["Low", "Medium", "High"];

const buildPrediction = (payload: PredictPayload): PredictionResult => {
  let peopleCount = payload.stopSequence * 3;

  if (payload.lineId === "L01") peopleCount += 6;
  if (payload.lineId === "L02") peopleCount += 10;
  if (payload.lineId === "L03") peopleCount += 4;
  if (payload.lineId === "L04") peopleCount += 8;
  if (payload.lineId === "L05") peopleCount += 12;

  peopleCount = Math.min(50, peopleCount);

  const category =
    peopleCount <= 15 ? "Available" : peopleCount <= 30 ? "Crowded" : "Very Crowded";
  const bgColor = peopleCount <= 15 ? "#f0fdf4" : peopleCount <= 30 ? "#fff7ed" : "#fef2f2";
  const borderColor = peopleCount <= 15 ? "#bbf7d0" : peopleCount <= 30 ? "#fdba74" : "#fca5a5";
  const advice =
    peopleCount <= 15
      ? "The stop looks comfortable now. Boarding the bus should be easier."
      : peopleCount <= 30
      ? "There is some crowding. Standing room may be likely."
      : "The stop looks very crowded. Waiting a bit may be more reasonable.";

  const hour = hourOptions[payload.stopSequence % hourOptions.length];
  const weather = weatherOptions[payload.stopSequence % weatherOptions.length];
  const traffic = trafficOptions[payload.stopSequence % trafficOptions.length];
  const nextBusMinutes = (payload.stopSequence % 7) + 3;

  return {
    peopleCount,
    predictedDelayMin: Number((payload.stopSequence / 6).toFixed(2)),
    category,
    bgColor,
    borderColor,
    advice,
    hour,
    weather,
    traffic,
    nextBusMinutes,
  };
};

export const predictCrowdMock = async (
  payload: PredictPayload
): Promise<PredictionResult> => {
  return new Promise((resolve) => {
    setTimeout(() => {
      resolve(buildPrediction(payload));
    }, 1200);
  });
};
