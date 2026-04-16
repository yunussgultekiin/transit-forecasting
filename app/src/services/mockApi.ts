import type { NextArrival, PredictionResult } from "./api";

type PredictPayload = {
  lineId: string;
  stopId: string;
  stopSequence: number;
};

const clamp = (value: number, min: number, max: number): number =>
  Math.max(min, Math.min(max, value));

const formatDelayText = (delayMin: number): string => {
  if (delayMin <= 0.1) return "On time";
  return `~${Math.max(1, Math.round(delayMin))} min`;
};

const buildNextArrivals = (minutesToNextBus: number): NextArrival[] => {
  const now = new Date();
  return [0, 1, 2].map((slot) => {
    const etaMinutes = minutesToNextBus + slot * 6;
    const arrivalTime = new Date(now.getTime() + etaMinutes * 60_000);
    return {
      clockLabel: arrivalTime.toLocaleTimeString([], {
        hour: "2-digit",
        minute: "2-digit",
      }),
      etaLabel: slot === 0 ? `${etaMinutes} min` : `+${etaMinutes} min`,
    };
  });
};

const buildFriendlyAdvice = (
  crowd: number,
  delayMin: number,
  traffic: string,
  weather: string,
  nextBusMinutes: number
): string => {
  const sentences: string[] = [];
  const trafficLow = traffic.toLowerCase();
  const weatherLow = weather.toLowerCase();

  if (crowd <= 15) {
    sentences.push("The bus is expected to be comfortable and uncrowded.");
  } else if (crowd <= 30) {
    sentences.push(
      `Around ${crowd} passengers are expected at this stop — it will be moderately busy.`
    );
  } else {
    sentences.push(
      `High crowding is expected (~${crowd} passengers). The bus may be very full when it arrives.`
    );
  }

  if (delayMin <= 0.5) {
    sentences.push("The bus is running on schedule.");
  } else if (delayMin <= 3) {
    sentences.push(
      `A minor delay of about ${Math.round(delayMin)} minute${Math.round(delayMin) !== 1 ? "s" : ""} is expected.`
    );
  } else {
    const causes: string[] = [];
    if (trafficLow === "high" || trafficLow === "congested") {
      causes.push(`${trafficLow} traffic`);
    }
    if (
      weatherLow !== "clear" &&
      weatherLow !== "partly cloudy" &&
      weatherLow !== "partly_cloudy"
    ) {
      causes.push(`${weatherLow.replace("_", " ")} weather`);
    }
    const causeStr =
      causes.length > 0 ? ` likely caused by ${causes.join(" and ")}` : "";
    sentences.push(
      `A delay of around ${Math.round(delayMin)} minutes is expected${causeStr}.`
    );
  }

  if (crowd > 30 && nextBusMinutes <= 8) {
    sentences.push(
      `If the bus is too full, the next one arrives in just ${nextBusMinutes} min.`
    );
  } else if (crowd > 30 && delayMin > 3) {
    sentences.push(
      "Consider allowing extra travel time or checking if an alternative route is available."
    );
  } else if (crowd <= 15 && delayMin <= 1) {
    sentences.push("This is a good time to travel on this route.");
  } else if (
    (trafficLow === "high" || trafficLow === "congested") &&
    nextBusMinutes <= 10
  ) {
    sentences.push(
      `Despite the traffic, the next bus is only ${nextBusMinutes} min away.`
    );
  }

  return sentences.join(" ");
};

const buildPrediction = (payload: PredictPayload): PredictionResult => {
  const now = new Date();
  const hour = now.getHours();
  const isPeak = (hour >= 7 && hour <= 9) || (hour >= 17 && hour <= 19);
  const lineBoost = Number(payload.lineId.replace("L0", "")) || 1;

  const peopleCount = Math.round(
    clamp(
      (isPeak ? 18 : 10) + payload.stopSequence * 2.6 + lineBoost * 2.4,
      4,
      58
    )
  );

  const predictedDelayMin = Number(
    clamp(
      (isPeak ? 2.2 : 0.8) + payload.stopSequence * 0.25 + lineBoost * 0.35,
      0,
      18
    ).toFixed(2)
  );

  const category =
    peopleCount <= 15
      ? "Available"
      : peopleCount <= 30
      ? "Crowded"
      : "Very Crowded";
  const bgColor =
    peopleCount <= 15 ? "#f0fdf4" : peopleCount <= 30 ? "#fff7ed" : "#fef2f2";
  const borderColor =
    peopleCount <= 15
      ? "#bbf7d0"
      : peopleCount <= 30
      ? "#fdba74"
      : "#fca5a5";

  const traffic =
    predictedDelayMin < 2
      ? "Low"
      : predictedDelayMin < 5
      ? "Moderate"
      : predictedDelayMin < 8
      ? "High"
      : "Congested";

  const weather =
    hour >= 18 ? "Cloudy" : hour >= 12 ? "Clear" : "Partly Cloudy";

  const nextBusMinutes = Math.max(
    2,
    Math.round((isPeak ? 7 : 4) + (payload.stopSequence % 5))
  );

  const advice = buildFriendlyAdvice(
    peopleCount,
    predictedDelayMin,
    traffic,
    weather,
    nextBusMinutes
  );

  return {
    peopleCount,
    predictedDelayMin,
    delayText: formatDelayText(predictedDelayMin),
    category,
    bgColor,
    borderColor,
    advice,
    hour: now.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
    weather,
    traffic,
    nextBusMinutes,
    nextArrivals: buildNextArrivals(nextBusMinutes),
    confidenceScore: peopleCount > 35 ? 0.72 : 0.84,
  };
};

export const predictCrowdMock = async (
  payload: PredictPayload
): Promise<PredictionResult> => {
  return new Promise((resolve) => {
    setTimeout(() => resolve(buildPrediction(payload)), 900);
  });
};