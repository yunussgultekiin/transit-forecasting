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

type TrafficLevel = "low" | "moderate" | "high" | "congested";

export type NextArrival = {
  clockLabel: string;
  etaLabel: string;
};

type ApiNextArrival = {
  clockLabel?: string;
  clock_label?: string;
  etaLabel?: string;
  eta_label?: string;
};

type UnifiedPredictionApiResponse = {
  predictedDelayMin?: number;
  predicted_delay_min?: number;
  predictedPassengersWaiting?: number;
  predicted_passengers_waiting?: number;
  nextArrivals?: ApiNextArrival[];
  next_arrivals?: ApiNextArrival[];
  inputSnapshot?: {
    eventTime?: string;
    event_time?: string;
    trafficLevel?: string;
    traffic_level?: string;
    weatherCondition?: string;
    weather_condition?: string;
    minutesToNextBus?: number;
    minutes_to_next_bus?: number;
  };
  input_snapshot?: {
    eventTime?: string;
    event_time?: string;
    trafficLevel?: string;
    traffic_level?: string;
    weatherCondition?: string;
    weather_condition?: string;
    minutesToNextBus?: number;
    minutes_to_next_bus?: number;
  };
  metadata?: {
    advice?: string;
    confidenceScore?: number;
    confidence_score?: number;
  };
};

export type PredictionResult = {
  peopleCount: number;
  predictedDelayMin: number;
  delayText: string;
  category: string;
  bgColor: string;
  borderColor: string;
  advice: string;
  hour: string;
  weather: string;
  traffic: string;
  nextBusMinutes: number;
  nextArrivals: NextArrival[];
  confidenceScore?: number;
};

const clamp = (value: number, min: number, max: number): number =>
  Math.max(min, Math.min(max, value));

const toTitleCase = (value: string): string =>
  value.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());

const formatHourLabel = (isoString?: string): string => {
  if (!isoString) return "Now";
  const date = new Date(isoString);
  if (Number.isNaN(date.getTime())) return "Now";
  return date.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
};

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

const parseApiNextArrivals = (
  nextArrivals?: ApiNextArrival[]
): NextArrival[] | null => {
  if (!nextArrivals || nextArrivals.length === 0) {
    return null;
  }

  const parsed = nextArrivals
    .map((item) => {
      const clockLabel = item.clockLabel ?? item.clock_label;
      const etaLabel = item.etaLabel ?? item.eta_label;

      if (!clockLabel || !etaLabel) {
        return null;
      }

      return {
        clockLabel,
        etaLabel,
      };
    })
    .filter((item): item is NextArrival => item !== null);

  return parsed.length > 0 ? parsed : null;
};

/**
 * Generates a human-friendly, passenger-facing advice string.
 * This completely replaces the technical SHAP text returned by the backend.
 */
const generateFriendlyAdvice = (
  crowd: number,
  delayMin: number,
  traffic: string,
  weather: string,
  nextBusMinutes: number
): string => {
  const sentences: string[] = [];
  const trafficLow = traffic.toLowerCase();
  const weatherLow = weather.toLowerCase();

  // ── Crowding sentence ───────────────────────────────────────────────────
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

  // ── Delay sentence ──────────────────────────────────────────────────────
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

  // ── Actionable tip ──────────────────────────────────────────────────────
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

const buildDemoOverrides = (payload: PredictPayload) => {
  const now = new Date();
  const hour = now.getHours();
  const isPeak = (hour >= 7 && hour <= 9) || (hour >= 17 && hour <= 19);
  const lineBoost = Number(payload.lineId.replace("L0", "")) || 1;
  const stopFactor = payload.stopSequence;

  const departureDelayMin = Number(
    clamp(
      (isPeak ? 2.4 : 0.9) + stopFactor * 0.22 + lineBoost * 0.35,
      0,
      18
    ).toFixed(2)
  );
  const minutesToNextBus = Number(
    clamp(
      (isPeak ? 8 : 5) + (stopFactor % 5) + lineBoost * 0.4,
      2,
      16
    ).toFixed(2)
  );
  const avgOccupancyPct = Number(
    clamp(
      (isPeak ? 58 : 34) + stopFactor * 2.8 + lineBoost * 3.5,
      10,
      98
    ).toFixed(2)
  );

  let trafficLevel: TrafficLevel = "low";
  if (isPeak && stopFactor >= 8) trafficLevel = "congested";
  else if (isPeak || stopFactor >= 6) trafficLevel = "high";
  else if (stopFactor >= 3) trafficLevel = "moderate";

  const speedFactor =
    trafficLevel === "congested"
      ? 0.42
      : trafficLevel === "high"
      ? 0.58
      : trafficLevel === "moderate"
      ? 0.76
      : 0.92;

  const weatherCondition =
    hour >= 18 ? "cloudy" : hour >= 12 ? "clear" : "partly_cloudy";
  const temperatureC = hour >= 18 ? 11 : hour >= 12 ? 16 : 8;

  return {
    departure_delay_min: departureDelayMin,
    minutes_to_next_bus: minutesToNextBus,
    avg_occupancy_pct: avgOccupancyPct,
    headway_pressure: Number((minutesToNextBus / 3.5).toFixed(2)),
    traffic_level: trafficLevel,
    speed_factor: speedFactor,
    temperature_c: temperatureC,
    feels_like_c: temperatureC - 1.2,
    precipitation_mm: weatherCondition === "cloudy" ? 0.6 : 0,
    wind_speed_kmh: weatherCondition === "cloudy" ? 17 : 9,
    humidity_pct: weatherCondition === "cloudy" ? 71 : 48,
    weather_condition: weatherCondition,
    weather_severity: weatherCondition === "cloudy" ? 1.4 : 0.4,
  };
};

const mapPredictionToUi = (
  data: UnifiedPredictionApiResponse
): PredictionResult => {
  const predictedPassengersWaiting = Math.max(
    0,
    Math.round(
      data.predictedPassengersWaiting ?? data.predicted_passengers_waiting ?? 0
    )
  );

  const predictedDelayMin = Number(
    (data.predictedDelayMin ?? data.predicted_delay_min ?? 0).toFixed(2)
  );

  const inputSnapshot = data.inputSnapshot ?? data.input_snapshot;
  const rawTraffic =
    inputSnapshot?.trafficLevel ??
    inputSnapshot?.traffic_level ??
    "moderate";
  const rawWeather =
    inputSnapshot?.weatherCondition ??
    inputSnapshot?.weather_condition ??
    "clear";
  const nextBusMinutes = Math.max(
    1,
    Math.round(
      inputSnapshot?.minutesToNextBus ?? inputSnapshot?.minutes_to_next_bus ?? 6
    )
  );
  const nextArrivals =
    parseApiNextArrivals(data.nextArrivals ?? data.next_arrivals) ??
    buildNextArrivals(nextBusMinutes);

  const category =
    predictedPassengersWaiting <= 15
      ? "Available"
      : predictedPassengersWaiting <= 30
      ? "Crowded"
      : "Very Crowded";

  const bgColor =
    predictedPassengersWaiting <= 15
      ? "#f0fdf4"
      : predictedPassengersWaiting <= 30
      ? "#fff7ed"
      : "#fef2f2";

  const borderColor =
    predictedPassengersWaiting <= 15
      ? "#bbf7d0"
      : predictedPassengersWaiting <= 30
      ? "#fdba74"
      : "#fca5a5";

  // NOTE: We intentionally ignore data.metadata?.advice because
  // the backend returns technical SHAP text that is not suitable for passengers.
  const advice = generateFriendlyAdvice(
    predictedPassengersWaiting,
    predictedDelayMin,
    rawTraffic,
    rawWeather,
    nextBusMinutes
  );

  return {
    peopleCount: predictedPassengersWaiting,
    predictedDelayMin,
    delayText: formatDelayText(predictedDelayMin),
    category,
    bgColor,
    borderColor,
    advice,
    hour: formatHourLabel(inputSnapshot?.eventTime ?? inputSnapshot?.event_time),
    weather: toTitleCase(String(rawWeather)),
    traffic: toTitleCase(String(rawTraffic)),
    nextBusMinutes,
    nextArrivals,
    confidenceScore:
      data.metadata?.confidenceScore ?? data.metadata?.confidence_score,
  };
};

export const predictCrowd = async (
  payload: PredictPayload
): Promise<PredictionResult> => {
  if (import.meta.env.VITE_USE_MOCK === "true") {
    return predictCrowdMock(payload);
  }

  const response = await api.post<UnifiedPredictionApiResponse>("/predict", {
    line_id: payload.lineId,
    stop_id: payload.stopId,
    event_time: new Date().toISOString(),
    live_overrides: buildDemoOverrides(payload),
  });

  return mapPredictionToUi(response.data);
};