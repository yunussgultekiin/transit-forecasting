import axios from "axios";
import { buildDemoOverrides } from "./demoOverrides";

export const api = axios.create({
  baseURL: import.meta.env.VITE_API_URL || "/api",
});

type PredictPayload = {
  lineId: string;
  stopId: string;
  stopSequence: number;
};

export type NextArrival = {
  clockLabel: string;
  etaLabel: string;
};

export type ExplanationDriver = {
  label: string;
  effect: string;
  reason: string;
  value?: number | string | null;
};

export type ExplanationSummary = {
  modelName: string;
  modelLabel: string;
  title: string;
  summary: string;
  keyDrivers: ExplanationDriver[];
};

export type PredictionResult = {
  peopleCount: number;
  predictedDelayMin: number;
  delayText: string;
  category: string;
  crowdingLevel: CrowdingLevel;
  bgColor: string;
  borderColor: string;
  advice: string;
  hour: string;
  weather: string;
  traffic: string;
  nextBusMinutes: number;
  nextArrivals: NextArrival[];
  confidenceScore?: number;
  explanations: ExplanationSummary[];
};

type CrowdingLevel = "low" | "medium" | "high";

type ApiNextArrival = {
  clockLabel?: string;
  clock_label?: string;
  etaLabel?: string;
  eta_label?: string;
};

type ApiFeatureAttribution = {
  featureKey?: string;
  feature_key?: string;
  featureLabel?: string;
  feature_label?: string;
  impact?: number;
  direction?: string;
  value?: number | string | null;
};

type ApiExplanationDriver = {
  label?: string;
  effect?: string;
  reason?: string;
  value?: number | string | null;
};

type ApiExplanationSummary = {
  modelName?: string;
  model_name?: string;
  modelLabel?: string;
  model_label?: string;
  title?: string;
  summary?: string;
  keyDrivers?: ApiExplanationDriver[];
  key_drivers?: ApiExplanationDriver[];
  topFeatures?: ApiFeatureAttribution[];
  top_features?: ApiFeatureAttribution[];
  uiText?: string;
  ui_text?: string;
};

type UnifiedPredictionApiResponse = {
  predictedDelayMin?: number;
  predicted_delay_min?: number;
  predictedPassengersWaiting?: number;
  predicted_passengers_waiting?: number;
  predictedCrowdingLevel?: string;
  predicted_crowding_level?: string;
  nextArrivals?: ApiNextArrival[];
  next_arrivals?: ApiNextArrival[];
  inputSnapshot?: InputSnapshotFields;
  input_snapshot?: InputSnapshotFields;
  metadata?: {
    advice?: string;
    confidenceScore?: number;
    confidence_score?: number;
  };
  explanations?: ApiExplanationSummary[];
};

type InputSnapshotFields = {
  lineId?: string;
  stopId?: string;
  eventTime?: string;
  event_time?: string;
  hourOfDay?: number;
  hour_of_day?: number;
  trafficLevel?: string;
  traffic_level?: string;
  weatherCondition?: string;
  weather_condition?: string;
  temperatureC?: number;
  temperature_c?: number;
  precipitationMm?: number;
  precipitation_mm?: number;
  departureDelayMin?: number;
  departure_delay_min?: number;
  minutesToNextBus?: number;
  minutes_to_next_bus?: number;
  avgOccupancyPct?: number;
  avg_occupancy_pct?: number;
};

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
      clockLabel: arrivalTime.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
      etaLabel: slot === 0 ? `${etaMinutes} min` : `+${etaMinutes} min`,
    };
  });
};

const parseApiNextArrivals = (nextArrivals?: ApiNextArrival[]): NextArrival[] | null => {
  if (!nextArrivals || nextArrivals.length === 0) return null;
  const parsed = nextArrivals
    .map((item) => {
      const clockLabel = item.clockLabel ?? item.clock_label;
      const etaLabel = item.etaLabel ?? item.eta_label;
      if (!clockLabel || !etaLabel) return null;
      return { clockLabel, etaLabel };
    })
    .filter((item): item is NextArrival => item !== null);
  return parsed.length > 0 ? parsed : null;
};

const directionToEffect = (direction?: string): string => {
  const normalized = String(direction ?? "").toLowerCase();
  if (normalized === "increases") return "higher";
  if (normalized === "decreases") return "lower";
  return "neutral";
};

const buildExplanationTitle = (modelName: string, modelLabel: string): string => {
  const name = modelName.toLowerCase();
  if (name.includes("arrival")) return "Delay explanation";
  if (name.includes("crowd_estimation") || name.includes("crowd estimation"))
    return "Waiting demand explanation";
  if (name.includes("crowding")) return "Crowding explanation";
  const label = modelLabel.toLowerCase();
  if (label.includes("arrival")) return "Delay explanation";
  if (label.includes("crowd estimation")) return "Waiting demand explanation";
  if (label.includes("crowding")) return "Crowding explanation";
  return "Prediction summary";
};

const parseExplanationSummaries = (
  data: UnifiedPredictionApiResponse
): ExplanationSummary[] => {
  const summaries = data.explanations ?? [];
  return summaries
    .map((summary) => {
      const modelName = summary.modelName ?? summary.model_name ?? "";
      const modelLabel = summary.modelLabel ?? summary.model_label ?? "";

      const parsedDrivers = (summary.keyDrivers ?? summary.key_drivers ?? [])
        .map((driver) => ({
          label: String(driver.label ?? "").trim(),
          effect: String(driver.effect ?? "neutral").trim() || "neutral",
          reason: String(driver.reason ?? "").trim(),
          value: driver.value ?? null,
        }))
        .filter((d) => d.label || d.reason);

      const fallbackDrivers = (summary.topFeatures ?? summary.top_features ?? [])
        .map((feature) => ({
          label: String(feature.featureLabel ?? feature.feature_label ?? "").trim(),
          effect: directionToEffect(feature.direction),
          reason: String(
            feature.featureLabel ?? feature.feature_label ??
            feature.featureKey ?? feature.feature_key ?? ""
          ).trim(),
          value: feature.value ?? null,
        }))
        .filter((d) => d.label || d.reason);

      const keyDrivers = parsedDrivers.length > 0 ? parsedDrivers : fallbackDrivers;
      const textSummary = String(
        summary.summary ?? summary.uiText ?? summary.ui_text ?? ""
      ).trim();

      return {
        modelName,
        modelLabel,
        title:
          String(summary.title ?? "").trim() ||
          buildExplanationTitle(modelName, modelLabel),
        summary: textSummary,
        keyDrivers,
      };
    })
    .filter((s) => s.modelName || s.modelLabel || s.summary);
};

const normalizeCrowdingLevel = (value?: string): CrowdingLevel | null => {
  if (!value) return null;
  const v = value.toLowerCase();
  if (v === "low" || v === "medium" || v === "high") return v as CrowdingLevel;
  return null;
};

const resolveCrowdingUi = (level: CrowdingLevel) => {
  if (level === "low")
    return { crowdingLevel: "low" as const, label: "Low",    bgColor: "#f0fdf4", borderColor: "#bbf7d0" };
  if (level === "medium")
    return { crowdingLevel: "medium" as const, label: "Medium", bgColor: "#fff7ed", borderColor: "#fdba74" };
  return   { crowdingLevel: "high" as const, label: "High",   bgColor: "#fef2f2", borderColor: "#fca5a5" };
};

const buildAdviceFromExplanations = (explanations: ExplanationSummary[]): string =>
  explanations
    .map((item) => item.summary.trim())
    .filter((item) => item.length > 0)
    .join(" ");

const generateFriendlyAdvice = (
  crowdingLevel: CrowdingLevel,
  crowd: number,
  delayMin: number,
  traffic: string,
  weather: string,
  nextBusMinutes: number
): string => {
  const sentences: string[] = [];
  const trafficLow = traffic.toLowerCase();
  const weatherLow = weather.toLowerCase();

  if (crowdingLevel === "low") {
    sentences.push("Crowding is expected to stay low and the bus should feel comfortable.");
  } else if (crowdingLevel === "medium") {
    sentences.push(
      `Crowding is expected to be moderate with around ${crowd} passengers waiting at this stop.`
    );
  } else {
    sentences.push(
      `Crowding is expected to be high with around ${crowd} passengers waiting, so the bus may arrive quite full.`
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
    if (trafficLow === "high" || trafficLow === "congested") causes.push(`${trafficLow} traffic`);
    if (weatherLow !== "clear" && weatherLow !== "partly cloudy" && weatherLow !== "partly_cloudy")
      causes.push(`${weatherLow.replace(/_/g, " ")} weather`);
    const causeText = causes.length > 0 ? ` likely caused by ${causes.join(" and ")}` : "";
    sentences.push(`A delay of around ${Math.round(delayMin)} minutes is expected${causeText}.`);
  }

  if (crowdingLevel === "high" && nextBusMinutes <= 8)
    sentences.push(`If this bus is too full, the next one arrives in about ${nextBusMinutes} min.`);
  else if (crowdingLevel === "high" && delayMin > 3)
    sentences.push("Consider allowing extra travel time or checking another nearby line.");
  else if (crowdingLevel === "low" && delayMin <= 1)
    sentences.push("This is a good time to travel on this route.");
  else if ((trafficLow === "high" || trafficLow === "congested") && nextBusMinutes <= 10)
    sentences.push(`Despite the traffic, the next bus is only ${nextBusMinutes} min away.`);

  return sentences.join(" ");
};

const mapPredictionToUi = (data: UnifiedPredictionApiResponse): PredictionResult => {
  const predictedPassengersWaiting = Math.max(
    0,
    Math.round(data.predictedPassengersWaiting ?? data.predicted_passengers_waiting ?? 0)
  );
  const predictedDelayMin = Number(
    (data.predictedDelayMin ?? data.predicted_delay_min ?? 0).toFixed(2)
  );
  const predictedCrowdingLevel =
    normalizeCrowdingLevel(data.predictedCrowdingLevel ?? data.predicted_crowding_level) ?? "medium";

  const inputSnapshot = data.inputSnapshot ?? data.input_snapshot;
  const rawTraffic = inputSnapshot?.trafficLevel ?? inputSnapshot?.traffic_level ?? "moderate";
  const rawWeather = inputSnapshot?.weatherCondition ?? inputSnapshot?.weather_condition ?? "clear";
  const nextBusMinutes = Math.max(
    1,
    Math.round(inputSnapshot?.minutesToNextBus ?? inputSnapshot?.minutes_to_next_bus ?? 6)
  );
  const nextArrivals =
    parseApiNextArrivals(data.nextArrivals ?? data.next_arrivals) ??
    buildNextArrivals(nextBusMinutes);

  const crowdUi = resolveCrowdingUi(predictedCrowdingLevel);
  const explanations = parseExplanationSummaries(data);

  const backendAdvice = data.metadata?.advice?.trim();
  const explanationAdvice = buildAdviceFromExplanations(explanations);
  const advice =
    explanationAdvice ||
    backendAdvice ||
    generateFriendlyAdvice(
      predictedCrowdingLevel,
      predictedPassengersWaiting,
      predictedDelayMin,
      String(rawTraffic),
      String(rawWeather),
      nextBusMinutes
    );

  return {
    peopleCount: predictedPassengersWaiting,
    predictedDelayMin,
    delayText: formatDelayText(predictedDelayMin),
    category: crowdUi.label,
    crowdingLevel: crowdUi.crowdingLevel,
    bgColor: crowdUi.bgColor,
    borderColor: crowdUi.borderColor,
    advice,
    hour: formatHourLabel(inputSnapshot?.eventTime ?? inputSnapshot?.event_time),
    weather: toTitleCase(String(rawWeather)),
    traffic: toTitleCase(String(rawTraffic)),
    nextBusMinutes,
    nextArrivals,
    confidenceScore: data.metadata?.confidenceScore ?? data.metadata?.confidence_score,
    explanations,
  };
};

export const predictCrowd = async (payload: PredictPayload): Promise<PredictionResult> => {
  const response = await api.post<UnifiedPredictionApiResponse>("/predict", {
    line_id: payload.lineId,
    stop_id: payload.stopId,
    event_time: new Date().toISOString(),
    live_overrides: buildDemoOverrides(payload),
  });
  return mapPredictionToUi(response.data);
};