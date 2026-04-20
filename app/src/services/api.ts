import axios from "axios";

export const api = axios.create({
  baseURL: import.meta.env.VITE_API_URL || "/api",
});

type PredictPayload = {
  lineId: string;
  stopId: string;
  stopSequence: number;
};

type TrafficLevel = "low" | "moderate" | "high" | "congested";
type CrowdingLevel = "low" | "medium" | "high";
type WeatherCondition = "clear" | "partly_cloudy" | "cloudy";
type WeatherRegime = "stable" | "mixed" | "rain_pressure";
type OperationalRegime = "stable" | "moderate" | "peak" | "disrupted";
type RouteProfileKey =
  | "university_corridor"
  | "hospital_corridor"
  | "downtown_connector"
  | "terminal_corridor"
  | "balanced_corridor";
type StopProfileKey =
  | "origin_terminal"
  | "feeder_residential"
  | "transfer_zone"
  | "commercial_core"
  | "destination_terminal"
  | "regular_mid_route";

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
  inputSnapshot?: {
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
  input_snapshot?: {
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
  metadata?: {
    advice?: string;
    confidenceScore?: number;
    confidence_score?: number;
  };
  explanations?: ApiExplanationSummary[];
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

type GlobalContext = {
  nowIso: string;
  hourOfDay: number;
  isWeekend: boolean;
  weatherRegime: WeatherRegime;
  operationalRegime: OperationalRegime;
  weather: FixedWeatherProfile;
};

type FixedWeatherProfile = {
  condition: WeatherCondition;
  temperatureC: number;
  precipitationMm: number;
  windSpeedKmh: number;
  humidityPct: number;
  weatherSeverity: number;
};

type RouteProfile = {
  key: RouteProfileKey;
  demandBias: number;
  trafficBias: number;
  headwayBias: number;
  delayBias: number;
};

type StopProfile = {
  key: StopProfileKey;
  demandBias: number;
  trafficBias: number;
  headwayBias: number;
  occupancyBias: number;
};

type DemoOverrides = {
  departure_delay_min: number;
  minutes_to_next_bus: number;
  avg_occupancy_pct: number;
  headway_pressure: number;
  traffic_level: TrafficLevel;
  speed_factor: number;
  temperature_c: number;
  feels_like_c: number;
  precipitation_mm: number;
  wind_speed_kmh: number;
  humidity_pct: number;
  weather_condition: WeatherCondition;
  weather_severity: number;
};

const clamp = (value: number, min: number, max: number): number =>
  Math.max(min, Math.min(max, value));

const round2 = (value: number): number => Number(value.toFixed(2));

const hashUnit = (...parts: Array<string | number>): number => {
  const text = parts.join("|");
  let hash = 2166136261;

  for (let i = 0; i < text.length; i += 1) {
    hash ^= text.charCodeAt(i);
    hash = Math.imul(hash, 16777619);
  }

  return ((hash >>> 0) % 10_000) / 10_000;
};

const signedJitter = (
  scale: number,
  ...parts: Array<string | number>
): number => {
  return (hashUnit(...parts) - 0.5) * 2 * scale;
};

const getLineSeed = (lineId: string): number => {
  const digits = Number(lineId.replace(/\D/g, ""));
  return Number.isNaN(digits) || digits === 0 ? 1 : digits;
};

const getDayOfYear = (date: Date): number => {
  const start = new Date(date.getFullYear(), 0, 0);
  const diff = date.getTime() - start.getTime();
  return Math.floor(diff / 86_400_000);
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

const directionToEffect = (direction?: string): string => {
  const normalized = String(direction ?? "").toLowerCase();
  if (normalized === "increases") return "higher";
  if (normalized === "decreases") return "lower";
  return "neutral";
};

const buildExplanationTitle = (modelName: string, modelLabel: string): string => {
  const normalizedName = modelName.toLowerCase();

  if (normalizedName.includes("arrival")) return "Delay explanation";
  if (
    normalizedName.includes("crowd_estimation") ||
    normalizedName.includes("crowd estimation")
  ) {
    return "Waiting demand explanation";
  }
  if (normalizedName.includes("crowding")) return "Crowding explanation";

  if (modelLabel.toLowerCase().includes("arrival")) return "Delay explanation";
  if (modelLabel.toLowerCase().includes("crowd estimation")) {
    return "Waiting demand explanation";
  }
  if (modelLabel.toLowerCase().includes("crowding")) {
    return "Crowding explanation";
  }

  return "Model explanation";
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
        .filter((driver) => driver.label || driver.reason);

      const fallbackDrivers = (summary.topFeatures ?? summary.top_features ?? [])
        .map((feature) => ({
          label: String(feature.featureLabel ?? feature.feature_label ?? "").trim(),
          effect: directionToEffect(feature.direction),
          reason: String(
            feature.featureLabel ??
              feature.feature_label ??
              feature.featureKey ??
              feature.feature_key ??
              ""
          ).trim(),
          value: feature.value ?? null,
        }))
        .filter((driver) => driver.label || driver.reason);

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
    .filter((summary) => summary.modelName || summary.modelLabel || summary.summary);
};

const normalizeCrowdingLevel = (value?: string): CrowdingLevel | null => {
  if (!value) return null;
  const normalized = value.toLowerCase();

  if (normalized === "low" || normalized === "medium" || normalized === "high") {
    return normalized as CrowdingLevel;
  }

  return null;
};

const resolveCrowdingUi = (level: CrowdingLevel) => {
  if (level === "low") {
    return {
      crowdingLevel: "low" as const,
      label: "Low",
      bgColor: "#f0fdf4",
      borderColor: "#bbf7d0",
    };
  }

  if (level === "medium") {
    return {
      crowdingLevel: "medium" as const,
      label: "Medium",
      bgColor: "#fff7ed",
      borderColor: "#fdba74",
    };
  }

  return {
    crowdingLevel: "high" as const,
    label: "High",
    bgColor: "#fef2f2",
    borderColor: "#fca5a5",
  };
};

const buildAdviceFromExplanations = (explanations: ExplanationSummary[]): string => {
  const parts = explanations
    .map((item) => item.summary.trim())
    .filter((item) => item.length > 0);

  return parts.join(" ");
};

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
      `A minor delay of about ${Math.round(delayMin)} minute${
        Math.round(delayMin) !== 1 ? "s" : ""
      } is expected.`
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
      causes.push(`${weatherLow.replace(/_/g, " ")} weather`);
    }

    const causeText = causes.length > 0 ? ` likely caused by ${causes.join(" and ")}` : "";
    sentences.push(
      `A delay of around ${Math.round(delayMin)} minutes is expected${causeText}.`
    );
  }

  if (crowdingLevel === "high" && nextBusMinutes <= 8) {
    sentences.push(`If this bus is too full, the next one arrives in about ${nextBusMinutes} min.`);
  } else if (crowdingLevel === "high" && delayMin > 3) {
    sentences.push("Consider allowing extra travel time or checking another nearby line.");
  } else if (crowdingLevel === "low" && delayMin <= 1) {
    sentences.push("This is a good time to travel on this route.");
  } else if (
    (trafficLow === "high" || trafficLow === "congested") &&
    nextBusMinutes <= 10
  ) {
    sentences.push(`Despite the traffic, the next bus is only ${nextBusMinutes} min away.`);
  }

  return sentences.join(" ");
};

const buildGlobalWeatherProfile = (now: Date): FixedWeatherProfile => {
  const block = Math.floor(now.getHours() / 3);
  const seasonalBase =
    ((getDayOfYear(now) % 19) + now.getMonth() + now.getDate()) % 10;

  const dailyCycle = Math.sin(((now.getHours() - 7) / 24) * Math.PI * 2);
  const phase = hashUnit(
    now.getFullYear(),
    now.getMonth() + 1,
    now.getDate(),
    block,
    "weather"
  );

  let condition: WeatherCondition;

  if (seasonalBase <= 3) {
    condition = phase < 0.65 ? "clear" : "partly_cloudy";
  } else if (seasonalBase <= 7) {
    condition = phase < 0.7 ? "partly_cloudy" : "cloudy";
  } else {
    condition = phase < 0.75 ? "cloudy" : "partly_cloudy";
  }

  const stormPulse = hashUnit(
    now.getFullYear(),
    now.getMonth() + 1,
    now.getDate(),
    block,
    "storm"
  );

  if (condition === "clear") {
    return {
      condition: "clear",
      temperatureC: round2(clamp(16 + dailyCycle * 7, 6, 29)),
      precipitationMm: 0,
      windSpeedKmh: round2(clamp(7 + signedJitter(2, block, "wind"), 4, 14)),
      humidityPct: round2(clamp(44 + signedJitter(6, block, "humidity"), 35, 60)),
      weatherSeverity: 0.05,
    };
  }

  if (condition === "partly_cloudy") {
    const lightDrizzle = stormPulse > 0.92;

    return {
      condition: "partly_cloudy",
      temperatureC: round2(clamp(14 + dailyCycle * 6, 5, 25)),
      precipitationMm: lightDrizzle ? 0.22 : 0.08,
      windSpeedKmh: round2(clamp(10 + signedJitter(3, block, "wind"), 6, 19)),
      humidityPct: round2(clamp(56 + signedJitter(8, block, "humidity"), 42, 75)),
      weatherSeverity: lightDrizzle ? 0.18 : 0.14,
    };
  }

  const wetCloudBand = stormPulse > 0.62;

  return {
    condition: "cloudy",
    temperatureC: round2(clamp(11 + dailyCycle * 5, 4, 22)),
    precipitationMm: wetCloudBand ? 0.58 : 0.16,
    windSpeedKmh: round2(clamp(14 + signedJitter(4, block, "wind"), 8, 26)),
    humidityPct: round2(clamp(68 + signedJitter(9, block, "humidity"), 52, 90)),
    weatherSeverity: wetCloudBand ? 0.34 : 0.22,
  };
};

const resolveWeatherRegime = (weather: FixedWeatherProfile): WeatherRegime => {
  if (weather.precipitationMm >= 0.45 || weather.weatherSeverity >= 0.3) {
    return "rain_pressure";
  }

  if (weather.weatherSeverity >= 0.12 || weather.precipitationMm > 0) {
    return "mixed";
  }

  return "stable";
};

const resolveOperationalRegime = (
  hourOfDay: number,
  isWeekend: boolean,
  weatherRegime: WeatherRegime
): OperationalRegime => {
  const isMorningPeak = hourOfDay >= 7 && hourOfDay <= 9;
  const isEveningPeak = hourOfDay >= 17 && hourOfDay <= 19;
  const isLunch = hourOfDay >= 12 && hourOfDay <= 14;

  if (weatherRegime === "rain_pressure" && (isMorningPeak || isEveningPeak)) {
    return "disrupted";
  }
  if (isMorningPeak || isEveningPeak) {
    return "peak";
  }
  if (!isWeekend && isLunch) {
    return "moderate";
  }
  if (weatherRegime === "mixed") {
    return "moderate";
  }
  return "stable";
};

const buildGlobalContext = (): GlobalContext => {
  const now = new Date();
  const hourOfDay = now.getHours();
  const isWeekend = now.getDay() === 0 || now.getDay() === 6;
  const weather = buildGlobalWeatherProfile(now);
  const weatherRegime = resolveWeatherRegime(weather);
  const operationalRegime = resolveOperationalRegime(hourOfDay, isWeekend, weatherRegime);

  return {
    nowIso: now.toISOString(),
    hourOfDay,
    isWeekend,
    weatherRegime,
    operationalRegime,
    weather,
  };
};

const getRouteProfile = (lineId: string): RouteProfile => {
  switch (lineId) {
    case "L01":
      return {
        key: "university_corridor",
        demandBias: 1.15,
        trafficBias: 0.95,
        headwayBias: 0.2,
        delayBias: 0.35,
      };
    case "L02":
      return {
        key: "hospital_corridor",
        demandBias: 0.95,
        trafficBias: 0.7,
        headwayBias: 0.05,
        delayBias: 0.2,
      };
    case "L03":
      return {
        key: "downtown_connector",
        demandBias: 1.05,
        trafficBias: 1,
        headwayBias: 0.1,
        delayBias: 0.3,
      };
    case "L05":
      return {
        key: "terminal_corridor",
        demandBias: 1.2,
        trafficBias: 0.85,
        headwayBias: 0.35,
        delayBias: 0.4,
      };
    default:
      return {
        key: "balanced_corridor",
        demandBias: 0.9,
        trafficBias: 0.8,
        headwayBias: 0,
        delayBias: 0.15,
      };
  }
};

const getStopProfile = (stopSequence: number): StopProfile => {
  if (stopSequence === 1) {
    return {
      key: "origin_terminal",
      demandBias: 0.85,
      trafficBias: 0.2,
      headwayBias: 0.35,
      occupancyBias: -10,
    };
  }

  if (stopSequence <= 3) {
    return {
      key: "feeder_residential",
      demandBias: 0.95,
      trafficBias: 0.1,
      headwayBias: 0,
      occupancyBias: -4,
    };
  }

  if (stopSequence >= 4 && stopSequence <= 6) {
    return {
      key: "transfer_zone",
      demandBias: 1.25,
      trafficBias: 0.55,
      headwayBias: 0.2,
      occupancyBias: 8,
    };
  }

  if (stopSequence >= 7 && stopSequence <= 10) {
    return {
      key: "commercial_core",
      demandBias: 1.35,
      trafficBias: 0.75,
      headwayBias: 0.3,
      occupancyBias: 12,
    };
  }

  if (stopSequence >= 13) {
    return {
      key: "destination_terminal",
      demandBias: 0.8,
      trafficBias: 0.25,
      headwayBias: 0.15,
      occupancyBias: -6,
    };
  }

  return {
    key: "regular_mid_route",
    demandBias: 1,
    trafficBias: 0.35,
    headwayBias: 0.1,
    occupancyBias: 0,
  };
};

const buildDemoOverrides = (payload: PredictPayload): DemoOverrides => {
  const context = buildGlobalContext();
  const now = new Date(context.nowIso);
  const minuteBucket = Math.floor(now.getMinutes() / 10);

  const lineSeed = getLineSeed(payload.lineId);
  const routeProfile = getRouteProfile(payload.lineId);
  const stopProfile = getStopProfile(payload.stopSequence);

  const routeProgress = clamp(payload.stopSequence / 16, 0.05, 1);

  const isMorningPeak = context.hourOfDay >= 7 && context.hourOfDay <= 9;
  const isEveningPeak = context.hourOfDay >= 17 && context.hourOfDay <= 19;
  const isLunch = context.hourOfDay >= 12 && context.hourOfDay <= 14;

  const trafficScore =
    (isMorningPeak
      ? 1.15
      : isEveningPeak
      ? 1.0
      : !context.isWeekend && isLunch
      ? 0.45
      : 0.15) +
    routeProfile.trafficBias * 0.35 +
    stopProfile.trafficBias * 0.35 +
    context.weather.weatherSeverity * 1.2 +
    signedJitter(
      0.22,
      now.toDateString(),
      context.hourOfDay,
      minuteBucket,
      payload.lineId,
      payload.stopId,
      lineSeed,
      "traffic"
    );

  const trafficLevel: TrafficLevel =
    trafficScore >= 1.55
      ? "congested"
      : trafficScore >= 1.05
      ? "high"
      : trafficScore >= 0.45
      ? "moderate"
      : "low";

  const baseHeadwayByLine: Record<string, number> = {
    L01: 11,
    L02: 12,
    L03: 13,
    L04: 14,
    L05: 10,
  };

  const expectedHeadway =
    (baseHeadwayByLine[payload.lineId] ?? 12) +
    (isMorningPeak || isEveningPeak ? 4 : !context.isWeekend && isLunch ? 1.5 : 0) +
    stopProfile.headwayBias * 4 +
    routeProgress * 2 +
    (context.isWeekend ? -1 : 0);

  const trafficHeadwayPenalty =
    trafficLevel === "congested"
      ? 5.8
      : trafficLevel === "high"
      ? 2.3
      : trafficLevel === "moderate"
      ? 0
      : -1.2;

  const minutesToNextBus = round2(
    clamp(
      expectedHeadway +
        trafficHeadwayPenalty +
        context.weather.weatherSeverity * 4 +
        signedJitter(
          2.2,
          now.toDateString(),
          context.hourOfDay,
          minuteBucket,
          payload.lineId,
          payload.stopId,
          "headway"
        ),
      4,
      40
    )
  );

  const headwayPressure = round2(
    clamp(
      Math.max(0, minutesToNextBus - expectedHeadway) / 60 +
        0.02 +
        context.weather.weatherSeverity * 0.05 +
        ((trafficLevel === "high" || trafficLevel === "congested") ? 0.03 : 0) +
        Math.max(
          0,
          signedJitter(
            0.015,
            now.toDateString(),
            context.hourOfDay,
            minuteBucket,
            payload.lineId,
            payload.stopId,
            "pressure"
          )
        ),
      0.01,
      0.26
    )
  );

  const lineDemandBias: Record<string, number> = {
    L01: -2,
    L02: 2,
    L03: 5,
    L04: 7,
    L05: 10,
  };

  const stopDemandBias: Record<StopProfileKey, number> = {
    origin_terminal: 15,
    feeder_residential: -3,
    transfer_zone: 6,
    commercial_core: 4,
    destination_terminal: 12,
    regular_mid_route: 0,
  };

  const demandIndex =
    18 +
    (isMorningPeak ? 20 : isEveningPeak ? 17 : !context.isWeekend && isLunch ? 8 : 0) +
    (lineDemandBias[payload.lineId] ?? 0) +
    stopDemandBias[stopProfile.key] +
    Math.max(0, minutesToNextBus - expectedHeadway) * 1.4 +
    context.weather.weatherSeverity * 12 +
    signedJitter(
      7,
      now.toDateString(),
      context.hourOfDay,
      minuteBucket,
      payload.lineId,
      payload.stopId,
      "demand"
    );

  const lineOccupancyBias: Record<string, number> = {
    L01: 0,
    L02: -4,
    L03: 2,
    L04: 4,
    L05: 8,
  };

  const avgOccupancyPct = round2(
    clamp(
      38 +
        (lineOccupancyBias[payload.lineId] ?? 0) +
        routeProgress * 22 +
        stopProfile.occupancyBias * 0.6 +
        Math.max(0, demandIndex - 20) * 0.18 +
        signedJitter(
          6,
          now.toDateString(),
          context.hourOfDay,
          minuteBucket,
          payload.lineId,
          "occupancy"
        ),
      18,
      95
    )
  );

  const speedFactor = round2(
    clamp(
      0.98 -
        (trafficLevel === "congested"
          ? 0.48
          : trafficLevel === "high"
          ? 0.33
          : trafficLevel === "moderate"
          ? 0.19
          : 0.08) -
        context.weather.weatherSeverity * 0.18 -
        routeProgress * 0.06 +
        signedJitter(
          0.035,
          now.toDateString(),
          context.hourOfDay,
          minuteBucket,
          payload.lineId,
          payload.stopId,
          "speed"
        ),
      0.28,
      1.03
    )
  );

  const departureDelayMin = round2(
    clamp(
      Math.max(
        0,
        (trafficLevel === "congested"
          ? 2.8
          : trafficLevel === "high"
          ? 1.5
          : trafficLevel === "moderate"
          ? 0.4
          : 0) +
          context.weather.weatherSeverity * 1.6 +
          headwayPressure * 8 +
          signedJitter(
            0.9,
            now.toDateString(),
            context.hourOfDay,
            minuteBucket,
            payload.lineId,
            payload.stopId,
            "departure_delay"
          )
      ),
      0,
      8
    )
  );

  const feelsLikeC = round2(
    clamp(
      context.weather.temperatureC -
        1.2 -
        context.weather.windSpeedKmh * 0.03 +
        (context.weather.humidityPct > 70 ? -0.4 : 0),
      -5,
      35
    )
  );

  return {
    departure_delay_min: departureDelayMin,
    minutes_to_next_bus: minutesToNextBus,
    avg_occupancy_pct: avgOccupancyPct,
    headway_pressure: headwayPressure,
    traffic_level: trafficLevel,
    speed_factor: speedFactor,
    temperature_c: context.weather.temperatureC,
    feels_like_c: feelsLikeC,
    precipitation_mm: context.weather.precipitationMm,
    wind_speed_kmh: context.weather.windSpeedKmh,
    humidity_pct: context.weather.humidityPct,
    weather_condition: context.weather.condition,
    weather_severity: context.weather.weatherSeverity,
  };
};

const mapPredictionToUi = (
  data: UnifiedPredictionApiResponse
): PredictionResult => {
  const predictedPassengersWaiting = Math.max(
    0,
    Math.round(data.predictedPassengersWaiting ?? data.predicted_passengers_waiting ?? 0)
  );

  const predictedDelayMin = Number(
    (data.predictedDelayMin ?? data.predicted_delay_min ?? 0).toFixed(2)
  );

  const predictedCrowdingLevel =
    normalizeCrowdingLevel(data.predictedCrowdingLevel ?? data.predicted_crowding_level) ??
    "medium";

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
    backendAdvice ||
    explanationAdvice ||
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

export const predictCrowd = async (
  payload: PredictPayload
): Promise<PredictionResult> => {
  const response = await api.post<UnifiedPredictionApiResponse>("/predict", {
    line_id: payload.lineId,
    stop_id: payload.stopId,
    event_time: new Date().toISOString(),
    live_overrides: buildDemoOverrides(payload),
  });

  return mapPredictionToUi(response.data);
};