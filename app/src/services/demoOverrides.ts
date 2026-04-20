import { LINE_PROFILES, type LineId } from "./lineProfiles";
import { buildGlobalContext } from "./weatherContext";
import { clamp, round2, signedJitter } from "./demoUtils";

type TrafficLevel = "low" | "moderate" | "high" | "congested";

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
  weather_condition: string;
  weather_severity: number;
};

type PredictPayload = {
  lineId: string;
  stopId: string;
  stopSequence: number;
};

const resolveTrafficLevel = (
  hourOfDay: number,
  weatherSeverity: number,
  lineId: string,
  dateKey: string,
  minuteBucket: number
): TrafficLevel => {
  const hourScore =
    hourOfDay >= 7 && hourOfDay <= 9
      ? 1.55
      : hourOfDay >= 17 && hourOfDay <= 19
      ? 1.15
      : hourOfDay >= 12 && hourOfDay <= 14
      ? 0.50
      : hourOfDay >= 22 || hourOfDay <= 5
      ? 0.10
      : 0.30;

  const score =
    hourScore +
    weatherSeverity * 1.4 +
    signedJitter(0.22, dateKey, hourOfDay, minuteBucket, lineId, "traffic");

  if (score >= 1.55) return "congested";
  if (score >= 1.05) return "high";
  if (score >= 0.45) return "moderate";
  return "low";
};

export const buildDemoOverrides = (payload: PredictPayload): DemoOverrides => {
  const context = buildGlobalContext();
  const now = new Date(context.nowIso);
  const dateKey = now.toDateString();
  const minuteBucket = Math.floor(now.getMinutes() / 10);
  const lineProfile = LINE_PROFILES[payload.lineId as LineId] ?? LINE_PROFILES["L01"];

  const stopProfile =
    lineProfile.stops.find((s) => s.id === payload.stopId) ??
    lineProfile.stops[
      Math.min(payload.stopSequence - 1, lineProfile.stops.length - 1)
    ];

  const routeProgress = stopProfile.sequence / lineProfile.numStops;

  const trafficLevel = resolveTrafficLevel(
    context.hourOfDay,
    context.weather.weatherSeverity,
    payload.lineId,
    dateKey,
    minuteBucket
  );

  const trafficSpeedPenalty =
    trafficLevel === "congested" ? 0.44
    : trafficLevel === "high"      ? 0.28
    : trafficLevel === "moderate"  ? 0.13
    : 0.03;

  const speedFactor = round2(
    clamp(
      lineProfile.speedFactorBase -
        trafficSpeedPenalty +
        signedJitter(0.03, dateKey, payload.lineId, minuteBucket, "speed"),
      0.28,
      1.0
    )
  );

  const trafficDelayBoost =
    trafficLevel === "congested" ? 2.8
    : trafficLevel === "high"      ? 1.4
    : trafficLevel === "moderate"  ? 0.3
    : -0.2;

  const departureDelayMin = round2(
    clamp(
      lineProfile.departureDelayBase +
        trafficDelayBoost +
        context.weather.weatherSeverity * 1.3 +
        signedJitter(0.55, dateKey, payload.lineId, minuteBucket, "depdelay"),
      0,
      8
    )
  );

  const trafficHeadwayBoost =
    trafficLevel === "congested" ? 5.5
    : trafficLevel === "high"      ? 2.2
    : trafficLevel === "moderate"  ? 0
    : -1.5;

  const minutesToNextBus = round2(
    clamp(
      lineProfile.headwayBase +
        trafficHeadwayBoost +
        context.weather.weatherSeverity * 2.5 +
        signedJitter(2.0, dateKey, context.hourOfDay, minuteBucket, payload.lineId, "headway"),
      4,
      50
    )
  );

  const occupancyGrowth = routeProgress * 0.45 * lineProfile.occupancyBase;
  const avgOccupancyPct = round2(
    clamp(
      lineProfile.occupancyBase * 0.75 +
        occupancyGrowth +
        signedJitter(5, dateKey, payload.stopId, context.hourOfDay, "occ"),
      18,
      95
    )
  );

  const trafficPressureBoost =
    trafficLevel === "congested" ? 0.05
    : trafficLevel === "high"      ? 0.025
    : 0;

  const headwayPressure = round2(
    clamp(
      lineProfile.headwayPressureBase +
        trafficPressureBoost +
        context.weather.weatherSeverity * 0.04 +
        Math.max(
          0,
          signedJitter(0.012, dateKey, payload.lineId, minuteBucket, "pressure")
        ),
      0.01,
      0.26
    )
  );

  const feelsLikeC = round2(
    clamp(
      context.weather.temperatureC -
        1.5 -
        context.weather.windSpeedKmh * 0.025 +
        (context.weather.humidityPct > 70 ? -0.5 : 0),
      -15,
      40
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