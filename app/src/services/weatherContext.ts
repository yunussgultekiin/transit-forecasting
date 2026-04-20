import { clamp, round2, hashUnit, signedJitter } from "./demoUtils";

export type WeatherCondition =
  | "clear"
  | "partly_cloudy"
  | "cloudy"
  | "fog"
  | "rain"
  | "snow";

export type WeatherRegime = "stable" | "mixed" | "rain_pressure";
export type OperationalRegime = "stable" | "moderate" | "peak" | "disrupted";

export type FixedWeatherProfile = {
  condition: WeatherCondition;
  temperatureC: number;
  precipitationMm: number;
  windSpeedKmh: number;
  humidityPct: number;
  weatherSeverity: number;
};

export type GlobalContext = {
  nowIso: string;
  hourOfDay: number;
  isWeekend: boolean;
  weatherRegime: WeatherRegime;
  operationalRegime: OperationalRegime;
  weather: FixedWeatherProfile;
};

const MONTHLY_TEMP_BASE = [1, 3, 8, 13, 18, 22, 26, 26, 21, 14, 7, 2];
const MONTHLY_PRECIP_PROB = [0.25, 0.22, 0.28, 0.32, 0.30, 0.14, 0.06, 0.06, 0.12, 0.22, 0.28, 0.26];

const buildGlobalWeatherProfile = (now: Date): FixedWeatherProfile => {
  const month = now.getMonth(); // 0–11
  const block = Math.floor(now.getHours() / 3);
  const dailyCycle = Math.sin(((now.getHours() - 7) / 24) * Math.PI * 2);

  const temperatureC = round2(
    clamp(
      MONTHLY_TEMP_BASE[month] +
        dailyCycle * 5 +
        signedJitter(2, now.getFullYear(), now.getMonth(), now.getDate(), "temp"),
      -10,
      38
    )
  );

  const precipPhase = hashUnit(
    now.getFullYear(),
    now.getMonth(),
    now.getDate(),
    Math.floor(now.getHours() / 6),
    "precip"
  );
  const precipProb = MONTHLY_PRECIP_PROB[month];

  const fogPhase = hashUnit(
    now.getFullYear(),
    now.getMonth(),
    now.getDate(),
    block,
    "fog"
  );
  const isFoggy =
    fogPhase < 0.05 &&
    now.getHours() < 10 &&
    (month >= 9 || month <= 2);

  const cloudPhase = hashUnit(
    now.getFullYear(),
    now.getMonth(),
    now.getDate(),
    block,
    "cloud"
  );

  let condition: WeatherCondition;
  let precipMm = 0;
  let weatherSeverity: number;

  if (isFoggy) {
    condition = "fog";
    precipMm = 0;
    weatherSeverity = 0.40;
  } else if (precipPhase < precipProb) {
    if (temperatureC <= 2) {
      condition = "snow";
      precipMm = round2(clamp(precipPhase * 4, 0.1, 3.0));
      weatherSeverity = clamp(0.55 + precipMm * 0.08, 0.55, 0.85);
    } else {
      condition = "rain";
      precipMm = round2(clamp(precipPhase * 5, 0.1, 4.0));
      weatherSeverity = clamp(0.30 + precipMm * 0.06, 0.30, 0.65);
    }
  } else if (cloudPhase < 0.30) {
    condition = "cloudy";
    weatherSeverity = 0.22;
  } else if (cloudPhase < 0.55) {
    condition = "partly_cloudy";
    weatherSeverity = 0.13;
  } else {
    condition = "clear";
    weatherSeverity = 0.05;
  }

  const windSpeedKmh = round2(
    clamp(
      8 +
        (condition === "snow" || condition === "rain" ? 4 : 0) +
        signedJitter(4, now.getDate(), block, "wind"),
      3,
      30
    )
  );

  const humidityPct = round2(
    clamp(
      50 +
        (condition === "rain" || condition === "snow" ? 25 : condition === "fog" ? 20 : 0) +
        signedJitter(8, now.getDate(), block, "hum"),
      32,
      97
    )
  );

  return { condition, temperatureC, precipitationMm: precipMm, windSpeedKmh, humidityPct, weatherSeverity };
};

const resolveWeatherRegime = (weather: FixedWeatherProfile): WeatherRegime => {
  if (weather.precipitationMm >= 0.8 || weather.weatherSeverity >= 0.5) return "rain_pressure";
  if (weather.weatherSeverity >= 0.20 || weather.precipitationMm > 0) return "mixed";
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

  if (weatherRegime === "rain_pressure" && (isMorningPeak || isEveningPeak)) return "disrupted";
  if (isMorningPeak || isEveningPeak) return "peak";
  if (!isWeekend && isLunch) return "moderate";
  if (weatherRegime === "mixed") return "moderate";
  return "stable";
};

export const buildGlobalContext = (): GlobalContext => {
  const now = new Date();
  const hourOfDay = now.getHours();
  const isWeekend = now.getDay() === 0 || now.getDay() === 6;
  const weather = buildGlobalWeatherProfile(now);
  const weatherRegime = resolveWeatherRegime(weather);
  const operationalRegime = resolveOperationalRegime(hourOfDay, isWeekend, weatherRegime);
  return { nowIso: now.toISOString(), hourOfDay, isWeekend, weatherRegime, operationalRegime, weather };
};