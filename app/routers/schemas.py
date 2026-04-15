from pydantic import BaseModel, Field, field_validator
from typing import Literal

VALID_LINE_IDS = {"L01", "L02", "L03", "L04", "L05"}

VALID_STOP_TYPES = {
    "terminal", "transfer_hub", "university",
    "hospital", "market", "residential", "regular",
}

SIVAS_LAT_MIN, SIVAS_LAT_MAX = 39.50, 39.90
SIVAS_LON_MIN, SIVAS_LON_MAX = 36.85, 37.25


class UserStopInput(BaseModel):
    """User only provides the stop they are at. Everything else is backend-resolved."""
    stop_id: str = Field(pattern=r"^STP-L0[1-5]-\d{2}$")


class ArrivalTimePredictionFeatures(BaseModel):
    """
    Arrival Time Prediction — predict delay_min (MAE)
    30 features · leakage-free
    """
    line_id: str
    stop_sequence: int = Field(ge=1)
    stop_type: Literal[
        "terminal", "transfer_hub", "university",
        "hospital", "market", "residential", "regular"
    ]
    day_of_week: int = Field(ge=0, le=6)
    is_weekend: int = Field(ge=0, le=1)
    hour_of_day: int = Field(ge=0, le=23)
    time_bucket: Literal["morning", "afternoon", "evening", "night"]
    is_rush_hour: int = Field(ge=0, le=1)
    departure_delay_min: float
    planned_duration_min: float = Field(ge=0)
    num_stops: int = Field(ge=1)
    weather_condition: Literal["clear", "cloudy", "rain", "snow", "fog", "wind"]
    temperature_c: float = Field(ge=-40, le=50)
    precipitation_mm: float = Field(ge=0)
    wind_speed_kmh: float = Field(ge=0)
    humidity_pct: float = Field(ge=0, le=100)
    traffic_level: Literal["low", "moderate", "high", "congested"]
    speed_factor: float = Field(ge=0, le=1)
    distance_from_prev_km: float = Field(ge=0)
    scheduled_travel_time_min: float = Field(ge=0)
    is_terminal: int = Field(ge=0, le=1)
    is_transfer_hub: int = Field(ge=0, le=1)
    latitude: float = Field(ge=SIVAS_LAT_MIN, le=SIVAS_LAT_MAX)
    longitude: float = Field(ge=SIVAS_LON_MIN, le=SIVAS_LON_MAX)
    avg_occupancy_pct: float = Field(ge=0, le=100)
    trip_progress: float = Field(ge=0, le=1)
    transit_delay_risk: float = Field(ge=0, le=1)
    road_surface: Literal["dry", "wet", "icy", "snow_covered"]
    weather_severity: float = Field(ge=0)
    feels_like_c: float = Field(ge=-50, le=55)

    @field_validator("line_id")
    @classmethod
    def validate_line_id(cls, v: str) -> str:
        if v not in VALID_LINE_IDS:
            raise ValueError(f"line_id must be one of {VALID_LINE_IDS}, got '{v}'")
        return v

    @field_validator("is_weekend")
    @classmethod
    def weekend_matches_day(cls, v: int, info) -> int:
        dow = info.data.get("day_of_week")
        if dow is not None:
            expected = 1 if dow >= 5 else 0
            if v != expected:
                raise ValueError(
                    f"is_weekend={v} conflicts with day_of_week={dow}"
                )
        return v

    @field_validator("feels_like_c")
    @classmethod
    def feels_like_reasonable(cls, v: float, info) -> float:
        temp = info.data.get("temperature_c")
        if temp is not None and abs(v - temp) > 20:
            raise ValueError(
                f"feels_like_c={v} deviates >20°C from temperature_c={temp}"
            )
        return v

    @field_validator("trip_progress")
    @classmethod
    def progress_consistent_with_sequence(cls, v: float, info) -> float:
        seq = info.data.get("stop_sequence")
        n = info.data.get("num_stops")
        if seq is not None and n is not None and n > 0:
            expected = seq / n
            if abs(v - expected) > 0.25:
                raise ValueError(
                    f"trip_progress={v} inconsistent with "
                    f"stop_sequence={seq}/num_stops={n} (expected ≈{expected:.2f})"
                )
        return v

class ArrivalTimePredictionModelOutput(BaseModel):
    predicted_delay_min: float

class PassengersWaitingPredictionFeatures(BaseModel):
    """
    Passengers Waiting Prediction — predict passengers_waiting (RMSE)
    30 features · leakage-free
    """
    line_id: str
    stop_sequence: int = Field(ge=1)
    stop_type: Literal[
        "terminal", "transfer_hub", "university",
        "hospital", "market", "residential", "regular"
    ]
    day_of_week: int = Field(ge=0, le=6)
    is_weekend: int = Field(ge=0, le=1)
    hour_of_day: int = Field(ge=0, le=23)
    time_bucket: Literal["morning", "afternoon", "evening", "night"]
    is_rush_hour: int = Field(ge=0, le=1)
    weather_condition: Literal["clear", "cloudy", "rain", "snow", "fog", "wind"]
    temperature_c: float = Field(ge=-40, le=50)
    precipitation_mm: float = Field(ge=0)
    wind_speed_kmh: float = Field(ge=0)
    humidity_pct: float = Field(ge=0, le=100)
    feels_like_c: float = Field(ge=-50, le=55)
    latitude: float = Field(ge=SIVAS_LAT_MIN, le=SIVAS_LAT_MAX)
    longitude: float = Field(ge=SIVAS_LON_MIN, le=SIVAS_LON_MAX)
    is_terminal: int = Field(ge=0, le=1)
    is_transfer_hub: int = Field(ge=0, le=1)
    shelter_available: int = Field(ge=0, le=1)
    bench_available: int = Field(ge=0, le=1)
    minutes_to_next_bus: float = Field(ge=0)
    num_stops: int = Field(ge=1)
    passenger_demand_multiplier: float = Field(ge=0)
    weather_severity: float = Field(ge=0)
    pf_avg_passengers_waiting: float = Field(ge=0)
    pf_avg_passengers_boarding: float = Field(ge=0)
    pf_avg_dwell_time_min: float = Field(ge=0)
    pf_std_passengers_waiting: float = Field(ge=0)
    pf_max_passengers_waiting: float = Field(ge=0)
    headway_pressure: float = Field(ge=0)

    @field_validator("line_id")
    @classmethod
    def validate_line_id(cls, v: str) -> str:
        if v not in VALID_LINE_IDS:
            raise ValueError(f"line_id must be one of {VALID_LINE_IDS}, got '{v}'")
        return v

    @field_validator("is_weekend")
    @classmethod
    def weekend_matches_day(cls, v: int, info) -> int:
        dow = info.data.get("day_of_week")
        if dow is not None:
            expected = 1 if dow >= 5 else 0
            if v != expected:
                raise ValueError(
                    f"is_weekend={v} conflicts with day_of_week={dow}"
                )
        return v

    @field_validator("feels_like_c")
    @classmethod
    def feels_like_reasonable(cls, v: float, info) -> float:
        temp = info.data.get("temperature_c")
        if temp is not None and abs(v - temp) > 20:
            raise ValueError(
                f"feels_like_c={v} deviates >20°C from temperature_c={temp}"
            )
        return v

    @field_validator("pf_max_passengers_waiting")
    @classmethod
    def max_gte_avg(cls, v: float, info) -> float:
        avg = info.data.get("pf_avg_passengers_waiting")
        if avg is not None and v < avg:
            raise ValueError(
                f"pf_max_passengers_waiting={v} cannot be less than "
                f"pf_avg_passengers_waiting={avg}"
            )
        return v

    @field_validator("pf_std_passengers_waiting")
    @classmethod
    def std_within_range(cls, v: float, info) -> float:
        max_pw = info.data.get("pf_max_passengers_waiting")
        if max_pw is not None and v > max_pw:
            raise ValueError(
                f"pf_std_passengers_waiting={v} cannot exceed "
                f"pf_max_passengers_waiting={max_pw}"
            )
        return v

class PassengersWaitingPredictionModelOutput(BaseModel):
    predicted_passengers_waiting: float = Field(ge=0)

"""1. Literal ile Kategorik Kontrol
API'den gelen kategorik değerlerin sadece geçerli değerler olmasını garanti eder:

stop_type → 7 geçerli değer (terminal, transfer_hub, university, hospital, market, residential, regular)
time_bucket → 4 geçerli değer (morning, afternoon, evening, night)
weather_condition → 6 geçerli değer (clear, cloudy, rain, snow, fog, wind)
traffic_level → 4 geçerli değer (low, moderate, high, congested)
road_surface → 4 geçerli değer (dry, wet, icy, snow_covered)
2. Field ile Aralık Kontrolü
Numerik alanların mantıksal sınırlar içinde olmasını sağlar:

Binary alanlar (is_weekend, is_rush_hour, is_terminal vb.) → 0 veya 1
Yüzdelik alanlar (humidity_pct, avg_occupancy_pct) → 0–100
Oran alanlar (speed_factor, trip_progress, transit_delay_risk) → 0–1
GPS koordinatları → Sivas şehir merkezi aralığı (39.50–39.90°N, 36.85–37.25°E)
Pozitif olması gereken alanlar (precipitation_mm, wind_speed_kmh vb.) → ≥ 0
3. field_validator ile Çapraz Alan Doğrulama
Alanlar arası tutarlılığı kontrol eder — API'den yanlış çekilmiş veriyi yakalamak için en değerli katman:

is_weekend ↔ day_of_week: Çarşamba günü is_weekend=1 gelirse yakalar
feels_like_c ↔ temperature_c: Hissedilen sıcaklık gerçek sıcaklıktan 20°C'den fazla saparsa yakalar
trip_progress ↔ stop_sequence/num_stops: İlerleme oranı mantıksal tutarsızsa yakalar
pf_max ≥ pf_avg: Historik maksimum, ortalamadan küçük olamaz
pf_std ≤ pf_max: Standart sapma, maksimumu aşamaz
line_id: Sadece L01–L05 kabul edilir"""