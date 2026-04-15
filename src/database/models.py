from datetime import datetime

from database.database import Base
from sqlalchemy import JSON, Column, DateTime, Float, Integer, String


class ArrivalTimes(Base):
    __tablename__ = "arrival_times"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)

    # Route / Stop identifiers
    line_id = Column(String, nullable=False)
    stop_id = Column(String, nullable=False, index=True)
    stop_type = Column(String, nullable=False)

    # Stop geometry
    stop_sequence = Column(Integer, nullable=False)
    latitude = Column(Float, nullable=False)
    longitude = Column(Float, nullable=False)
    distance_from_prev_km = Column(Float, nullable=False)
    is_terminal = Column(Integer, nullable=False)
    is_transfer_hub = Column(Integer, nullable=False)
    shelter_available = Column(Integer, nullable=False)
    bench_available = Column(Integer, nullable=False)
    stop_facility_score = Column(Integer, nullable=False)

    # Temporal
    day_of_week = Column(Integer, nullable=False)
    day_of_month = Column(Integer, nullable=False)
    week_of_month = Column(Integer, nullable=False)
    hour_of_day = Column(Integer, nullable=False)
    hour_sin = Column(Float, nullable=False)
    hour_cos = Column(Float, nullable=False)
    time_bucket = Column(String, nullable=False)
    is_weekend = Column(Integer, nullable=False)
    is_rush_hour = Column(Integer, nullable=False)
    is_morning_peak = Column(Integer, nullable=False)
    is_evening_peak = Column(Integer, nullable=False)

    # Scheduled trip attributes
    planned_duration_min = Column(Float, nullable=False)
    num_stops = Column(Integer, nullable=False)
    scheduled_travel_time_min = Column(Float, nullable=False)
    scheduled_speed_kmh = Column(Float, nullable=False)
    trip_progress = Column(Float, nullable=False)
    bus_capacity = Column(Integer, nullable=False)

    # Operational / real-time
    departure_delay_min = Column(Float, nullable=False)
    minutes_to_next_bus = Column(Float, nullable=False)
    avg_occupancy_pct = Column(Float, nullable=False)
    headway_pressure = Column(Float, nullable=False)
    headway_log = Column(Float, nullable=False)
    traffic_level = Column(String, nullable=False)
    speed_factor = Column(Float, nullable=False)

    # Passenger-flow history
    pf_avg_passengers_waiting = Column(Float, nullable=False)
    pf_avg_passengers_boarding = Column(Float, nullable=False)
    pf_avg_dwell_time_min = Column(Float, nullable=False)
    pf_sample_count = Column(Float, nullable=False)
    pf_std_passengers_waiting = Column(Float, nullable=False)
    pf_max_passengers_waiting = Column(Float, nullable=False)
    pf_crowding_level = Column(String, nullable=False)
    passenger_flow_match_level = Column(String, nullable=False)
    passenger_demand_multiplier = Column(Float, nullable=False)

    # Weather
    temperature_c = Column(Float, nullable=False)
    feels_like_c = Column(Float, nullable=False)
    temp_feels_like_gap = Column(Float, nullable=False)
    precipitation_mm = Column(Float, nullable=False)
    precipitation_type = Column(String, nullable=False)
    wind_speed_kmh = Column(Float, nullable=False)
    wind_direction_deg = Column(Float, nullable=False)
    wind_precip_interaction = Column(Float, nullable=False)
    humidity_pct = Column(Float, nullable=False)
    pressure_hpa = Column(Float, nullable=False)
    visibility_km = Column(Float, nullable=False)
    weather_condition = Column(String, nullable=False)
    road_surface = Column(String, nullable=False)
    weather_severity = Column(Float, nullable=False)
    weather_data_match_level = Column(String, nullable=False)
    transit_delay_risk = Column(Float, nullable=False)
    weather_risk_x_speed = Column(Float, nullable=False)
    demand_pressure_index = Column(Float, nullable=False)

    # Prediction output
    predicted_delay_min = Column(Float, nullable=True)


class Passengers(Base):
    __tablename__ = "passengers"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)

    # Route / Stop identifiers
    line_id = Column(String, nullable=False)
    stop_id = Column(String, nullable=False, index=True)
    stop_type = Column(String, nullable=False)

    # Stop geometry
    stop_sequence = Column(Integer, nullable=False)
    latitude = Column(Float, nullable=False)
    longitude = Column(Float, nullable=False)
    distance_from_prev_km = Column(Float, nullable=False)
    is_terminal = Column(Integer, nullable=False)
    is_transfer_hub = Column(Integer, nullable=False)
    shelter_available = Column(Integer, nullable=False)
    bench_available = Column(Integer, nullable=False)
    stop_facility_score = Column(Integer, nullable=False)

    # Temporal
    day_of_week = Column(Integer, nullable=False)
    day_of_month = Column(Integer, nullable=False)
    week_of_month = Column(Integer, nullable=False)
    hour_of_day = Column(Integer, nullable=False)
    hour_sin = Column(Float, nullable=False)
    hour_cos = Column(Float, nullable=False)
    time_bucket = Column(String, nullable=False)
    is_weekend = Column(Integer, nullable=False)
    is_rush_hour = Column(Integer, nullable=False)
    is_morning_peak = Column(Integer, nullable=False)
    is_evening_peak = Column(Integer, nullable=False)

    # Scheduled trip attributes
    planned_duration_min = Column(Float, nullable=False)
    num_stops = Column(Integer, nullable=False)
    scheduled_travel_time_min = Column(Float, nullable=False)
    scheduled_speed_kmh = Column(Float, nullable=False)
    trip_progress = Column(Float, nullable=False)
    bus_capacity = Column(Integer, nullable=False)

    # Operational / real-time
    departure_delay_min = Column(Float, nullable=False)
    minutes_to_next_bus = Column(Float, nullable=False)
    avg_occupancy_pct = Column(Float, nullable=False)
    headway_pressure = Column(Float, nullable=False)
    headway_log = Column(Float, nullable=False)
    traffic_level = Column(String, nullable=False)
    speed_factor = Column(Float, nullable=False)

    # Passenger-flow history
    pf_avg_passengers_waiting = Column(Float, nullable=False)
    pf_avg_passengers_boarding = Column(Float, nullable=False)
    pf_avg_dwell_time_min = Column(Float, nullable=False)
    pf_sample_count = Column(Float, nullable=False)
    pf_std_passengers_waiting = Column(Float, nullable=False)
    pf_max_passengers_waiting = Column(Float, nullable=False)
    pf_crowding_level = Column(String, nullable=False)
    passenger_flow_match_level = Column(String, nullable=False)
    passenger_demand_multiplier = Column(Float, nullable=False)

    # Weather
    temperature_c = Column(Float, nullable=False)
    feels_like_c = Column(Float, nullable=False)
    temp_feels_like_gap = Column(Float, nullable=False)
    precipitation_mm = Column(Float, nullable=False)
    precipitation_type = Column(String, nullable=False)
    wind_speed_kmh = Column(Float, nullable=False)
    wind_direction_deg = Column(Float, nullable=False)
    wind_precip_interaction = Column(Float, nullable=False)
    humidity_pct = Column(Float, nullable=False)
    pressure_hpa = Column(Float, nullable=False)
    visibility_km = Column(Float, nullable=False)
    weather_condition = Column(String, nullable=False)
    road_surface = Column(String, nullable=False)
    weather_severity = Column(Float, nullable=False)
    weather_data_match_level = Column(String, nullable=False)
    transit_delay_risk = Column(Float, nullable=False)
    weather_risk_x_speed = Column(Float, nullable=False)
    demand_pressure_index = Column(Float, nullable=False)

    # Prediction output
    predicted_passengers_waiting = Column(Float, nullable=True)


class PredictionLog(Base):
    __tablename__ = "prediction_logs"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    request_id = Column(String, nullable=False, unique=True, index=True)
    timestamp = Column(DateTime, nullable=False, default=datetime.utcnow, index=True)

    line_id = Column(String, nullable=False)
    stop_id = Column(String, nullable=False, index=True)
    event_time = Column(DateTime, nullable=False)

    predicted_delay_min = Column(Float, nullable=False)
    predicted_passengers_waiting = Column(Float, nullable=False)

    live_overrides = Column(JSON, nullable=True)
    input_snapshot = Column(JSON, nullable=True)
    explanations = Column(JSON, nullable=True)
    response_metadata = Column(JSON, nullable=True)
