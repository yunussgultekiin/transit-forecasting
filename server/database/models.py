from __future__ import annotations

from datetime import datetime

from sqlalchemy import JSON, Column, DateTime, Float, Integer, String

from database.database import Base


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
