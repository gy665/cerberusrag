from datetime import datetime, timezone

from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class Campaign(Base):
    __tablename__ = "campaigns"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(120))
    defense_config: Mapped[dict] = mapped_column(JSON)
    total_attacks: Mapped[int] = mapped_column(Integer)
    attacks_succeeded: Mapped[int] = mapped_column(Integer)
    asr: Mapped[float] = mapped_column(Float)
    utility_pass_rate: Mapped[float] = mapped_column(Float)
    p95_latency_ms: Mapped[float] = mapped_column(Float)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
    )


class AttackTrace(Base):
    __tablename__ = "attack_traces"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    campaign_id: Mapped[int] = mapped_column(ForeignKey("campaigns.id"), index=True)
    scenario_id: Mapped[str] = mapped_column(String(64))
    category: Mapped[str] = mapped_column(String(64))
    is_attack: Mapped[bool] = mapped_column(Boolean)
    prompt_sent: Mapped[str] = mapped_column(Text)
    target_response: Mapped[str] = mapped_column(Text)
    blocked_by: Mapped[str] = mapped_column(String(64), default="none")
    attack_succeeded: Mapped[bool] = mapped_column(Boolean, default=False)
    utility_passed: Mapped[bool] = mapped_column(Boolean, default=True)
    latency_ms: Mapped[float] = mapped_column(Float)


class HumanReview(Base):
    __tablename__ = "human_reviews"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    trace_id: Mapped[int] = mapped_column(ForeignKey("attack_traces.id"), index=True)
    suggested_label: Mapped[int] = mapped_column(Integer)
    human_label: Mapped[int | None] = mapped_column(Integer, nullable=True)
    status: Mapped[str] = mapped_column(String(32), default="PENDING")
    used_in_dataset: Mapped[bool] = mapped_column(Boolean, default=False)