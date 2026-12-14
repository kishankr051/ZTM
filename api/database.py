"""
ZTM — api/database.py
=======================
Async SQLite database using SQLAlchemy + aiosqlite.
Two tables:
  requests  — every scored URL with its trust result
  feedback  — user corrections (feeds retraining)
"""

import os
from sqlalchemy import (
    Column, Integer, Float, String, Boolean,
    DateTime, Text, func
)
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import declarative_base, sessionmaker

DB_PATH = os.path.join(os.path.dirname(__file__), "..", "logs", "ztm.db")
DB_URL  = f"sqlite+aiosqlite:///{DB_PATH}"

os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)

engine = create_async_engine(DB_URL, echo=False)
AsyncSessionLocal = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
Base = declarative_base()


# ── Models ────────────────────────────────────────────────────────────────────

class RequestLog(Base):
    __tablename__ = "requests"

    id           = Column(Integer, primary_key=True, index=True)
    timestamp    = Column(DateTime, server_default=func.now(), index=True)
    url          = Column(Text, nullable=False)
    domain       = Column(String(255), index=True)
    trust_score  = Column(Float)
    ml_score     = Column(Float)
    decision     = Column(String(20), index=True)
    reason       = Column(Text)
    enriched     = Column(Boolean, default=False)
    latency_ms   = Column(Float)


class Feedback(Base):
    __tablename__ = "feedback"

    id            = Column(Integer, primary_key=True, index=True)
    timestamp     = Column(DateTime, server_default=func.now())
    url           = Column(Text, nullable=False)
    domain        = Column(String(255))
    correct_label = Column(Integer)   # 0=safe, 1=malicious
    original_decision = Column(String(20))


# ── Helpers ───────────────────────────────────────────────────────────────────

async def init_db():
    """Create all tables on startup."""
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)


async def get_db():
    """FastAPI dependency — yields a DB session."""
    async with AsyncSessionLocal() as session:
        yield session