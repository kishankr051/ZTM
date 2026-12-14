"""
ZTM — api/schemas.py
======================
Pydantic models for all API request/response bodies.
"""

from pydantic import BaseModel, Field
from typing import Optional, List
from datetime import datetime


class PredictRequest(BaseModel):
    url: str = Field(..., json_schema_extra={"example": "https://paypa1-login.xyz/verify"})
    enrich:  bool = Field(False, description="Run live WHOIS/DNS/IP enrichment")

class PredictResponse(BaseModel):
    url:         str
    domain:      str
    trust_score: float
    ml_score:    float
    decision:    str
    reason:      str
    enriched:    bool
    latency_ms:  float
    timestamp:   str


class LogEntry(BaseModel):
    id:          int
    timestamp:   Optional[datetime]
    url:         str
    domain:      str
    trust_score: float
    decision:    str
    reason:      str
    latency_ms:  float

    model_config = {"from_attributes": True}


class LogsResponse(BaseModel):
    logs:   List[LogEntry]
    total:  int
    limit:  int
    offset: int


class StatsResponse(BaseModel):
    total_requests:  int
    blocked_hard:    int
    blocked_soft:    int
    warned:          int
    allowed:         int
    avg_trust_score: float
    avg_latency_ms:  float
    top_threats:     List[dict]


class FeedbackRequest(BaseModel):
    url:           str
    correct_label: int = Field(..., ge=0, le=1,
                               description="0=safe, 1=malicious")

class FeedbackResponse(BaseModel):
    status:  str
    message: str


class WhitelistRequest(BaseModel):
    domain: str

class ListResponse(BaseModel):
    status: str
    domain: str
    list:   str


class ModelInfoResponse(BaseModel):
    version:          str
    last_retrained:   Optional[str]
    f1_score:         Optional[float]
    auc_roc:          Optional[float]
    training_samples: Optional[int]
    feature_count:    int


class RetrainResponse(BaseModel):
    status:  str
    message: str