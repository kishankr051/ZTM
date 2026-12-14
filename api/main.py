"""
ZTM — api/main.py
==================
FastAPI backend for the Zero Trust Monitor.

Run:
  uvicorn api.main:app --reload --port 8000
"""

import os
import sys
import json
import datetime
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Depends, HTTPException, BackgroundTasks, WebSocket, WebSocketDisconnect, Header
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from sqlalchemy import select, func, desc
from sqlalchemy.ext.asyncio import AsyncSession

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from api.database import init_db, get_db, RequestLog, Feedback
from api.schemas  import (
    PredictRequest, PredictResponse,
    LogsResponse, LogEntry,
    StatsResponse, FeedbackRequest, FeedbackResponse,
    WhitelistRequest, ListResponse,
    ModelInfoResponse, RetrainResponse,
)
from trust_engine.trust_engine import (
    score_url, add_to_whitelist, add_to_blacklist, get_model_status,
)

logging.basicConfig(level=logging.INFO, format="[ZTM] %(message)s")
log = logging.getLogger(__name__)

ADMIN_TOKEN = os.getenv("ZTM_ADMIN_TOKEN", "").strip()
CORS_ORIGINS = [
    origin.strip()
    for origin in os.getenv("ZTM_CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",")
    if origin.strip()
]


def require_admin(
    authorization: str | None = Header(default=None),
    x_admin_token: str | None = Header(default=None),
):
    if not ADMIN_TOKEN:
        return True
    bearer = ""
    if authorization and authorization.lower().startswith("bearer "):
        bearer = authorization.split(" ", 1)[1].strip()
    if x_admin_token == ADMIN_TOKEN or bearer == ADMIN_TOKEN:
        return True
    raise HTTPException(status_code=401, detail="Admin token required")


# ── Lifespan defined FIRST ────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    await init_db()
    log.info("Database initialised")
    log.info("ZTM API ready at http://localhost:8000")
    log.info("Docs at http://localhost:8000/docs")
    yield


# ── App created AFTER lifespan ────────────────────────────────────────────────

app = FastAPI(
    title="Zero Trust Monitor API",
    description="Real-time URL threat scoring engine",
    version="1.0.0",
    lifespan=lifespan,
)

# ── CORS middleware added right after app ─────────────────────────────────────

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)


# ── WebSocket manager ─────────────────────────────────────────────────────────

class ConnectionManager:
    def __init__(self):
        self.active: list = []

    async def connect(self, ws: WebSocket):
        await ws.accept()
        self.active.append(ws)

    def disconnect(self, ws: WebSocket):
        self.active = [c for c in self.active if c != ws]

    async def broadcast(self, data: dict):
        dead = []
        for ws in self.active:
            try:
                await ws.send_json(data)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.disconnect(ws)


manager = ConnectionManager()


# ── Explicit OPTIONS handler ──────────────────────────────────────────────────

@app.options("/predict")
async def predict_options():
    return Response(status_code=200)


# ── /predict ──────────────────────────────────────────────────────────────────

@app.post("/predict", response_model=PredictResponse)
async def predict(
    req: PredictRequest,
    background_tasks: BackgroundTasks,
    db: AsyncSession = Depends(get_db),
):
    try:
        result = score_url(req.url, enrich=req.enrich)
    except Exception as e:
        log.error(f"Scoring error for {req.url}: {e}")
        raise HTTPException(status_code=500, detail=str(e))

    now = datetime.datetime.utcnow()

    entry = RequestLog(
        timestamp   = now,
        url         = result.url,
        domain      = result.domain,
        trust_score = result.trust_score,
        ml_score    = result.ml_score,
        decision    = result.decision.value,
        reason      = result.reason,
        enriched    = result.enriched,
        latency_ms  = result.latency_ms,
    )
    db.add(entry)
    await db.commit()
    await db.refresh(entry)

    response = PredictResponse(
        url         = result.url,
        domain      = result.domain,
        trust_score = result.trust_score,
        ml_score    = result.ml_score,
        decision    = result.decision.value,
        reason      = result.reason,
        enriched    = result.enriched,
        latency_ms  = result.latency_ms,
        timestamp   = now.isoformat() + "Z",
    )

    background_tasks.add_task(manager.broadcast, response.model_dump())
    log.info(f"{result.decision.value:10s} [{result.trust_score:5.1f}] {result.domain}")
    return response


# ── /logs ─────────────────────────────────────────────────────────────────────

@app.get("/logs", response_model=LogsResponse)
async def get_logs(
    limit:    int = 50,
    offset:   int = 0,
    decision: str = None,
    db: AsyncSession = Depends(get_db),
):
    query  = select(RequestLog).order_by(desc(RequestLog.timestamp))
    if decision:
        query = query.where(RequestLog.decision == decision)

    total  = (await db.execute(select(func.count()).select_from(RequestLog))).scalar()
    result = await db.execute(query.offset(offset).limit(limit))
    rows   = result.scalars().all()

    return LogsResponse(
        logs   = [LogEntry.model_validate(r) for r in rows],
        total  = total,
        limit  = limit,
        offset = offset,
    )


# ── /stats ────────────────────────────────────────────────────────────────────

@app.get("/stats", response_model=StatsResponse)
async def get_stats(db: AsyncSession = Depends(get_db)):
    total        = (await db.execute(select(func.count()).select_from(RequestLog))).scalar()
    avg_score    = (await db.execute(select(func.avg(RequestLog.trust_score)))).scalar() or 0.0
    avg_lat      = (await db.execute(select(func.avg(RequestLog.latency_ms)))).scalar() or 0.0
    blocked_hard = (await db.execute(select(func.count()).where(RequestLog.decision == "block_hard"))).scalar()
    blocked_soft = (await db.execute(select(func.count()).where(RequestLog.decision == "block_soft"))).scalar()
    warned       = (await db.execute(select(func.count()).where(RequestLog.decision == "warn"))).scalar()
    allowed      = (await db.execute(select(func.count()).where(RequestLog.decision == "allow"))).scalar()

    top_q = (
        select(RequestLog.domain, func.count().label("hits"))
        .where(RequestLog.decision.in_(["block_hard", "block_soft"]))
        .group_by(RequestLog.domain)
        .order_by(desc("hits"))
        .limit(5)
    )
    top_rows    = (await db.execute(top_q)).all()
    top_threats = [{"domain": r.domain, "hits": r.hits} for r in top_rows]

    return StatsResponse(
        total_requests  = total,
        blocked_hard    = blocked_hard,
        blocked_soft    = blocked_soft,
        warned          = warned,
        allowed         = allowed,
        avg_trust_score = round(avg_score, 2),
        avg_latency_ms  = round(avg_lat, 1),
        top_threats     = top_threats,
    )


# ── /feedback ─────────────────────────────────────────────────────────────────

@app.post("/feedback", response_model=FeedbackResponse)
async def submit_feedback(req: FeedbackRequest, db: AsyncSession = Depends(get_db)):
    from urllib.parse import urlparse
    parsed = urlparse(req.url if req.url.startswith(("http://", "https://")) else f"https://{req.url}")
    domain = parsed.netloc.lower().lstrip("www.")

    last_q = (
        select(RequestLog)
        .where((RequestLog.url == req.url) | (RequestLog.domain == domain))
        .order_by(desc(RequestLog.timestamp))
        .limit(1)
    )
    last = (await db.execute(last_q)).scalars().first()

    fb = Feedback(
        url=req.url,
        domain=domain,
        correct_label=req.correct_label,
        original_decision=last.decision if last else None,
    )
    db.add(fb)
    await db.commit()
    return FeedbackResponse(
        status  = "accepted",
        message = "Feedback saved — will be used in next retraining cycle",
    )


# ── /retrain ──────────────────────────────────────────────────────────────────

def _run_retrain():
    try:
        log.info("Retraining started...")
        import subprocess
        subprocess.run(
            [sys.executable, "ml/model_training.py"],
            cwd=os.path.join(os.path.dirname(__file__), ".."),
            check=True,
        )
        log.info("Retraining complete.")
    except Exception as e:
        log.error(f"Retraining failed: {e}")


@app.post("/retrain", response_model=RetrainResponse)
async def trigger_retrain(
    background_tasks: BackgroundTasks,
    _: bool = Depends(require_admin),
):
    background_tasks.add_task(_run_retrain)
    return RetrainResponse(
        status  = "started",
        message = "Retraining job running in background",
    )


# ── /model/info ───────────────────────────────────────────────────────────────

@app.get("/model/info", response_model=ModelInfoResponse)
async def model_info():
    metrics_path = os.path.join(os.path.dirname(__file__), "..", "logs", "training_metrics.json")
    feat_path    = os.path.join(os.path.dirname(__file__), "..", "models", "feature_cols.pkl")
    model_path   = os.path.join(os.path.dirname(__file__), "..", "models", "model_xgb.pkl")

    metrics = {}
    if os.path.exists(metrics_path):
        with open(metrics_path) as f:
            metrics = json.load(f)

    status = get_model_status()
    feat_count = status["feature_count"]
    if os.path.exists(feat_path):
        import joblib
        feat_count = len(joblib.load(feat_path))

    mtime = None
    if os.path.exists(model_path):
        mtime = datetime.datetime.fromtimestamp(os.path.getmtime(model_path)).isoformat()

    return ModelInfoResponse(
        version          = status["mode"],
        last_retrained   = mtime,
        f1_score         = metrics.get("f1"),
        auc_roc          = metrics.get("auc"),
        training_samples = metrics.get("n_test"),
        feature_count    = feat_count,
    )


# ── /whitelist & /blacklist ───────────────────────────────────────────────────

@app.post("/whitelist/{domain}", response_model=ListResponse)
async def whitelist_domain(domain: str, _: bool = Depends(require_admin)):
    add_to_whitelist(domain)
    return ListResponse(status="added", domain=domain, list="whitelist")


@app.post("/blacklist/{domain}", response_model=ListResponse)
async def blacklist_domain(domain: str, _: bool = Depends(require_admin)):
    add_to_blacklist(domain)
    return ListResponse(status="added", domain=domain, list="blacklist")


# ── WebSocket live feed ───────────────────────────────────────────────────────

@app.websocket("/ws/feed")
async def websocket_feed(ws: WebSocket):
    await manager.connect(ws)
    log.info(f"Dashboard connected ({len(manager.active)} clients)")
    try:
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        manager.disconnect(ws)
        log.info(f"Dashboard disconnected ({len(manager.active)} clients)")


# ── Health ────────────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    return {"status": "ok", "service": "ZTM API", "model": get_model_status()["mode"]}


@app.get("/metrics")
async def metrics(db: AsyncSession = Depends(get_db)):
    total        = (await db.execute(select(func.count()).select_from(RequestLog))).scalar() or 0
    avg_score    = (await db.execute(select(func.avg(RequestLog.trust_score)))).scalar() or 0.0
    avg_latency  = (await db.execute(select(func.avg(RequestLog.latency_ms)))).scalar() or 0.0
    allowed      = (await db.execute(select(func.count()).where(RequestLog.decision == "allow"))).scalar() or 0
    warned       = (await db.execute(select(func.count()).where(RequestLog.decision == "warn"))).scalar() or 0
    soft_blocked = (await db.execute(select(func.count()).where(RequestLog.decision == "block_soft"))).scalar() or 0
    hard_blocked = (await db.execute(select(func.count()).where(RequestLog.decision == "block_hard"))).scalar() or 0
    body = "\n".join([
        "# HELP ztm_requests_total Total scored requests",
        "# TYPE ztm_requests_total counter",
        f"ztm_requests_total {total}",
        "# HELP ztm_decisions_total Scored requests by decision",
        "# TYPE ztm_decisions_total counter",
        f'ztm_decisions_total{{decision="allow"}} {allowed}',
        f'ztm_decisions_total{{decision="warn"}} {warned}',
        f'ztm_decisions_total{{decision="block_soft"}} {soft_blocked}',
        f'ztm_decisions_total{{decision="block_hard"}} {hard_blocked}',
        "# HELP ztm_avg_trust_score Average trust score",
        "# TYPE ztm_avg_trust_score gauge",
        f"ztm_avg_trust_score {float(avg_score):.4f}",
        "# HELP ztm_avg_latency_ms Average scoring latency in milliseconds",
        "# TYPE ztm_avg_latency_ms gauge",
        f"ztm_avg_latency_ms {float(avg_latency):.4f}",
        "",
    ])
    return Response(content=body, media_type="text/plain; version=0.0.4")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
