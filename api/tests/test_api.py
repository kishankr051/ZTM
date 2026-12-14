"""
ZTM — api/tests/test_api.py
=============================
Async tests for all FastAPI endpoints.
Uses httpx AsyncClient + in-memory SQLite.

Run:
    python -m pytest api/tests/test_api.py -v
"""

import sys, os, pytest, pytest_asyncio
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from httpx import AsyncClient, ASGITransport
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker

import api.database as db_module
from api.database import Base, get_db
from api.main import app
import trust_engine.trust_engine as te


# ── Test DB (in-memory SQLite) ─────────────────────────────────────────────────

TEST_DB_URL = "sqlite+aiosqlite:///:memory:"
test_engine = create_async_engine(TEST_DB_URL, echo=False)
TestSession  = sessionmaker(test_engine, class_=AsyncSession, expire_on_commit=False)


async def override_get_db():
    async with TestSession() as session:
        yield session


@pytest_asyncio.fixture(autouse=True)
async def setup_db():
    """Create fresh tables before each test."""
    async with test_engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
        await conn.run_sync(Base.metadata.create_all)
    app.dependency_overrides[get_db] = override_get_db
    yield
    app.dependency_overrides.clear()


@pytest_asyncio.fixture
async def client():
    """Async HTTP client wired to the FastAPI app."""
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as c:
        yield c


# ── Mock trust engine ─────────────────────────────────────────────────────────

@pytest.fixture(autouse=True)
def mock_score_url(monkeypatch):
    """Replace score_url with a deterministic mock."""
    from trust_engine.trust_engine import TrustResult, Decision

    def fake_score(url, enrich=False, fast=False):
        is_bad = "phish" in url.lower() or "malware" in url.lower()
        score  = 5.0 if is_bad else 92.0
        dec    = Decision.BLOCK_HARD if is_bad else Decision.ALLOW
        return TrustResult(
            url=url, domain="test.com",
            trust_score=score, ml_score=1.0-score/100,
            decision=dec, reason="mock",
            latency_ms=1.0,
        )

    import api.main as main_module
    monkeypatch.setattr(main_module, "score_url", fake_score)


# ── Health ────────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_health(client):
    r = await client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


# ── /predict ──────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_predict_safe_url(client):
    r = await client.post("/predict", json={"url": "https://google.com"})
    assert r.status_code == 200
    data = r.json()
    assert "trust_score" in data
    assert "decision"    in data
    assert "reason"      in data
    assert "timestamp"   in data


@pytest.mark.asyncio
async def test_predict_malicious_url(client):
    r = await client.post("/predict", json={"url": "http://phish-site.xyz/login"})
    assert r.status_code == 200
    data = r.json()
    assert data["decision"] == "block_hard"
    assert data["trust_score"] < 20


@pytest.mark.asyncio
async def test_predict_returns_domain(client):
    r = await client.post("/predict", json={"url": "https://example.com/path"})
    assert r.status_code == 200
    assert "domain" in r.json()


@pytest.mark.asyncio
async def test_predict_stores_in_db(client):
    await client.post("/predict", json={"url": "https://stored-test.com"})
    r = await client.get("/logs?limit=5")
    assert r.status_code == 200
    logs = r.json()["logs"]
    assert len(logs) >= 1


# ── /logs ─────────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_logs_empty_initially(client):
    r = await client.get("/logs")
    assert r.status_code == 200
    data = r.json()
    assert data["total"] == 0
    assert data["logs"]  == []


@pytest.mark.asyncio
async def test_logs_pagination(client):
    # Insert 5 requests
    for i in range(5):
        await client.post("/predict", json={"url": f"https://site{i}.com"})

    r = await client.get("/logs?limit=3&offset=0")
    assert r.status_code == 200
    data = r.json()
    assert len(data["logs"]) == 3
    assert data["total"]     == 5


@pytest.mark.asyncio
async def test_logs_filter_by_decision(client):
    await client.post("/predict", json={"url": "https://safe-site.com"})
    await client.post("/predict", json={"url": "http://phish-bad.xyz"})

    r = await client.get("/logs?decision=block_hard")
    assert r.status_code == 200
    logs = r.json()["logs"]
    assert all(l["decision"] == "block_hard" for l in logs)


# ── /stats ────────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_stats_zero_when_empty(client):
    r = await client.get("/stats")
    assert r.status_code == 200
    data = r.json()
    assert data["total_requests"] == 0


@pytest.mark.asyncio
async def test_stats_counts_correctly(client):
    await client.post("/predict", json={"url": "https://good.com"})
    await client.post("/predict", json={"url": "http://phish-evil.xyz"})

    r    = await client.get("/stats")
    data = r.json()
    assert data["total_requests"] >= 2
    assert "avg_trust_score" in data
    assert "top_threats"     in data


# ── /feedback ─────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_feedback_accepted(client):
    r = await client.post("/feedback", json={
        "url": "https://false-positive.com",
        "correct_label": 0,
    })
    assert r.status_code == 200
    assert r.json()["status"] == "accepted"


@pytest.mark.asyncio
async def test_feedback_invalid_label_rejected(client):
    r = await client.post("/feedback", json={
        "url": "https://example.com",
        "correct_label": 99,   # invalid — must be 0 or 1
    })
    assert r.status_code == 422


# ── /whitelist & /blacklist ───────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_whitelist_add(client):
    r = await client.post("/whitelist/safe-bank.com")
    assert r.status_code == 200
    assert r.json()["list"] == "whitelist"


@pytest.mark.asyncio
async def test_blacklist_add(client):
    r = await client.post("/blacklist/evil-domain.xyz")
    assert r.status_code == 200
    assert r.json()["list"] == "blacklist"


# ── /model/info ───────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_model_info(client):
    r = await client.get("/model/info")
    assert r.status_code == 200
    data = r.json()
    assert "version"       in data
    assert "feature_count" in data