# 🛡️ Zero Trust Monitor (ZTM)

> **"Every URL is guilty until proven safe."**

A real-time network threat detection system that intercepts all outgoing traffic, scores each domain using machine learning, and makes instant block/warn/allow decisions — displayed on a live dashboard.

---

## 📸 Demo

```
  [DNS]  claude.ai              ✅ Allow    [100.0]  Domain in whitelist       0ms
  [DNS]  paypa1-login.xyz       🚫 Block    [  0.0]  Very high risk — blocked  9ms
  [DNS]  main.vscode-cdn.net    ⚠️  Warn    [ 52.3]  Moderate risk             8ms
  [DNS]  a-api.anthropic.com    ✅ Allow    [100.0]  Domain in whitelist       0ms
```

---

## 🧩 Architecture

```
[ Browser / OS ]
      │
      ▼
[ Scapy Interceptor ]     ← captures every DNS query + TCP connection
      │
      ▼ POST /predict
[ FastAPI Backend ]        ← scores domain in real-time
      │
      ├── [ XGBoost ML ]  ← 25 URL features, F1=0.83, AUC=0.92
      ├── [ Trust Engine ] ← whitelist / blacklist / hard rules
      └── [ SQLite DB ]   ← persists all decisions
      │
      ▼ WebSocket
[ React Dashboard ]        ← live feed, charts, URL tester
      │
[ Weekly Retraining ]      ← model improves from your feedback
```

---

## 🚀 Quick Start

### Prerequisites
- Python 3.10
- Node.js 20+
- [Npcap](https://npcap.com/#download) (Windows) — install with WinPcap compatibility mode

### 1. Clone and setup

```bash
git clone https://github.com/yourname/ztm.git
cd ztm

# Create virtual environment
py -3.10 -m venv venv
.\venv\Scripts\Activate.ps1   # Windows
source venv/bin/activate       # Linux/Mac

pip install -r requirements.txt
```

### 2. Train the model

```bash
# Download training data
python -c "
import urllib.request
urllib.request.urlretrieve(
    'https://raw.githubusercontent.com/faizann24/Using-machine-learning-to-detect-malicious-URLs/master/data/data.csv',
    'ml/data/labeled_urls_raw.csv'
)
"

python ml/data_prep.py          # ~5 min
python ml/model_training.py     # ~3 min
```

### 3. Start the API

```bash
uvicorn api.main:app --reload --port 8000
```

### 4. Start the dashboard

```bash
cd dashboard
npm install
npm run dev
# Open http://localhost:5173
```

### 5. Start the interceptor (run as Administrator)

```bash
# Find your interface name first
python interceptor/list_interfaces.py

# Start capturing
python interceptor/packet_capture.py "Wi-Fi"
```

Browse any website — decisions appear in the dashboard instantly.

---

## 📁 Project Structure

```
ztm/
├── interceptor/          Phase 1 — packet capture
│   ├── packet_capture.py     Scapy DNS + TCP sniffer
│   ├── list_interfaces.py    find your network interface
│   └── tests/
├── features/             Phase 2 — feature extraction
│   ├── feature_extractor.py  master orchestrator
│   ├── url_features.py       17 URL-based signals
│   ├── whois_cache.py        domain age with caching
│   ├── dns_features.py       MX, NS, TTL records
│   ├── ip_reputation.py      geolocation + AbuseIPDB
│   └── tests/
├── ml/                   Phase 3 — ML model
│   ├── data_prep.py          clean + extract features at scale
│   ├── model_training.py     XGBoost train + eval + plots
│   ├── merge_datasets.py     combine multiple datasets
│   └── tests/
├── trust_engine/         Phase 4 — scoring + decisions
│   ├── trust_engine.py       Zero Trust policy engine
│   └── tests/
├── api/                  Phase 5 — FastAPI backend
│   ├── main.py               9 endpoints + WebSocket
│   ├── database.py           SQLite via SQLAlchemy
│   ├── schemas.py            Pydantic models
│   └── tests/
├── dashboard/            Phase 5 — React frontend
│   └── src/App.jsx           live feed + charts + tester
├── retraining/           Phase 6 — self-improvement
│   ├── pipeline.py           weekly retrain + safety gate
│   ├── scheduler.py          runs every Sunday 02:00
│   └── tests/
├── models/               trained model artifacts
│   ├── model_xgb.pkl
│   └── feature_cols.pkl
├── logs/                 runtime data
│   ├── ztm.db                SQLite database
│   ├── captured_requests.jsonl
│   └── retrain_metrics.jsonl
├── monitoring/
│   └── prometheus.yml
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

---

## 🔗 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/predict` | Score a URL → trust result |
| `GET` | `/logs` | Recent scored requests |
| `GET` | `/stats` | Summary counts + averages |
| `POST` | `/feedback` | Submit label correction |
| `POST` | `/retrain` | Trigger retraining |
| `GET` | `/model/info` | Model version + metrics |
| `POST` | `/whitelist/{domain}` | Add to whitelist |
| `POST` | `/blacklist/{domain}` | Add to blacklist |
| `WS` | `/ws/feed` | Live WebSocket feed |

### Example

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"url": "https://paypa1-login.xyz/verify"}'

# Response:
{
  "domain": "paypa1-login.xyz",
  "trust_score": 0.0,
  "decision": "block_hard",
  "reason": "Very high risk — blocked",
  "latency_ms": 9.0
}
```

---

## 🤖 How the ML Works

### Features (25 signals per domain)

| Category | Features |
|----------|----------|
| URL structure | length, entropy, subdomain count, special chars, digit ratio |
| Keywords | phishing keywords (login/verify/secure), brand impersonation |
| TLD | risky TLD (.xyz, .tk, .ml, .top, etc.) |
| WHOIS | domain age, registrar, privacy shield |
| DNS | MX records, NS count, TTL, SPF |
| IP | geolocation, datacenter hosting, abuse score |

### Decision thresholds

| Trust Score | Decision | Action |
|-------------|----------|--------|
| 80–100 | ✅ Allow | Silent pass-through |
| 50–79 | ⚠️ Warn | Yellow banner |
| 20–49 | 🔶 Soft block | Blocked, user can override |
| 0–19 | 🚫 Hard block | Blocked, no override |

### Hard rules (override ML)

- Domain in **whitelist** → always Allow (score=100)
- Domain in **blacklist** → always Hard Block (score=0)
- IP address in URL + phish keyword → Hard Block
- New domain (<14 days) + brand keyword → Hard Block

---

## 📊 Model Performance

| Metric | Value |
|--------|-------|
| F1 Score | 0.83 |
| AUC-ROC | 0.92 |
| Avg inference latency | <10ms |
| Training samples | 202,628 |

> F1 reaches ~0.95 when WHOIS/DNS features are added to training data (Phase 6 roadmap).

---

## 🐳 Docker Deployment

```bash
# Build
docker build -t ztm-api .

# Run with persistent storage
docker run -p 8000:8000 \
  -v $(pwd)/models:/app/models \
  -v $(pwd)/logs:/app/logs \
  -e ABUSEIPDB_KEY=your_key_here \
  ztm-api

# Full stack (API + Prometheus + Grafana)
docker-compose up -d
# Grafana: http://localhost:3001  (admin / ztm_admin)
```

---

## 🔄 Retraining Loop

The model improves automatically over time:

```
User sees false positive in dashboard
    → clicks "mark as safe" (feedback)
    → stored in SQLite feedback table

Every Sunday 02:00 AM:
    → pipeline.py pulls last 7 days of feedback
    → merges with base training data
    → retrains XGBoost
    → safety gate: only deploys if new F1 ≥ old F1
    → logs metrics to retrain_metrics.jsonl
```

Run manually:
```bash
python retraining/pipeline.py --force
```

---

## 🧪 Running Tests

```bash
# All phases
python -m pytest interceptor/tests/ features/tests/ ml/tests/ \
  trust_engine/tests/ api/tests/ retraining/tests/ -v

# Individual phase
python -m pytest trust_engine/tests/test_trust.py -v
```

**Total: 106 tests across 6 phases.**

---

## ⚙️ Environment Variables

Create a `.env` file in the project root:

```env
# AbuseIPDB (free at https://www.abuseipdb.com/register)
# Without this, IP abuse scores show -1
ABUSEIPDB_KEY=your_key_here

# Optional: VirusTotal
VIRUSTOTAL_KEY=your_key_here
```

---

## 🗺️ Roadmap

- [ ] WHOIS/DNS features in training data (→ F1 > 0.95)
- [ ] BERT URL encoder for obfuscated phishing (`paypa1`, `g00gle`)
- [ ] Browser extension for visual blocking overlay
- [ ] Federated learning for distributed retraining
- [ ] Explainable AI (SHAP) scores in dashboard
- [ ] Cloud deployment (AWS/GCP) with auto-scaling

---

## 📚 Tech Stack

| Layer | Technology |
|-------|-----------|
| Packet capture | Scapy + Npcap |
| Feature engineering | tldextract, python-whois, dnspython |
| ML model | XGBoost, scikit-learn |
| API | FastAPI, uvicorn, SQLAlchemy |
| Database | SQLite (aiosqlite) |
| Dashboard | React, Recharts, Vite |
| Scheduling | schedule |
| Deployment | Docker, docker-compose |
| Monitoring | Prometheus, Grafana |

---

## 👥 Team

- **ML / Security / Data Lead** — feature engineering, model training, trust engine
- **Backend / Integration Lead** — API, interceptor, deployment

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

---

> *"Every line of code we write is another line of defense."*