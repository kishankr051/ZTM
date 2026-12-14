import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import axios from "axios";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Line,
  LineChart,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

const API = (import.meta.env.VITE_API_URL || "http://localhost:8000").replace(/\/$/, "");
const WS = API.replace(/^http/, "ws") + "/ws/feed";

const DECISIONS = {
  allow: { label: "Allow", short: "Allow", color: "#14795d", bg: "#dcf5eb", priority: 4 },
  warn: { label: "Warn", short: "Warn", color: "#94600d", bg: "#fff0d4", priority: 2 },
  block_soft: { label: "Soft block", short: "Soft", color: "#b84f24", bg: "#ffe6d8", priority: 1 },
  block_hard: { label: "Hard block", short: "Hard", color: "#aa2635", bg: "#ffe1e6", priority: 0 },
};

const REVIEW_DECISIONS = new Set(["warn", "block_soft", "block_hard"]);

function Badge({ decision }) {
  const item = DECISIONS[decision] || DECISIONS.warn;
  return (
    <span className="badge" style={{ color: item.color, background: item.bg }}>
      {item.label}
    </span>
  );
}

function Priority({ decision }) {
  if (decision === "block_hard") return <span className="priority critical">Critical</span>;
  if (decision === "block_soft") return <span className="priority high">High</span>;
  if (decision === "warn") return <span className="priority medium">Medium</span>;
  return <span className="priority low">Low</span>;
}

function ScoreBar({ score = 0 }) {
  const value = Number(score || 0);
  const color = value >= 80 ? "#14795d" : value >= 50 ? "#94600d" : value >= 20 ? "#b84f24" : "#aa2635";
  return (
    <div className="score">
      <div className="scoreTrack">
        <div className="scoreFill" style={{ width: `${Math.max(0, Math.min(100, value))}%`, background: color }} />
      </div>
      <span style={{ color }}>{value.toFixed(0)}</span>
    </div>
  );
}

function Stat({ label, value, tone, sub, accent }) {
  return (
    <section className="stat" style={{ borderTopColor: accent || "transparent" }}>
      <div className="statValue" style={{ color: tone }}>{value ?? 0}</div>
      <div className="statLabel">{label}</div>
      {sub ? <div className="statSub">{sub}</div> : null}
    </section>
  );
}

function Panel({ title, eyebrow, action, children }) {
  return (
    <section className="panel">
      <div className="panelHead">
        <div>
          {eyebrow ? <p className="panelEyebrow">{eyebrow}</p> : null}
          <h2>{title}</h2>
        </div>
        {action}
      </div>
      {children}
    </section>
  );
}

function formatTime(value) {
  if (!value) return "unknown";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return "unknown";
  return date.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
}

function reasonBucket(reason = "") {
  const text = reason.toLowerCase();
  if (text.includes("whitelist")) return "Trusted list";
  if (text.includes("blacklist")) return "Blocked list";
  if (text.includes("phish") || text.includes("brand")) return "Impersonation";
  if (text.includes("dns") || text.includes("resolve")) return "DNS failure";
  if (text.includes("new domain") || text.includes("old")) return "Domain age";
  if (text.includes("abuse")) return "IP reputation";
  if (text.includes("risk")) return "Risk threshold";
  return "Model score";
}

export default function App() {
  const [logs, setLogs] = useState([]);
  const [stats, setStats] = useState(null);
  const [modelInfo, setModelInfo] = useState(null);
  const [connected, setConnected] = useState(false);
  const [health, setHealth] = useState("checking");
  const [testUrl, setTestUrl] = useState("");
  const [testResult, setTestResult] = useState(null);
  const [testing, setTesting] = useState(false);
  const [filter, setFilter] = useState("review");
  const [search, setSearch] = useState("");
  const [scoreCeiling, setScoreCeiling] = useState(100);
  const [adminToken, setAdminToken] = useState("");
  const [selectedId, setSelectedId] = useState(null);
  const wsRef = useRef(null);

  const adminHeaders = useMemo(
    () => (adminToken.trim() ? { "X-Admin-Token": adminToken.trim() } : {}),
    [adminToken],
  );

  const fetchData = useCallback(async () => {
    try {
      const [logsRes, statsRes, modelRes, healthRes] = await Promise.all([
        axios.get(`${API}/logs?limit=150`),
        axios.get(`${API}/stats`),
        axios.get(`${API}/model/info`),
        axios.get(`${API}/health`),
      ]);
      const nextLogs = logsRes.data.logs || [];
      setLogs(nextLogs);
      setStats(statsRes.data);
      setModelInfo(modelRes.data);
      setHealth(healthRes.data.status || "ok");
      setSelectedId((current) => current || nextLogs[0]?.id || nextLogs[0]?.timestamp || null);
    } catch (err) {
      setHealth("offline");
      console.error(err);
    }
  }, []);

  useEffect(() => {
    fetchData();
  }, [fetchData]);

  useEffect(() => {
    let retryTimer;
    function connect() {
      const ws = new WebSocket(WS);
      wsRef.current = ws;
      ws.onopen = () => setConnected(true);
      ws.onclose = () => {
        setConnected(false);
        retryTimer = setTimeout(connect, 2500);
      };
      ws.onerror = () => ws.close();
      ws.onmessage = (event) => {
        const entry = JSON.parse(event.data);
        setLogs((prev) => [entry, ...prev].slice(0, 150));
        setSelectedId(entry.id || entry.timestamp || entry.domain);
        axios.get(`${API}/stats`).then((r) => setStats(r.data)).catch(() => {});
      };
    }
    connect();
    return () => {
      clearTimeout(retryTimer);
      wsRef.current?.close();
    };
  }, []);

  const selectedLog = useMemo(() => {
    if (!logs.length) return null;
    return logs.find((log) => (log.id || log.timestamp || log.domain) === selectedId) || logs[0];
  }, [logs, selectedId]);

  const insight = useMemo(() => {
    const total = stats?.total_requests || logs.length || 0;
    const blocked = (stats?.blocked_hard || 0) + (stats?.blocked_soft || 0);
    const reviewQueue = logs.filter((log) => REVIEW_DECISIONS.has(log.decision)).length;
    const blockRate = total ? Math.round((blocked / total) * 100) : 0;
    const avgTrust = Number(stats?.avg_trust_score || 0);
    const highRisk = logs.filter((log) => Number(log.trust_score) < 50).length;
    const posture = health === "offline"
      ? "Offline"
      : blockRate >= 35 || highRisk >= 10
        ? "Elevated"
        : blockRate >= 15 || reviewQueue >= 5
          ? "Watch"
          : "Stable";
    return { total, blocked, reviewQueue, blockRate, avgTrust, highRisk, posture };
  }, [health, logs, stats]);

  const timeline = useMemo(
    () => logs.slice(0, 36).reverse().map((log, i) => ({
      i,
      domain: log.domain,
      score: Number(log.trust_score || 0),
      latency: Number(log.latency_ms || 0),
      decision: log.decision,
    })),
    [logs],
  );

  const visibleLogs = useMemo(() => {
    const needle = search.trim().toLowerCase();
    return logs
      .filter((log) => {
        if (filter === "review" && !REVIEW_DECISIONS.has(log.decision)) return false;
        if (filter !== "all" && filter !== "review" && log.decision !== filter) return false;
        if (Number(log.trust_score || 0) > Number(scoreCeiling)) return false;
        if (!needle) return true;
        return `${log.domain || ""} ${log.url || ""} ${log.reason || ""}`.toLowerCase().includes(needle);
      })
      .sort((a, b) => {
        const pa = DECISIONS[a.decision]?.priority ?? 5;
        const pb = DECISIONS[b.decision]?.priority ?? 5;
        if (pa !== pb) return pa - pb;
        return Number(a.trust_score || 0) - Number(b.trust_score || 0);
      });
  }, [filter, logs, scoreCeiling, search]);

  const decisionData = useMemo(() => stats ? [
    { name: "Allow", value: stats.allowed, color: DECISIONS.allow.color },
    { name: "Warn", value: stats.warned, color: DECISIONS.warn.color },
    { name: "Soft", value: stats.blocked_soft, color: DECISIONS.block_soft.color },
    { name: "Hard", value: stats.blocked_hard, color: DECISIONS.block_hard.color },
  ] : [], [stats]);

  const reasonData = useMemo(() => {
    const counts = new Map();
    logs.forEach((log) => {
      if (!REVIEW_DECISIONS.has(log.decision)) return;
      const key = reasonBucket(log.reason);
      counts.set(key, (counts.get(key) || 0) + 1);
    });
    return Array.from(counts, ([name, value]) => ({ name, value }))
      .sort((a, b) => b.value - a.value)
      .slice(0, 6);
  }, [logs]);

  const domainData = useMemo(() => {
    const counts = new Map();
    logs.forEach((log) => counts.set(log.domain, (counts.get(log.domain) || 0) + 1));
    return Array.from(counts, ([domain, hits]) => ({ domain, hits }))
      .filter((item) => item.domain)
      .sort((a, b) => b.hits - a.hits)
      .slice(0, 8);
  }, [logs]);

  async function scoreUrl(enrich = false) {
    if (!testUrl.trim()) return;
    setTesting(true);
    setTestResult(null);
    try {
      const res = await axios.post(`${API}/predict`, { url: testUrl.trim(), enrich });
      setTestResult(res.data);
      fetchData();
    } catch (err) {
      setTestResult({ error: err.response?.data?.detail || err.message });
    } finally {
      setTesting(false);
    }
  }

  async function sendFeedback(url, label) {
    await axios.post(`${API}/feedback`, { url, correct_label: label });
    fetchData();
  }

  async function updateList(kind, domain) {
    await axios.post(`${API}/${kind}/${domain}`, null, { headers: adminHeaders });
    fetchData();
  }

  async function retrain() {
    await axios.post(`${API}/retrain`, null, { headers: adminHeaders });
    setModelInfo((prev) => ({ ...prev, version: `${prev?.version || "model"} - retraining` }));
  }

  return (
    <main className="app">
      <style>{styles}</style>

      <header className="topbar">
        <div>
          <p className="eyebrow">Zero Trust Monitor</p>
          <h1>Threat operations dashboard</h1>
        </div>
        <div className="statusCluster">
          <span className={`posture ${insight.posture.toLowerCase()}`}>{insight.posture}</span>
          <span className={health === "offline" ? "pill danger" : "pill ok"}>API {health}</span>
          <span className={connected ? "pill ok" : "pill danger"}>Feed {connected ? "live" : "offline"}</span>
          <button className="ghostBtn" onClick={fetchData}>Refresh</button>
        </div>
      </header>

      <section className="opsBand">
        <div className="scanner">
          <label>URL investigation</label>
          <div className="inputRow">
            <input
              value={testUrl}
              onChange={(e) => setTestUrl(e.target.value)}
              onKeyDown={(e) => e.key === "Enter" && scoreUrl(false)}
              placeholder="https://paypa1-login.xyz/verify"
            />
            <button onClick={() => scoreUrl(false)} disabled={testing}>{testing ? "Scoring" : "Fast score"}</button>
            <button className="secondaryBtn" onClick={() => scoreUrl(true)} disabled={testing}>Enrich</button>
          </div>
          {testResult?.error ? <p className="errorText">{testResult.error}</p> : null}
        </div>

        <div className="adminBox">
          <label>Managed actions</label>
          <div className="inputRow">
            <input
              value={adminToken}
              onChange={(e) => setAdminToken(e.target.value)}
              placeholder="Admin token if configured"
              type="password"
            />
            <button className="secondaryBtn" onClick={retrain}>Retrain</button>
          </div>
        </div>
      </section>

      {testResult && !testResult.error ? (
        <section className="resultStrip">
          <Badge decision={testResult.decision} />
          <ScoreBar score={testResult.trust_score} />
          <strong>{testResult.domain}</strong>
          <span>{testResult.reason}</span>
          <span>{Number(testResult.latency_ms).toFixed(0)} ms</span>
        </section>
      ) : null}

      <section className="statsGrid">
        <Stat label="Total requests" value={insight.total} sub="events recorded" accent="#6a5acd" />
        <Stat label="Review queue" value={insight.reviewQueue} tone="#b84f24" sub="needs attention" accent="#b84f24" />
        <Stat label="Block rate" value={`${insight.blockRate}%`} tone="#aa2635" sub={`${insight.blocked} blocked`} accent="#aa2635" />
        <Stat label="Avg trust" value={insight.avgTrust.toFixed(1)} sub={`${stats?.avg_latency_ms?.toFixed?.(0) || 0} ms avg`} accent="#14795d" />
        <Stat label="Hard blocked" value={stats?.blocked_hard} tone={DECISIONS.block_hard.color} sub="no override" accent={DECISIONS.block_hard.color} />
        <Stat label="Warned" value={stats?.warned} tone={DECISIONS.warn.color} sub="user caution" accent={DECISIONS.warn.color} />
      </section>

      <section className="dashboardGrid">
        <Panel title="Trust signal" eyebrow="Last 36 decisions">
          <ResponsiveContainer width="100%" height={235}>
            <LineChart data={timeline}>
              <CartesianGrid strokeDasharray="3 3" stroke="#dfe3e8" />
              <XAxis dataKey="i" hide />
              <YAxis domain={[0, 100]} tick={{ fontSize: 11 }} />
              <Tooltip
                formatter={(value, name) => [Number(value).toFixed(1), name === "score" ? "trust" : name]}
                labelFormatter={(i) => timeline[i]?.domain || ""}
              />
              <Line type="monotone" dataKey="score" stroke="#3454d1" strokeWidth={2} dot={{ r: 3 }} isAnimationActive={false} />
              <Line type="monotone" dataKey="latency" stroke="#0f766e" strokeWidth={1.5} dot={false} isAnimationActive={false} />
            </LineChart>
          </ResponsiveContainer>
        </Panel>

        <Panel title="Decision mix" eyebrow="Current dataset">
          <ResponsiveContainer width="100%" height={235}>
            <PieChart>
              <Pie data={decisionData} dataKey="value" nameKey="name" innerRadius={54} outerRadius={86} paddingAngle={3}>
                {decisionData.map((item) => <Cell key={item.name} fill={item.color} />)}
              </Pie>
              <Tooltip />
            </PieChart>
          </ResponsiveContainer>
          <div className="legendGrid">
            {decisionData.map((item) => (
              <span key={item.name}><i style={{ background: item.color }} />{item.name}: {item.value || 0}</span>
            ))}
          </div>
        </Panel>

        <Panel title="Risk drivers" eyebrow="Review queue reasons">
          <ResponsiveContainer width="100%" height={235}>
            <BarChart data={reasonData} layout="vertical" margin={{ left: 8, right: 12 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#dfe3e8" />
              <XAxis type="number" allowDecimals={false} tick={{ fontSize: 11 }} />
              <YAxis dataKey="name" type="category" width={96} tick={{ fontSize: 11 }} />
              <Tooltip />
              <Bar dataKey="value" fill="#6a5acd" radius={[0, 4, 4, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </Panel>
      </section>

      <section className="managementGrid">
        <Panel
          title="Managed review queue"
          eyebrow={`${visibleLogs.length} matching events`}
          action={
            <div className="filters">
              <input value={search} onChange={(e) => setSearch(e.target.value)} placeholder="Search domain or reason" />
              <select value={filter} onChange={(e) => setFilter(e.target.value)}>
                <option value="review">Needs review</option>
                <option value="all">All decisions</option>
                <option value="allow">Allow</option>
                <option value="warn">Warn</option>
                <option value="block_soft">Soft block</option>
                <option value="block_hard">Hard block</option>
              </select>
              <select value={scoreCeiling} onChange={(e) => setScoreCeiling(e.target.value)}>
                <option value="100">Any score</option>
                <option value="79">Below 80</option>
                <option value="49">Below 50</option>
                <option value="19">Below 20</option>
              </select>
            </div>
          }
        >
          <div className="tableWrap">
            <table>
              <thead>
                <tr>
                  <th>Priority</th>
                  <th>Decision</th>
                  <th>Domain</th>
                  <th>Trust</th>
                  <th>Reason</th>
                  <th>Seen</th>
                  <th>Actions</th>
                </tr>
              </thead>
              <tbody>
                {visibleLogs.map((log, i) => {
                  const rowId = log.id || log.timestamp || log.domain;
                  return (
                    <tr
                      key={`${rowId}-${i}`}
                      className={selectedLog === log ? "selectedRow" : ""}
                      onClick={() => setSelectedId(rowId)}
                    >
                      <td><Priority decision={log.decision} /></td>
                      <td><Badge decision={log.decision} /></td>
                      <td className="mono">{log.domain}</td>
                      <td><ScoreBar score={log.trust_score} /></td>
                      <td className="reason">{log.reason}</td>
                      <td>{formatTime(log.timestamp)}</td>
                      <td className="actions" onClick={(e) => e.stopPropagation()}>
                        <button title="Mark as safe" onClick={() => sendFeedback(log.url, 0)}>Safe</button>
                        <button title="Mark as malicious" onClick={() => sendFeedback(log.url, 1)}>Bad</button>
                        <button title="Whitelist domain" onClick={() => updateList("whitelist", log.domain)}>Trust</button>
                        <button title="Blacklist domain" onClick={() => updateList("blacklist", log.domain)}>Block</button>
                      </td>
                    </tr>
                  );
                })}
                {!visibleLogs.length ? (
                  <tr>
                    <td colSpan="7" className="empty">No matching requests. Score a URL or start the interceptor.</td>
                  </tr>
                ) : null}
              </tbody>
            </table>
          </div>
        </Panel>

        <aside className="sideStack">
          <Panel title="Selected event" eyebrow="Triage detail">
            {selectedLog ? (
              <div className="detail">
                <div className="detailHead">
                  <Badge decision={selectedLog.decision} />
                  <ScoreBar score={selectedLog.trust_score} />
                </div>
                <h3>{selectedLog.domain}</h3>
                <p>{selectedLog.reason}</p>
                <div className="kv"><span>URL</span><strong>{selectedLog.url}</strong></div>
                <div className="kv"><span>ML score</span><strong>{Number(selectedLog.ml_score || 0).toFixed(4)}</strong></div>
                <div className="kv"><span>Latency</span><strong>{Number(selectedLog.latency_ms || 0).toFixed(0)} ms</strong></div>
                <div className="kv"><span>Enriched</span><strong>{selectedLog.enriched ? "yes" : "no"}</strong></div>
                <div className="detailActions">
                  <button onClick={() => sendFeedback(selectedLog.url, 0)}>Mark safe</button>
                  <button className="dangerBtn" onClick={() => updateList("blacklist", selectedLog.domain)}>Block domain</button>
                </div>
              </div>
            ) : <p className="muted">Select an event to inspect it.</p>}
          </Panel>

          <Panel title="Model and runtime" eyebrow="Control plane">
            <div className="kv"><span>API</span><strong>{API}</strong></div>
            <div className="kv"><span>Model mode</span><strong>{modelInfo?.version || "unknown"}</strong></div>
            <div className="kv"><span>F1 score</span><strong>{modelInfo?.f1_score?.toFixed?.(4) || "not trained"}</strong></div>
            <div className="kv"><span>AUC ROC</span><strong>{modelInfo?.auc_roc?.toFixed?.(4) || "not trained"}</strong></div>
            <div className="kv"><span>Features</span><strong>{modelInfo?.feature_count || 0}</strong></div>
            <div className="kv"><span>Last trained</span><strong>{modelInfo?.last_retrained?.slice?.(0, 10) || "fallback active"}</strong></div>
          </Panel>

          <Panel title="Frequent domains" eyebrow="Volume hotspots">
            {domainData.length ? domainData.map((item) => (
              <div className="listItem" key={item.domain}>
                <span className="mono">{item.domain}</span>
                <strong>{item.hits}</strong>
              </div>
            )) : <p className="muted">No traffic yet.</p>}
          </Panel>
        </aside>
      </section>
    </main>
  );
}

const styles = `
  * { box-sizing: border-box; }
  body { margin: 0; background: #eef1f4; color: #20242a; font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }
  .app { min-height: 100vh; padding: 22px; }
  .topbar { display: flex; align-items: center; justify-content: space-between; gap: 20px; margin: 0 auto 18px; max-width: 1480px; }
  .eyebrow, .panelEyebrow { margin: 0 0 5px; color: #65707b; font-size: 12px; font-weight: 800; text-transform: uppercase; }
  h1 { margin: 0; font-size: 30px; line-height: 1.1; font-weight: 800; }
  h2 { margin: 0; font-size: 15px; font-weight: 800; }
  h3 { margin: 13px 0 6px; font-size: 16px; overflow-wrap: anywhere; }
  .statusCluster { display: flex; align-items: center; justify-content: flex-end; gap: 8px; flex-wrap: wrap; }
  .pill, .badge, .priority, .posture { display: inline-flex; align-items: center; justify-content: center; min-height: 24px; padding: 3px 9px; border-radius: 999px; font-size: 12px; font-weight: 800; white-space: nowrap; }
  .pill.ok { background: #dcf5eb; color: #14795d; }
  .pill.danger { background: #ffe1e6; color: #aa2635; }
  .posture { background: #e8e9ff; color: #3730a3; }
  .posture.elevated { background: #ffe1e6; color: #aa2635; }
  .posture.watch { background: #fff0d4; color: #94600d; }
  .posture.offline { background: #e5e7eb; color: #525963; }
  .priority.critical { background: #ffe1e6; color: #aa2635; }
  .priority.high { background: #ffe6d8; color: #b84f24; }
  .priority.medium { background: #fff0d4; color: #94600d; }
  .priority.low { background: #dcf5eb; color: #14795d; }
  button, select, input { font: inherit; }
  button { min-height: 36px; border: 0; border-radius: 7px; padding: 0 13px; color: #fff; background: #3454d1; font-weight: 800; cursor: pointer; white-space: nowrap; }
  button:disabled { opacity: .6; cursor: wait; }
  .ghostBtn, .secondaryBtn { color: #27325f; background: #e1e7ff; }
  .dangerBtn { background: #aa2635; }
  .opsBand, .statsGrid, .dashboardGrid, .managementGrid, .resultStrip { max-width: 1480px; margin-left: auto; margin-right: auto; }
  .opsBand { display: grid; grid-template-columns: minmax(0, 1.35fr) minmax(310px, .65fr); gap: 14px; margin-bottom: 14px; }
  .scanner, .adminBox, .panel, .stat, .resultStrip { background: #fbfcfd; border: 1px solid #d8dde4; border-radius: 8px; box-shadow: 0 1px 2px rgba(16, 24, 40, .04); }
  .scanner, .adminBox { padding: 14px; }
  label { display: block; margin-bottom: 7px; color: #5a6470; font-size: 12px; font-weight: 800; }
  .inputRow { display: flex; gap: 8px; }
  input, select { width: 100%; min-height: 36px; border: 1px solid #c8d0da; border-radius: 7px; padding: 0 11px; color: #20242a; background: #fff; outline: none; }
  input:focus, select:focus { border-color: #3454d1; box-shadow: 0 0 0 3px #e1e7ff; }
  .errorText { margin: 8px 0 0; color: #aa2635; font-size: 12px; }
  .resultStrip { display: flex; align-items: center; gap: 14px; flex-wrap: wrap; padding: 12px 14px; margin-bottom: 14px; }
  .resultStrip span:last-child { margin-left: auto; color: #65707b; }
  .statsGrid { display: grid; grid-template-columns: repeat(6, minmax(130px, 1fr)); gap: 12px; margin-bottom: 14px; }
  .stat { padding: 14px; min-height: 98px; border-top: 4px solid transparent; }
  .statValue { font-size: 27px; font-weight: 850; line-height: 1; }
  .statLabel { margin-top: 8px; color: #515b66; font-size: 13px; font-weight: 800; }
  .statSub { margin-top: 4px; color: #74808c; font-size: 12px; }
  .dashboardGrid { display: grid; grid-template-columns: minmax(0, 1.25fr) minmax(290px, .7fr) minmax(320px, .85fr); gap: 14px; margin-bottom: 14px; }
  .managementGrid { display: grid; grid-template-columns: minmax(0, 1fr) 370px; gap: 14px; align-items: start; }
  .sideStack { display: grid; gap: 14px; }
  .panel { padding: 15px; }
  .panelHead { display: flex; align-items: flex-start; justify-content: space-between; gap: 12px; margin-bottom: 13px; }
  .filters { display: grid; grid-template-columns: minmax(210px, 1fr) 150px 130px; gap: 8px; min-width: 520px; }
  .legendGrid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; font-size: 12px; color: #515b66; }
  .legendGrid span { display: flex; align-items: center; gap: 7px; }
  .legendGrid i { display: inline-block; width: 9px; height: 9px; border-radius: 999px; }
  .tableWrap { overflow: auto; max-height: 560px; }
  table { width: 100%; border-collapse: collapse; min-width: 1080px; font-size: 12px; }
  th { position: sticky; top: 0; z-index: 1; background: #fbfcfd; color: #65707b; text-align: left; padding: 9px 10px; border-bottom: 1px solid #d8dde4; }
  td { padding: 9px 10px; border-bottom: 1px solid #e8ecf1; vertical-align: middle; }
  tbody tr { cursor: pointer; }
  tbody tr:hover, .selectedRow { background: #f4f7fb; }
  .mono { max-width: 250px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; font-family: "SFMono-Regular", Consolas, monospace; }
  .reason { max-width: 390px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; color: #515b66; }
  .actions { display: flex; gap: 6px; min-width: 238px; }
  .actions button { min-height: 30px; padding: 0 9px; color: #2d333a; background: #e7ebf0; font-size: 12px; }
  .score { display: flex; align-items: center; gap: 7px; min-width: 100px; font-weight: 800; }
  .scoreTrack { width: 72px; height: 7px; border-radius: 999px; overflow: hidden; background: #e0e5eb; }
  .scoreFill { height: 100%; border-radius: 999px; }
  .detail p { margin: 0 0 12px; color: #515b66; line-height: 1.45; }
  .detailHead, .detailActions { display: flex; align-items: center; gap: 9px; flex-wrap: wrap; }
  .detailActions { margin-top: 13px; }
  .listItem, .kv { display: flex; align-items: center; justify-content: space-between; gap: 12px; padding: 9px 0; border-bottom: 1px solid #e8ecf1; font-size: 13px; }
  .kv span, .muted { color: #65707b; }
  .kv strong { text-align: right; overflow-wrap: anywhere; }
  .empty { color: #65707b; text-align: center; padding: 26px; }
  @media (max-width: 1180px) {
    .opsBand, .dashboardGrid, .managementGrid { grid-template-columns: 1fr; }
    .statsGrid { grid-template-columns: repeat(3, minmax(0, 1fr)); }
    .filters { min-width: 0; }
  }
  @media (max-width: 760px) {
    .app { padding: 14px; }
    .topbar { flex-direction: column; align-items: stretch; }
    h1 { font-size: 24px; }
    .inputRow, .filters { grid-template-columns: 1fr; flex-direction: column; }
    .statsGrid { grid-template-columns: 1fr; }
    .statusCluster { justify-content: flex-start; }
    .resultStrip span:last-child { margin-left: 0; }
  }
`;
