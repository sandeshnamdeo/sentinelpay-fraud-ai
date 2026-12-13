"use client";

import { useCallback, useEffect, useState } from "react";

const API = (process.env.NEXT_PUBLIC_API_URL || "").replace(/\/$/, "");

type Factor = { feature: string; impact: number; direction: string };

type Txn = {
  transaction_id: string;
  attack_type: string;
  amount: number;
  hour: number;
  merchant_risk: number;
  distance_from_home_km: number;
  txns_last_hour: number;
  is_foreign: number;
  new_device: number;
  account_age_days: number;
  risk_score: number;
  decision: "APPROVE" | "REVIEW" | "BLOCK";
  xgboost_score: number;
  isolation_score: number;
  top_factors: Factor[];
  latency_ms: number;
};

const BUTTONS = [
  { key: "normal", label: "Normal payment" },
  { key: "card_testing", label: "Card testing" },
  { key: "account_takeover", label: "Account takeover" },
  { key: "large_cashout", label: "Large cash-out" },
  { key: "geo_impossibility", label: "Impossible location" },
];

const NAMES: Record<string, string> = {
  amount: "Amount",
  hour: "Hour of day",
  merchant_risk: "Merchant risk",
  distance_from_home_km: "Distance from home (km)",
  txns_last_hour: "Transactions in last hour",
  is_foreign: "Foreign transaction",
  new_device: "New device",
  account_age_days: "Account age (days)",
};

const BADGE = {
  APPROVE: "bg-emerald-500/15 text-emerald-300",
  REVIEW: "bg-amber-500/15 text-amber-300",
  BLOCK: "bg-red-500/15 text-red-300",
};

const METRICS = [
  { label: "PR-AUC", value: "0.8607" },
  { label: "ROC-AUC", value: "0.9379" },
  { label: "F1 score", value: "0.8528" },
];

const percent = (value: number) => `${(value * 100).toFixed(1)}%`;

async function simulate(query: string): Promise<Txn[]> {
  const response = await fetch(`${API}/simulate?${query}`, { cache: "no-store" });
  if (!response.ok) throw new Error("Request failed");
  const data = await response.json();
  return data.transactions;
}

export default function Home() {
  const [feed, setFeed] = useState<Txn[]>([]);
  const [selected, setSelected] = useState<Txn | null>(null);
  const [live, setLive] = useState(true);
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");
  const [stats, setStats] = useState({ scanned: 0, blocked: 0, value: 0, latency: 0 });
  const [briefs, setBriefs] = useState<Record<string, string>>({});
  const [explaining, setExplaining] = useState(false);

  const add = useCallback((items: Txn[]) => {
    const blocked = items.filter((t) => t.decision === "BLOCK");
    setError("");
    setFeed((old) => [...items, ...old].slice(0, 30));
    setSelected((old) => old ?? items[0]);
    setStats((s) => ({
      scanned: s.scanned + items.length,
      blocked: s.blocked + blocked.length,
      value: s.value + blocked.reduce((sum, t) => sum + t.amount, 0),
      latency: s.latency + items.reduce((sum, t) => sum + t.latency_ms, 0),
    }));
  }, []);

  useEffect(() => {
    if (!live) return;
    let stopped = false;
    let timer: ReturnType<typeof setTimeout>;
    const poll = async () => {
      try {
        const items = await simulate("count=2");
        if (!stopped) add(items);
      } catch {
        if (!stopped) setError("Cannot reach the server yet. It may be waking up (about 1 minute).");
      }
      if (!stopped) timer = setTimeout(poll, 4000);
    };
    poll();
    return () => {
      stopped = true;
      clearTimeout(timer);
    };
  }, [live, add]);

  const trigger = async (key: string) => {
    setBusy(key);
    try {
      const items = await simulate(key === "normal" ? "count=30" : `count=1&attack=${key}`);
      const item = key === "normal" ? items.find((t) => t.attack_type === "normal") : items[0];
      if (item) {
        add([item]);
        setSelected(item);
      }
    } catch {
      setError("Cannot reach the server yet. Please try again in a minute.");
    }
    setBusy("");
  };

  const explainSelected = async () => {
    if (!selected) return;
    const tx = selected;
    setExplaining(true);
    try {
      const response = await fetch(`${API}/explain`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          amount: tx.amount,
          decision: tx.decision,
          risk_score: Number(tx.risk_score.toFixed(3)),
          reasons: tx.top_factors.map(
            (f) => `${NAMES[f.feature] ?? f.feature} (${f.direction}, impact ${Math.abs(f.impact).toFixed(2)})`
          ),
          attack_type: tx.attack_type,
          distance_from_home_km: tx.distance_from_home_km,
          txns_last_hour: tx.txns_last_hour,
          is_foreign: tx.is_foreign,
          new_device: tx.new_device,
        }),
      });
      if (!response.ok) throw new Error("Explain request failed");
      const data = await response.json();
      setBriefs((prev) => ({ ...prev, [tx.transaction_id]: data.ai_summary }));
    } catch {
      setBriefs((prev) => ({
        ...prev,
        [tx.transaction_id]: "Could not reach Gemini right now. Please try again in a moment.",
      }));
    }
    setExplaining(false);
  };

  const cards = [
    { label: "Scanned", value: stats.scanned.toLocaleString() },
    { label: "Blocked", value: stats.blocked.toLocaleString() },
    { label: "Value blocked", value: Math.round(stats.value).toLocaleString() },
    { label: "Avg model time", value: stats.scanned ? `${(stats.latency / stats.scanned).toFixed(0)} ms` : "-" },
  ];

  const currentBrief = selected ? briefs[selected.transaction_id] : "";

  return (
    <main className="min-h-screen bg-slate-950 text-slate-100 p-4 md:p-8">
      <div className="mx-auto max-w-6xl space-y-4">
        <header>
          <h1 className="text-2xl font-bold">SentinelPay Fraud AI</h1>
          <p className="text-sm text-slate-400">Real-time fraud detection that explains every decision</p>
        </header>

        <section className="grid grid-cols-2 md:grid-cols-4 gap-3">
          {cards.map((card) => (
            <div key={card.label} className="rounded-xl border border-slate-800 bg-slate-900 p-4">
              <div className="text-xs text-slate-400">{card.label}</div>
              <div className="text-2xl font-semibold">{card.value}</div>
            </div>
          ))}
        </section>

        <section className="flex flex-wrap gap-2">
          {BUTTONS.map((button) => (
            <button
              key={button.key}
              onClick={() => trigger(button.key)}
              disabled={busy !== ""}
              className="rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-sm hover:bg-slate-800 disabled:opacity-50"
            >
              {busy === button.key ? "Checking..." : button.label}
            </button>
          ))}
          <button
            onClick={() => setLive(!live)}
            className="rounded-lg bg-sky-600 px-3 py-2 text-sm hover:bg-sky-500"
          >
            {live ? "Pause live feed" : "Start live feed"}
          </button>
        </section>

        {error && <p className="text-sm text-amber-300">{error}</p>}

        <section className="grid gap-4 md:grid-cols-2">
          <div className="rounded-xl border border-slate-800 bg-slate-900 p-4">
            <h2 className="mb-3 font-semibold">Live transactions</h2>
            {feed.length === 0 && <p className="text-sm text-slate-400">Waiting for the server...</p>}
            <ul className="max-h-[32rem] space-y-2 overflow-y-auto">
              {feed.map((t) => (
                <li key={t.transaction_id}>
                  <button
                    onClick={() => setSelected(t)}
                    className={`flex w-full items-center justify-between rounded-lg border p-3 text-left text-sm ${
                      selected?.transaction_id === t.transaction_id ? "border-sky-500" : "border-slate-800"
                    }`}
                  >
                    <span>
                      <span className="block font-mono text-xs text-slate-400">{t.transaction_id}</span>
                      Amount {t.amount.toFixed(2)}
                    </span>
                    <span className="flex items-center gap-3">
                      <span className="text-slate-400">{percent(t.risk_score)}</span>
                      <span className={`w-20 rounded-md py-1 text-center text-xs font-semibold ${BADGE[t.decision]}`}>
                        {t.decision}
                      </span>
                    </span>
                  </button>
                </li>
              ))}
            </ul>
          </div>

          <div className="rounded-xl border border-slate-800 bg-slate-900 p-4">
            <h2 className="mb-3 font-semibold">Why this decision?</h2>
            {!selected ? (
              <p className="text-sm text-slate-400">Click a transaction to inspect it.</p>
            ) : (
              <div className="space-y-4 text-sm">
                <div className="flex items-end justify-between">
                  <div>
                    <div className="text-4xl font-bold">{percent(selected.risk_score)}</div>
                    <div className="text-slate-400">risk score</div>
                  </div>
                  <span className={`rounded-md px-4 py-2 font-semibold ${BADGE[selected.decision]}`}>
                    {selected.decision}
                  </span>
                </div>
                <div className="grid grid-cols-2 gap-2 text-slate-300">
                  <div>XGBoost: {percent(selected.xgboost_score)}</div>
                  <div>Isolation Forest: {percent(selected.isolation_score)}</div>
                </div>
                <div className="rounded-lg border border-sky-500/30 bg-sky-950/30 p-3 space-y-2">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-xs font-semibold uppercase tracking-wide text-sky-300">
                      Gemini AI Analyst Brief
                    </span>
                    <button
                      onClick={explainSelected}
                      disabled={explaining}
                      className="rounded-md bg-sky-600 px-2.5 py-1 text-xs font-medium text-white hover:bg-sky-500 disabled:opacity-50"
                    >
                      {explaining ? "Analyzing..." : currentBrief ? "Regenerate" : "Explain with Gemini"}
                    </button>
                  </div>
                  <p className="text-xs leading-relaxed text-slate-200">
                    {currentBrief || "Click \"Explain with Gemini\" for a plain-English risk summary and recommended next step."}
                  </p>
                </div>
                <div className="space-y-2">
                  <div className="text-slate-400">Top factors (red raises risk, green lowers it)</div>
                  {selected.top_factors.map((factor) => {
                    const largest = Math.max(...selected.top_factors.map((f) => Math.abs(f.impact)), 0.0001);
                    return (
                      <div key={factor.feature}>
                        <div className="flex justify-between">
                          <span>{NAMES[factor.feature] ?? factor.feature}</span>
                          <span className="text-slate-400">{Math.abs(factor.impact).toFixed(2)}</span>
                        </div>
                        <div className="h-2 rounded bg-slate-800">
                          <div
                            className={`h-2 rounded ${factor.direction.startsWith("increase") ? "bg-red-400" : "bg-emerald-400"}`}
                            style={{ width: `${(Math.abs(factor.impact) / largest) * 100}%` }}
                          />
                        </div>
                      </div>
                    );
                  })}
                </div>
                <div className="grid grid-cols-2 gap-1 border-t border-slate-800 pt-3 text-xs text-slate-400">
                  {Object.entries(NAMES).map(([key, name]) => (
                    <div key={key}>
                      {name}: {String(selected[key as keyof Txn])}
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        </section>

        <section className="rounded-xl border border-slate-800 bg-slate-900 p-4">
          <h2 className="mb-2 font-semibold">Model performance</h2>
          <div className="flex flex-wrap gap-6">
            {METRICS.map((m) => (
              <div key={m.label}>
                <span className="text-slate-400 text-sm">{m.label} </span>
                <span className="text-lg font-semibold">{m.value}</span>
              </div>
            ))}
          </div>
          <p className="mt-2 text-xs text-slate-500">Measured on a test split of synthetic (computer-generated) data.</p>
        </section>
      </div>
    </main>
  );
}