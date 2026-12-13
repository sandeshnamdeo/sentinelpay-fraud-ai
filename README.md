# SentinelPay Fraud AI

Real-time fraud transaction detection that explains its decisions.
Built for the MLH hackathon, problem statement PS14: Fraud Transaction Detection with Explainable AI.

- **Live demo:** https://sentinelpay-fraud-ai.vercel.app
- **API:** https://sentinelpay-fraud-ai.onrender.com/docs
- **Code:** https://github.com/sandeshnamdeo/sentinelpay-fraud-ai

> The API runs on a free server that sleeps when idle. The first load can take about a minute.

![SentinelPay dashboard](docs/dashboard.png)

## Features

- Live feed of simulated transactions, each marked APPROVE, REVIEW or BLOCK
- One-click fraud scenarios: card testing, account takeover, large cash-out, impossible location
- Top 5 reasons behind each score, using SHAP
- Hybrid scoring: XGBoost (known fraud patterns) and Isolation Forest (unusual behaviour)

## Architecture

```text
Next.js dashboard (Vercel)
        |
        |  HTTPS / JSON
        v
FastAPI service (Render, Docker)
        |
        +--> Simulator          creates demo transactions
        +--> XGBoost            70% of the risk score
        +--> Isolation Forest   30% of the risk score
        +--> SHAP               explains the XGBoost score
```

| Risk score | Decision |
|---|---|
| below 0.5 | APPROVE |
| 0.5 to below 0.7 | REVIEW |
| 0.7 and above | BLOCK |

## Input features

`amount`, `hour`, `merchant_risk`, `distance_from_home_km`, `txns_last_hour`, `is_foreign`, `new_device`, `account_age_days`

## Model results

Data: 50,000 synthetic transactions, 1,000 of them fraud (2%).
Test set: 10,000 transactions, 200 of them fraud. A transaction counts as flagged at a score of 0.5 or higher.

| Model | PR-AUC | ROC-AUC | F1 |
|---|---|---|---|
| XGBoost only | 0.8694 | 0.9728 | 0.8456 |
| Isolation Forest only | 0.4150 | 0.8951 | 0.1931 |
| **Hybrid (deployed)** | **0.8607** | **0.9379** | **0.8528** |

The hybrid has a slightly higher F1 than XGBoost alone, but lower PR-AUC and ROC-AUC.

### Confusion matrix (hybrid)

| | Predicted normal | Predicted fraud |
|---|---|---|
| **Actual normal** | 9,774 | 26 |
| **Actual fraud** | 32 | 168 |

Precision is 86.6% and recall is 84.0%.

## Limitations

- All data is computer-generated. The results do not show performance on real bank transactions.
- The demo fraud scenarios were designed by us and resemble patterns in the training data.
- SHAP factors explain the XGBoost part of the score, not the Isolation Forest part.

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Server status |
| POST | `/predict` | Score one transaction |
| GET | `/simulate` | Create and score demo transactions |
| GET | `/metrics` | Model results |

## Run locally (Windows PowerShell)

Needs Python 3.15 and Node.js.

Backend:

```powershell
cd backend
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn main:app --port 7860
```

Frontend (in a second terminal):

```powershell
cd frontend
npm install
"NEXT_PUBLIC_API_URL=http://localhost:7860" | Set-Content .env.local
npm run dev
```

Open http://localhost:3000.

To retrain the models, run these inside `backend`:

```powershell
python ml/generate_data.py
python ml/train.py
```

## Gemini AI Analyst Brief

SentinelPay integrates the **Google Gemini API** (`google-genai` SDK) through a FastAPI `POST /explain` endpoint to turn ML risk scores (XGBoost + Isolation Forest) and SHAP top factors into plain-English fraud analyst briefs on demand.

- **On-demand explanations:** Click **Explain with Gemini** inside the **Why this decision?** panel on any transaction to generate a concise risk summary and recommended next action.
- **Secure configuration:** Set `GEMINI_API_KEY` as a private backend environment variable (never exposed in the frontend or committed to Git).
