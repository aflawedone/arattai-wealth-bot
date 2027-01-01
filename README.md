# Arth-AI — 24/7 Personal Wealth, Stock & Tax Telegram Bot

Arth-AI is a modular, production-ready Telegram bot built with **FastAPI**, **python-telegram-bot**, **scikit-learn**, **yfinance**, **matplotlib**, and **Neon PostgreSQL**, designed for 100% free-tier 24/7 hosting on **Render** + **UptimeRobot**.

---

## Features & Bot Commands

| Command | Example | Description |
|---|---|---|
| `/start` | `/start` | Displays interactive button menu and command examples. |
| `/indices` | `/indices`, `/sensex`, `/nasdaq` | Shows live BSE Sensex, Nifty 50, Nasdaq Composite, Nasdaq-100, and S&P 500 points, growth/loss, and Past Day vs Today comparison. |
| `/search <company>` | `/search Reliance`, `/search Tata` | Searches companies/indices by name or ticker, displays **both NSE (`.NS`) and BSE (`.BO`)** side-by-side with growth/loss points, and compares Past Day vs Today rise/fall. |
| `/predict <ticker>` | `/predict TCS.NS`, `/predict NVDA` | Auto-detects `.NS` for Indian tickers; computes RSI(14), MACD, 20/50-DMA, Ridge 15D forecast, support/resistance, P/E, ROE, and sends a dark-mode PNG chart. |
| `/screen <sector>` | `/screen IT`, `/screen US_TECH` | Screens sector leaders for `ROE > 15%`, `Debt/Equity < 1.0`, and positive EPS growth; ranks top 3 picks. |
| `/trends` | `/trends` | Compares 30D & 90D momentum across `SOXX`, `XLK`, `ICLN`, `^CNXIT`, `^CNXPHARMA`, `^CNXAUTO`, `^NSEBANK`. |
| `/ipo` | `/ipo` | Fetches NSE Mainboard IPOs (with DB cache & fallback) and scores QIB (`>10x`), Fresh Issue vs OFS, and P/E vs peers. |
| `/rates` | `/rates` | Live `GOLDBEES.NS` & `SILVERBEES.NS`, Gold-API spot backup, top PSU Bank FD rates (RateScan), and quarterly-compounded 1Y/3Y RD returns. |
| `/allocate <amt> <risk>` | `/allocate 100000 moderate` | Splits capital across Equities, Gold/Silver ETFs, and FD/RD/RBI Bonds (`low`/`moderate`/`high`) + PNG Donut Chart. |
| `/buy <sym> <qty> <price> [date]` | `/buy INFY.NS 20 1520 2024-06-10` | Logs holding to `portfolio_holdings` in PostgreSQL for tracking & tax estimation. |
| `/portfolio` | `/portfolio` | Lists all active holdings, live CMP, unrealized P&L, and holding period in days. |
| `/tax <sym_or_params>` | `/tax INFY.NS` or `/tax 1500 2100 50 400 equity` | Computes post-Budget 2024 Indian STCG/LTCG tax (Equity 20% / 12.5% > ₹1.25L, Gold ETF, FD/RD + ₹40k TDS warning). |
| `/daytrade` | `/daytrade` | Opens Day-Trader Hub (dual-market India IST & US ET clocks, Scanner, Trade Plan, Time Machine, Risk Check, Alerts). |
| `/scan [india\|us\|orb]` | `/scan india`, `/scan orb` | Scans liquid NSE & US charts for 20D breakouts, bull flags, MA20 reclaims, RSI bounces, or 15m Opening-Range Breakouts. |
| `/tradeplan <sym> [stop] [R]` | `/tradeplan RELIANCE`, `/tradeplan TSLA pct:1.5 2R` | Checks 15m Opening Range entry, sets rounded Stop Loss & Target (`or-mid`, `or-low`, `pct:X`, `atr:K`), and saves plan. |
| `/timemachine [sym]` | `/timemachine RELIANCE`, `/timemachine TSLA` | Runs 10,000 Monte Carlo intraday replays + 60D historical rule backtest and renders a dark-mode Fan Chart PNG. |
| `/risk [sym]` & `/rules` | `/risk`, `/rules IN 100000 1500` | Sizes whole shares within max-loss & cash buffers and enforces PASS/BLOCK risk checks before paper bracket logging. |
| `/alert <sym> <price\|plan>` | `/alert RELIANCE 1250`, `/alert plan` | Saves persistent stop/target/%-move alerts checked during India/US market hours via `APScheduler`. |
| `/paper`, `/earnings`, `/pelosi` | `/paper`, `/earnings TSLA`, `/pelosi` | Paper day-trade bracket ledger, US SEC EDGAR quarterly XBRL financials, and House Clerk STOCK Act PTR filings. |
| **Daily 09:00 AM IST Job** | Automated (`APScheduler`) | Sends Mon–Fri morning briefing with market cues, Gold/Silver ETFs, and portfolio/price alerts. |

---

## Project Structure

```text
arattai-wealth-bot/
├── .agents/skills/          # Installed Antigravity day-trader-* skills (MIT, from day-trader-skill)
├── app/
│   ├── __init__.py
│   ├── main.py              # FastAPI app, /webhook, /health, APScheduler (briefing + alerts)
│   ├── config.py            # Environment settings & cache TTL constants
│   ├── database.py          # SQLAlchemy models (PortfolioHolding, Trader*, ApiCache) + TTL caching
│   ├── handlers.py          # Telegram CommandHandlers + @authorized_only security
│   └── services/
│       ├── __init__.py
│       ├── day_trader.py    # Scanner, Entry/Exit Planner, Time Machine, Sizer/Risk, Alerts, SEC/PTR
│       ├── market_data.py   # Yahoo HTTP, Groww NSE/BSE, Finnhub, Gold/Silver, RateScan FDs, RD math
│       ├── quant_engine.py  # Indicators, Ridge 15D forecast, signals, screener, trends
│       ├── ipo_service.py   # NSE IPO fetcher with headers, caching & QIB/OFS/PE scoring
│       ├── tax_engine.py    # Post-Budget 2024 Indian capital gains & FD tax engine
│       └── charts.py        # Headless Agg dark-mode PNG generators (Forecast, Donut, Time Machine Fan)
├── tests/
├── requirements.txt
├── render.yaml
└── README.md
```

---

## Step-by-Step 24/7 Free-Tier Deployment Guide

### 1. Telegram Bot Setup (`@BotFather` & User ID)
1. Open Telegram and message **`@BotFather`**.
2. Run `/newbot`, choose a name (e.g., `Arth-AI Wealth Bot`) and a username ending in `bot`.
3. Copy the **HTTP API Token** (`TELEGRAM_BOT_TOKEN`).
4. Message **`@userinfobot`** on Telegram to get your numeric `Id` (`ALLOWED_TELEGRAM_USER_ID`).
   - Only this numeric user ID is allowed to interact with your bot.

### 2. Neon PostgreSQL Setup (Free Cloud DB)
1. Sign up at [neon.tech](https://neon.tech) and create a free project (recommended region: **Singapore / ap-southeast-1** to stay close to India & Render Singapore).
2. From the Neon Dashboard, copy the **Connection String** (PostgreSQL URL ending with `?sslmode=require`).
3. Save this as `DATABASE_URL`. Tables (`portfolio_holdings` and `api_cache`) are created automatically on startup.

### 3. Finnhub API Key (Free Tier)
1. Register at [finnhub.io](https://finnhub.io).
2. Copy your free API key (`60 calls/min`) as `FINNHUB_API_KEY`.

### 4. Render Deployment (Free Web Service)
1. Push this repository (`arattai-wealth-bot`) to GitHub.
2. In the [Render Dashboard](https://dashboard.render.com):
   - Choose **New + → Blueprint** and select your repo (`render.yaml` is pre-configured), **or** create a **New Web Service** manually:
     - **Build Command:** `pip install --no-cache-dir -r requirements.txt`
     - **Start Command:** `uvicorn app.main:app --host 0.0.0.0 --port $PORT`
     - **Health Check Path:** `/health`
3. Set the Environment Variables in Render:
   - `TELEGRAM_BOT_TOKEN`: Your BotFather token
   - `ALLOWED_TELEGRAM_USER_ID`: Your numeric Telegram ID
   - `DATABASE_URL`: Your Neon PostgreSQL connection string
   - `FINNHUB_API_KEY`: Your Finnhub free-tier key
   - `WEBHOOK_URL`: Your Render public URL (e.g., `https://arth-ai-wealth-bot.onrender.com`)
4. Deploy! On startup, `app.main` automatically registers the Telegram webhook at `<WEBHOOK_URL>/webhook`.

### 5. UptimeRobot 24/7 Keep-Alive
Render's free web service spins down after 15 minutes of inactivity. Prevent spin-downs:
1. Create a free account at [uptimerobot.com](https://uptimerobot.com).
2. Click **+ Add New Monitor**:
   - **Monitor Type:** `HTTP(s)`
   - **URL:** `https://<your-render-service>.onrender.com/health`
   - **Monitoring Interval:** `5 minutes`
3. Save! Your bot and `09:00 AM IST` APScheduler job will stay awake 24/7.

---

## Local Development & Verification

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env

# Run unit & integration tests
pytest -v

# Start FastAPI server locally
uvicorn app.main:app --reload --port 8000
```
