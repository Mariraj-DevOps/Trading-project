# Mini Bot

A crypto trading bot with its own brain. It **analyses**, **predicts** and **trades** on
**15m and 1h (day trading)** and **4h (swing)** candles.

> **The honest part first.** No bot can predict markets perfectly — most price movement is noise.
> Mini Bot is built to *find out whether it really has an edge* on each coin and timeframe,
> and to **stay out** when it hasn't proven one. Test it on paper before any real money.

## How it thinks

For every closed candle Mini Bot goes through five layers:

| Layer | What it does |
|---|---|
| **1. Indicators** | 36 measurements: returns over 6 horizons, EMA 20/50/200 distance and slope, ADX, RSI, MACD, Bollinger bands and squeeze, ATR and volatility rank, 20-candle breakout, higher-highs/lower-lows structure, volume surge, money flow (OBV), candle shape, hour/weekday, higher-timeframe trend, Fear & Greed. |
| **2. Six expert strategies** | **Trend**, **Breakout**, **Mean-reversion**, **Momentum**, **Market structure**, **Volume flow** — each votes from −1 (sell) to +1 (buy). |
| **3. Regime detector** | Labels the market *trending*, *ranging*, *mixed* or *wild* and decides how much each expert's vote counts (e.g. mean-reversion counts in a range, not in a trend). |
| **4. Prediction model** | A machine-learning model (gradient-boosted trees) learns from years of past candles: *"in situations like this, how often did a buy (or sell) reach its target before its stop?"* It gives a **probability**. |
| **5. News & mood** | Daily **Fear & Greed** index (with history, so it is part of the learning) and live **crypto headlines** (CoinDesk, Cointelegraph, Decrypt) scored for good/bad news and major-risk events (hacks, bans, Fed/CPI days). |

### It only trades when all of these agree

1. **Odds** — expected profit after fees is at least +0.15R (R = the amount risked).
2. **Experts** — the combined vote points the same way.
3. **Proven skill** — on this coin and timeframe, the model's recent predictions on data it had *never seen* beat a coin flip (AUC ≥ 0.55). If not, it waits.
4. **Calm enough** — not in a volatility spike.
5. **News** — no strongly opposite news mood and no major-risk event in the last 24h.

Otherwise it says **WAIT** and tells you why.

### Every trade

- **Stop**: 1.5 × ATR away. **Target**: 2 × the stop distance. **Time limit**: 24 candles.
- Size: **1% of the account at risk** per trade.
- The model is retrained every 24 hours on fresh history.

## Safety

- Daily loss limit (3%) → no new trades until tomorrow (UTC). Max 2 open positions, one per coin.
- Futures: stop and target orders sit **on the exchange**, so you are covered if your PC goes off.
  Spot: the bot watches the stop every 20 seconds — in a very fast crash a fill can be a little worse than the stop.
- File `STOP` in this folder → no new trades. File `CLOSEALL` → close everything and exit.
- Real money needs `"mode": "live"` **and** `--confirm-live`. API keys only in environment variables.
- Restart-safe (`state.json`); every closed trade goes to `trades.csv` with the probability, vote and regime it was taken with.

## Step by step

### 1. Install (once)

```bash
cd minibot
```

```bash
python -m pip install -r requirements.txt
```

```bash
cp config.example.json config.json
```

### 2. See today's analysis and prediction

```bash
python -m mini_bot.analyse --symbols BTC/USDT ETH/USDT --timeframes 15m 1h 4h
```

For each coin and timeframe: regime, every expert's vote, the model's buy/sell probability,
expected value, whether its skill is proven, news mood with the top headlines, Fear & Greed,
and the decision — **BUY / SELL with stop and target, or WAIT with the reasons**.

### 3. Backtest — the most important step

```bash
python -m mini_bot.backtest --symbol BTC/USDT --timeframes 15m 1h 4h
```

This is a **walk-forward** test: the model is retrained step by step and only ever judged on candles
it had not seen — the same way it would have traded live. It compares Mini Bot with
"experts only" (no model) and with simply holding the coin.

**Trust a timeframe only if** the model AUC is above ~0.55, Mini Bot beats "experts only",
and the profit factor is above ~1.3. Remove the others from `config.json`.
Headlines can't be backtested (old headlines aren't freely available); Fear & Greed is included.

### 4. Paper trading (no keys, fake money, real prices) — at least 2–4 weeks

```bash
python -m mini_bot.bot --config config.json
```

### 5. Testnet, then live (small)

Set your keys as environment variables (PowerShell shown; `export` on Mac/Linux), with **withdrawals disabled** on the key:

```bash
$env:MINI_API_KEY="your-key"
```

```bash
$env:MINI_API_SECRET="your-secret"
```

Then `"mode": "testnet"` → run step 4's command. Later `"mode": "live"`, `risk_pct` 0.5, and:

```bash
python -m mini_bot.bot --config config.json --confirm-live
```

`"market_type": "future"` enables sells (shorts); symbols then look like `BTC/USDT:USDT`. Keep leverage at 1–3.

### Phone alerts (optional)

Set `TELEGRAM_TOKEN` and `TELEGRAM_CHAT_ID` (create a bot with @BotFather) to get every entry, exit and warning on Telegram.

## Tests

```bash
python -m pytest -q
```

They check, among other things, that **no indicator ever uses future candles**, that the model shows
**no skill on pure noise** (it would if it were cheating), that it **does learn a real pattern**,
the stop/target/time maths, the news scoring, the skill gate, and the full bot loop on a fake exchange.

## Not financial advice

Past results don't guarantee future ones. Never trade money you can't afford to lose, and check the
crypto tax and legal rules where you live.
