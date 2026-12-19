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
| **4. Prediction model** | A machine-learning model (gradient-boosted trees) learns from years of past candles **of 10 coins at once** (your coins + `train_coins`): *"in situations like this, how often did a buy (or sell) reach its target before its stop?"* It gives a **probability**. More coins = more examples = less luck. |
| **Optional: futures intel** | From Binance futures (free, no keys): **funding rate**, **premium**, **open interest**, **long/short ratios**, **taker buy/sell flow**, and **BTC as the market leader**. Off by default — see the test results below. |
| **5. News & mood** | Daily **Fear & Greed** index (with history, so it is part of the learning) and live **crypto headlines** (CoinDesk, Cointelegraph, Decrypt) scored for good/bad news and major-risk events (hacks, bans, Fed/CPI days). |

### It only trades when all of these agree

1. **Odds** — expected profit after fees is at least +0.15R (R = the amount risked).
2. **Fees small enough** — fees + slippage take at most 20% of the stop distance (this mostly blocks tight 15m trades).
3. **Experts** — the combined vote points the same way.
4. **Proven skill** — on this coin and timeframe, the model's recent predictions on data it had *never seen* beat a coin flip (AUC ≥ 0.55). If not, it waits.
5. **Calm enough** — not in a volatility spike.
6. **News** — no strongly opposite news mood and no major-risk event in the last 24h.

Otherwise it says **WAIT** and tells you why.

### Every trade

- **Stop**: 1.5 × ATR away. **Target**: 2 × the stop distance. **Time limit**: 24 candles.
- Size: **1% of the account at risk** per trade.
- The model is retrained every 24 hours on fresh history.

## Honest test results (real Binance futures data, walk-forward)

Tested on real history (1h: 2 years, 4h: 5 years, 15m: 6 months) with Binance futures fees (0.05% + 0.02% slippage per side).
"Avg R" = average profit per trade in units of the amount risked (+0.10R at 1% risk ≈ +0.1% of the account per trade).

| Version | 15m | 1h | 4h |
|---|---|---|---|
| Old Mini Bot (BTC + ETH, one coin per model) | — | −0.27R | +0.02R |
| **+ learns from 10 coins** | −0.15R | −0.07R | **+0.12R** (PF 1.20, 7 of 10 coins positive) |
| + fee check | **+0.01R** | — | — |
| + futures intel + BTC leader | — | +0.02R | +0.03R |
| + open interest / long-short ratios too | — | −0.10R | — |
| 4h, 10 coins, checked on 8 **new** coins it was not tuned on | | | +0.02R on the new coins, **+0.06R on all 18** (PF 1.09, 845 trades) |

What this means:
- **4h swing is the best timeframe**, with a small positive edge. It is not proven beyond doubt: with ~600–850 trades, ±0.05R can still be luck.
- **1h and 15m are about break-even.** That's why the default config only trades 4h.
- **Futures intel did not clearly help**, so it is off (`"use_futures_intel": false`). Test it yourself with `--intel`.
- The model's skill (AUC) is about **0.54–0.58 on 4h** and 0.52–0.55 on 1h. That is real, but small: markets are hard.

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
python -m mini_bot.analyse --config config.json --timeframes 4h 1h
```

For each coin and timeframe: regime, every expert's vote, the model's buy/sell probability,
expected value, whether its skill is proven, news mood with the top headlines, Fear & Greed,
and the decision — **BUY / SELL with stop and target, or WAIT with the reasons**.

### 3. Backtest — the most important step

```bash
python -m mini_bot.backtest --config config.json --timeframes 4h 1h 15m
```

On Binance, history comes from Binance's free public archive and is saved in the `cache` folder: the first run downloads
for a few minutes, later runs are fast. To also test the futures intel (open interest takes longer to download the first time):

```bash
python -m mini_bot.backtest --config config.json --timeframes 4h --intel
```

This is a **walk-forward** test: the model is retrained step by step and only ever judged on candles
it had not seen — the same way it would have traded live. It compares Mini Bot with
"experts only" (no model) and with simply holding the coin.

It prints every coin, then an **ALL** line with all coins' trades together — trust that line most.
**Trust a timeframe only if** the ALL line has a positive avg_R and a profit factor above ~1.1, and most coins are
positive. Remove the other timeframes from `config.json`.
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

`"market_type": "future"` enables sells (shorts); symbols then look like `BTC/USDT:USDT`, and set `"fee_pct": 0.05`
(Binance futures fee; spot is 0.1). Keep leverage at 1–3.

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

---

# Trend Portfolio — gold, forex, indices and crypto on MT5

A second, separate strategy: **slow daily trend following** across many markets, traded through any
**MetaTrader 5** broker. It is simpler than Mini Bot on purpose: no machine learning, classic textbook rules,
fixed before testing — so there is nothing to over-fit.

**Every day, after the daily candle closes:**
1. **Trend score** per market (−1 … +1): how far it moved over ~1, 3, 6 and 12 months, in its own volatility.
2. **Buy** when the score is ≥ 0.3 and price is above its 100-day average (**sell** = the mirror image).
3. The **strongest trends** get the free slots: max 6 positions, max 2 per group (metals, fx, index, crypto…).
4. **Equal risk**: every position loses the same 0.75% of the account if its stop is hit — gold and BTC weigh the same.
5. **Exit**: a trailing stop 3 × ATR behind the best close (it sits **on the broker's server**), or when the trend fades.

### Honest test results (so far)

Tested here on 7 years of real daily data from Binance's archive (BTC, ETH, SOL, BNB, XRP, gold via the PAXG token,
EUR, GBP, AUD), with costs and overnight swaps:

| | Result |
|---|---|
| Per trade | **+0.07R**, profit factor 1.17, 293 trades, held ~24 days on average |
| Per year | **+2.3%** at 0.75% risk per trade, worst fall 17%, Sharpe 0.34 |
| Without overnight swaps | +3.9% a year, Sharpe 0.55 → **broker swap fees matter a lot** |
| By period | 2020–22 +18%, **2023–24 −13%**, 2025–26 +13% |
| By market | gold +0.31R, SOL +0.66R, BTC/ETH +0.2R; forex lost (EURUSD −0.26R) |
| Robustness (27 variants of the main numbers) | **25 of 27 positive**, 0 to +6% a year |

What this means: a **real but modest** edge that survives changing its settings, with losing years in between.
Gold and crypto trends carried it; forex was weak. More markets (indices, silver, oil, JPY, CAD) and a longer history
should be tested before trusting it — run the backtest below on **your broker's** data.

### Step by step

1. **Open a free MT5 demo account** with your broker and install the MetaTrader 5 terminal (Windows). Log in.
2. Install the Python link (Windows only):
   ```bash
   python -m pip install MetaTrader5
   ```
3. Copy the example config and **fix the symbol names** to match your terminal's Market Watch
   (e.g. `XAUUSD` may be `XAUUSDm` or `GOLD`). Fill `cost_pct` and `swap_pct_year` from the broker's contract specs.
   ```bash
   copy trend.example.json trend.json
   ```
4. **Backtest on your broker's own history** (keep the MT5 terminal open):
   ```bash
   python -m mini_bot.trend --config trend.json --source mt5 --years 15 --robustness
   ```
   Or with free Yahoo history (decades, no broker needed): `--source yahoo`.
5. **Paper trade** (`"mode": "paper"`), then the **MT5 demo account** (`"mode": "demo"`) for at least 1–2 months:
   ```bash
   python -m mini_bot.trend_bot --config trend.json
   ```
   Keep it running (it checks every 15 minutes and acts once per new daily candle). It only touches its own trades.
6. Only then `"mode": "live"` on a real account, with `--confirm-live`.

Login: log in inside the MT5 terminal, or set `MT5_LOGIN`, `MT5_PASSWORD`, `MT5_SERVER` as environment variables.
Never put them in a file.

**Rules in India — check before using real money.** Indian residents may only trade forex pairs involving INR (and a
few crosses) on Indian exchanges through SEBI-registered brokers. Sending money to overseas forex/CFD brokers for
margin trading is restricted under FEMA, and the RBI keeps an "alert list" of unauthorised platforms. Gold and crypto
have their own tax and legal rules. A demo account is fine; for a real one, confirm the broker is allowed for you.
