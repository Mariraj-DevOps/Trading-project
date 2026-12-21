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

### Honest test results

**Main test: 20 years (2006–2026), 13 markets, free Yahoo daily data** — gold, silver, EUR, GBP, JPY, AUD, CAD,
S&P 500, Nasdaq 100, DAX, oil, BTC, ETH — with estimated spreads and overnight swaps, at 0.75% risk per trade:

| | Result |
|---|---|
| Per trade | **+0.14R**, profit factor **1.37**, 1,117 trades, held ~31 days on average, 38% winners |
| Per year | **+5.9%**, worst fall from a peak **17.7%**, Sharpe **0.68** |
| Every 5-year period | 2007–11 +3.7% · 2012–16 +4.8% · 2017–21 +10.9% · 2022–26 +4.2% a year |
| Losing years | 5 of 20: 2011 −1.9%, **2012 −7.2%**, 2015 −1.4%, 2019 −0.4%, **2023 −7.6%** |
| Robustness: 27 variants of the main numbers | **all 27 positive**: +3.4% to +8.8% a year, Sharpe 0.49–0.84 |
| Without BTC/ETH (11 markets) | still positive but weaker: +2.6% a year, PF 1.19, Sharpe 0.38 |
| Best markets | BTC +0.67R, JPY +0.35R, ETH +0.33R, gold +0.16R, silver +0.13R, oil +0.11R; EUR/GBP/CAD/DAX ≈ 0 or slightly negative |

Second test: 7 years of Binance archive data (crypto, gold token, EUR/GBP/AUD): +0.07R per trade, +2.3% a year,
25 of 27 variants positive — the same picture, smaller with fewer markets.

What this means:
- A **real, modest edge** that survives 20 years, every 5-year period and every settings variant — not luck,
  not over-fitting. It is the classic trend-following result that professional "managed futures" funds live on.
- It is **slow**: a few percent a year at 0.75% risk, with losing years. Doubling `risk_pct` to 1.5 roughly
  doubles both the yearly result and the worst fall (≈ +12% a year, ≈ 35% drawdown). Don't go above that.
- **Costs decide a lot**: your broker's spreads and especially overnight swaps (crypto CFDs can charge 10–20% a
  year) — put the real numbers in `trend.json` and backtest on `--source mt5`.
- Yahoo data for gold and oil are futures prices, a little different from a broker's spot CFD. Past results
  don't guarantee future ones.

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

## Indian markets — NSE ETFs, alerts you act on yourself

`india.example.json` runs the same Trend Portfolio on 15 NSE ETFs: Nifty 50, Nifty Next 50, Bank, PSU Bank, CPSE,
Infra, Consumption, IT, Pharma, Auto, gold, silver, Nasdaq 100, Hang Seng and FANG+. It is built for a normal Indian
demat account:

- **Long only, no borrowing**: it never shorts and never buys more than the cash in the account; quantities are
  whole units.
- **Alerts mode**: the bot does not place orders. Once a day after the close it writes the orders to
  `trend_orders.txt` (and to your phone, if set up): `BUY 12 NIFTYBEES in the next session …`,
  `SELL 12 NIFTYBEES in the next session — it closed below its stop …`. You place them in Zerodha, Upstox or
  any broker app. Why: SEBI's rules for retail algo trading need broker approval and a registered static IP for
  API orders; a handful of trades a month doesn't need that.
- **Stops are judged on the daily close**, not intraday. Free NSE ETF data has bad intraday ticks (lows more than 2%
  away from the index on about 6% of days), and ETFs can print odd prices in thin moments. A wider GTT stop-loss
  (shown in the alert) is an optional safety net against a real crash.

### Honest test results (Yahoo daily data, 2009–2026, ₹ costs 0.10–0.15% a trade)

| Setting | Yearly | Worst fall | Sharpe | Trades | Avg R |
|---|---|---|---|---|---|
| Stops on intraday lows (as for MT5) | 0.8% | 32.5% | 0.20 | — | — |
| **Stops on the daily close, trade next session** (shipped) | **6.3%** | **10.1%** | **1.23** | 350 | +0.45 |
| Same, filled at the next open | 7.1% | 9.4% | 1.36 | 355 | +0.49 |

- All 27 robustness variants are positive (3.6–7.8% a year). Losing years: 2013 (−5.9%) and 2015 (−3.3%);
  2023–2025 were +20–24%.
- Weak markets: Hang Seng and IT ETFs lost a little; everything else was positive.
- **Be careful with these numbers.** Close-based stops were chosen *after* seeing the bad intraday data, so part of
  the gap may be hindsight. On the 13 global MT5 markets, close-based stops were *worse* (5.7% → 4.9% a year), so
  this is a data fix for Indian ETFs, not a better rule in general.
- It **earns less than simply holding** the ETFs (equal-weight buy and hold ≈ 11% a year over the same period),
  because it sits in cash much of the time. What it buys is a far smaller worst fall (≈10% vs 35–60% for Nifty in
  2008/2020). Holding Nifty long term is a perfectly good choice; this is for people who want to stay out of big
  falls.
- Yahoo data is free and imperfect (the bot cleans zero prices and one-day spikes). Check a few alerts against your
  broker's chart before trusting it with money.

### Optional: a calmer version (trim big winners)

The Trend Portfolio lets winners run, so one ETF can grow into a large part of your money. `"trim_above": 0.15`
in `india.json`'s `trend` settings caps that. New positions start at no more than 15% of the account. One that grows
past 20% (15% + the 5% `trim_band`, so no tiny trades) is cut back to 15%. You get a "TRIM" message with the units
to sell and the new GTT quantity. Tested on the same 20 years:

| | Growth a year | Worst fall | Sharpe |
|---|---|---|---|
| Off (default) | 6.3% | 10.1% | 1.23 |
| `trim_above` 0.15 | 5.6% | 7.6% | 1.21 |
| Risking less instead (0.5% a trade) | 4.2% | 8.3% | 1.19 |

It's a trade-off, not an improvement: less growth for smaller falls. It cut the worst fall in 9 of 9 variations
of the settings, and gave more growth per unit of fall in 7 of 9. If you want smaller falls, it costs less growth
than simply risking less. On the global portfolio it only made things worse, so it's off there.

### Step by step

```bash
copy india.example.json india.json
```
```bash
python -m mini_bot.trend --config india.json --years 20 --robustness
```
```bash
python -m mini_bot.trend_bot --config india.json
```
Run the bot once a day after 3:30 pm IST (or leave it running). Place the orders it lists in the next session, and
tell it nothing — it tracks its own paper copy of the account. See what it thinks you hold at any time:
```bash
python -m mini_bot.trend_bot --config india.json --status
```
Set `paper_start_equity` to the money you actually set aside. Tax: short-term (under 1 year) and long-term capital
gains on ETFs are taxed differently, and gold/silver ETFs have their own rules; frequent switching costs tax.

## Dashboard — see what the bot is doing

A page in your browser shows today's orders, every market on the trend line-up (with the buy line), each holding
with its chart and stop, the account curve and the trade book. Run it in a second window, in the same folder as
the bot:

```bash
python -m mini_bot.dashboard --open
```

It opens http://localhost:8765 and refreshes every minute. It only reads the bot's files (`trend_view.json`, which
the bot writes after each check, `trend_orders.txt`, `trend_trades.csv`); it can't place or change orders, and only
this computer can open it. The page fills in after the bot has run once. Works for every mode: alerts, paper, MT5
demo and live.

# Trade Copilot — your assistant that grants or refuses permission

Not a bot and not just an indicator. Before every trade it answers like a careful senior trader would, but with
numbers behind every word:

- **The board.** Every market and timeframe gets a stamp: **Trade**, **Wait** or **Avoid**, with the reason in
  plain words ("Uptrend, but no entry point. Wait for a dip…", "Every setup on the 15-minute chart lost money here
  after costs…").
- **Permission slips.** When a tested setup is active, you get the full plan: how many units, entry, stop-loss,
  target (or trailing stop), the money at risk in ₹, and how that setup did on years of past data after costs.
  The best picks come first, one per market family, no more than your trades left for the day.
- **Your open trades.** After you press "I placed this trade", every new candle gets a verdict: **Hold** (and
  why closing early would hurt), **Tighten** (the new stop), **Take profit** or **Exit**.
- **Guardrails.** A daily loss limit, a cap on trades per day, a pause after 2 losses in a row, and a cap on the
  total risk you hold. When one trips, every permission turns to **Paused** until tomorrow.
- **Check my idea.** Pick a market, timeframe and direction; it tells you whether it's a real setup, or a fight
  with the trend.
- **Coach.** After 5+ closed trades it reads your journal: which timeframes, setups, hours and habits make or lose
  you money, and whether trades taken against the Copilot cost you.
- **Simple / Expert.** Simple shows the instruction. Expert adds every statistic.

It never places orders. Markets: the 15 Indian ETFs, gold, silver, forex, indices and oil (daily, Yahoo), and 10
cryptocurrencies on 15m, 1h, 4h and daily (Binance). Prices in USD are converted with the `fx` rates in the config.

### Honest test results (walk-forward, costs included)

Each setup's past signals were traded on paper: next candle's open, stop, target or trailing stop, real costs
(India ETFs 0.10–0.15% a side, crypto 0.10% a side). Permission at each moment used only trades that had already
finished.

| Market family | Chart | Setup | Every signal | Trades |
|---|---|---|---|---|
| India ETFs | daily | Breakout | **+0.23R** | 750 |
| India ETFs | daily | Trend ride | +0.10R | 480 |
| Crypto | daily | Breakout / Trend ride | **+0.19R** / **+0.20R** | 642 / 530 |
| Crypto | 4 hours | Trend ride | +0.14R | 3,146 |
| Crypto | 1 hour | all setups | −0.07 to −0.01R | 27,000 |
| Crypto | 15 minutes | all setups | **−0.14 to −0.23R** | 53,000 |
| Gold, forex, indices | daily | all setups | about 0 | 2,900 |
| Pullbacks | most | | about 0 or negative | |

- **Taking every signal averaged −0.12R a trade. The trades the Copilot permitted averaged +0.105R**, over about
  7,000 trades. Refusing is where most of its value comes from.
- **Short-term trading loses after costs.** On 15-minute and 1-hour crypto charts every setup lost money, so those
  charts are stamped **Avoid**. Daily and 4-hour charts are where the edge is.
- A rule "refuse when the last 40 trades lost" was tested and made results worse (it reacts to noise), so it is
  off. Gold/forex/indices are better traded with the Trend Portfolio than with single setups.
- +0.2R a trade with 0.5% risk is about +0.1% of the account per trade. Expect many small losses (about half of
  trades), a few bigger wins, and quiet weeks with no permission at all. That's the honest shape of an edge.

### Run it as an app

Pick one of these; all three open the same Copilot in its own window, with its own icon on the taskbar.

**A. Double-click (you already have Python).** After step 1 of the install above, double-click
**`Trade Copilot.bat`** in the `minibot` folder (Mac/Linux: `trade-copilot.command`). The first time, it makes
`copilot.json` from the example and puts a **Trade Copilot** shortcut on your desktop. A small black window stays
open (minimised): that's the Copilot working and sending alerts. Close it to stop.

**B. One file, no Python needed.** Build it once on your PC:
```bash
python -m pip install pyinstaller
```
```bash
python build_app.py
```
You get `dist\TradeCopilot.exe` (about 90 MB). Copy it into its own folder (it keeps `copilot.json`, your journal
and its price cache next to itself), double-click it, and right-click its taskbar icon → **Pin to taskbar**. If you
want Angel One orders inside the .exe, run `python -m pip install smartapi-python` before building.

**C. Install from the page.** In Edge or Chrome, the Copilot shows an **Install as app** button at the top (or use
the ⊕ icon in the address bar). It then opens from the Start menu like any app. The Copilot itself still has to be
running (A or B) for the app window to show live prices.

From the command line it's:
```bash
python -m mini_bot.copilot_app --config copilot.json --app
```
(`--open` instead of `--app` opens a normal browser tab.) The first start downloads years of history, which takes
a few minutes; after that it starts in seconds and updates every 5 minutes. Set `account` to the money you trade
with, and keep the `fx` rates roughly current. Your trades are kept in `copilot_journal.json`. Starting it again
while it runs just brings up the window. To see the research table yourself:
```bash
python -m mini_bot.copilot research --config copilot.json
```

### On your phone

The Copilot keeps running on your computer; your phone opens it over your home Wi-Fi.

1. In `copilot.json` set `"phone": true` and start the Copilot again (or add `--phone` to the command). If Windows
   asks whether it may use the network, allow **Private networks** only, never Public.
2. On the computer press **On your phone**. A QR code appears.
3. On the phone (same Wi-Fi), scan it with the camera and open the link. Then add it to the home screen
   (iPhone: Share → Add to Home Screen; Android Chrome: ⋮ → Add to Home screen), so it opens with the Copilot icon.

What the phone can do: see the board, the charts, your open trades and the coach; record a trade you placed in
your broker's phone app; record closes and stop moves for trades without broker orders. What it can't: send real
orders, or change trades that have real orders at a broker. Those stay on the computer, on purpose: the phone talks
to the computer over plain Wi-Fi, and only the computer has your API keys.

Only phones that scanned the code get in; others see "Pair this phone first". **Unpair all phones** in the same
window makes a new code. Away from home, the phone can't reach it: you'll still get the Telegram alerts (below).

### Charts, your broker, phone alerts

**Charts.** Every granted trade and open trade has its own candlestick chart in the app (TradingView's free
Lightweight Charts library, bundled, so no account is needed): entry, stop and target lines, the 100-bar average,
and an arrow for each past trade of that setup on that market with its result in R. You don't need TradingView.

**Your broker.** Each market in `copilot.json` names a `broker`. The button on a trade then says what it does:

| Broker | What the Copilot can do | Markets |
|---|---|---|
| Angel One (`angel`) | Buy at market (delivery) plus a GTT stop-loss, move the stop, sell to close | NSE ETFs and stocks, buys only |
| Delta Exchange India (`delta`) | Market order in contracts plus a reduce-only stop (and target if the setup has one); move, close | Crypto futures, long and short |
| Binance (`binance`) | Spot market buy plus a stop-limit sell; move, close | Crypto spot, buys only |
| Anything else (`manual`) — INDmoney, Zerodha, MT5… | Shows the exact orders to type in | Any |

It starts in **practice mode**: the button shows the orders and records the trade once you say you placed it,
and nothing is sent. To let it send real orders, set `"live": true` for that broker in `copilot.json` and put the
keys in environment variables (never in the file):

- Angel One: `ANGEL_API_KEY`, `ANGEL_CLIENT_CODE`, `ANGEL_PIN`, `ANGEL_TOTP_SECRET`, and `pip install smartapi-python`.
  SEBI rules require API orders to come from a static IP registered with Angel One, so register yours first.
- Delta Exchange India: `DELTA_API_KEY`, `DELTA_API_SECRET`.
- Binance: `BINANCE_API_KEY`, `BINANCE_API_SECRET`.

Give the keys trading permission only, with withdrawals off. Even in live mode every order needs you to press
**Send real orders** in a confirmation window; the page only listens on your own computer and refuses requests
from other websites. If one part of an order fails (say the stop), the window shows what went through so you can
fix it in the broker app, and nothing is recorded. These connectors were tested against each broker's documented
API with fake replies, not against a real account from here: make your first live order the smallest size possible
and check it in the broker app.

**Phone alerts.** Set `TELEGRAM_TOKEN` and `TELEGRAM_CHAT_ID` and the app messages you once for each new granted
trade and each "tighten / take profit / exit" on an open trade.

**Your rules, checked on every order.** Before anything is sent, the exact order is checked against the
`rules` in `copilot.json`. If any check fails, the order window shows **Your rules say no** with the reasons, and
a real order isn't sent at all. The checks:

- `max_position_pct` (35): one market's position is worth at most this % of your account. Plans are sized within it.
- `one_per_market` (true): no second trade on a market you already hold.
- `blocked` ([]): markets you never want to trade, e.g. `["DOGEUSDT"]`. They show as Avoid on the board.
- The trade's risk: refused if your edits make it risk more than `risk_pct` of the account (10% slack).
- Today's guardrails: daily loss limit, trades per day, the cooldown after losses and open risk.

Your confirmation is tied to the order you reviewed: if the units, prices, broker or day change after you looked,
**Send real orders** is refused until you open it again. In practice mode you can still record a trade you
placed anyway; the coach counts it.

**News watch.** For your open trades and today's granted trades, the Copilot searches Google News (India
edition) and Yahoo Finance every 20 minutes, using each market's `"news"` words (e.g. "Bank Nifty"; crypto uses the
coin's name). The last 3 days of headlines appear under the chart. A new headline on an open trade also comes to
Telegram, once. Headlines are for awareness only: they weren't part of the tested edge, and they never change a
permission. Don't let one headline override your stop.

### Automatic mode

You asked for a Copilot that trades by itself. It can, by the same tested rules, and it starts on paper.

```json
"auto": {"enabled": true, "mode": "practice", "max_trades_day": 2, "markets": [], "timeframes": ["1d", "4h"]}
```

**Practice (start here).** Every granted trade is taken on paper at the real price, recorded in your journal with
an *auto · practice* tag, and managed exactly as the plan says: the stop and target are checked against every new
candle's high and low (the stop first, as the backtest did), the stop is moved up when the plan says tighten, and
the trade is closed when the plan says exit. The coach then shows how automatic trading did, with no money used.
Run it for at least a month before thinking about live.

**Live.** It sends real orders only when all three are true: `"mode": "live"` here, `"live": true` for that market's
broker, and the app was started with `--auto-live`:

```
python -m mini_bot.copilot_app --app --auto-live
```

Then, for each granted trade, it:

- checks the exact order against your rules (position cap, one per market, blocked list, risk, today's guardrails);
- enters only when the backtest did: in the candle right after the signal (NSE: Mon–Fri 9:20–15:15 only), and
  at most one market per family (India, crypto, global) in one go;
- places the entry and the stop-loss at the broker, so the stop works even if your PC is off;
- moves the stop at the broker when the plan says tighten, and closes when the plan says exit;
- before closing, asks the broker whether you still hold it. If the stop already filled, it only records that. If
  the broker's answer is unclear, it sells nothing and messages you. It never sells what you don't hold.

Markets whose broker is `manual` (INDmoney, Zerodha, MT5…) are never traded automatically; you still get the
Telegram alert. Trades you placed yourself are never touched.

**Stopping it.** Press **Pause** (a paired phone can pause; resuming is only on the computer), or create a file named
`STOP_AUTO` in the Copilot's folder. Open trades keep their stops at the broker. Any failed live order pauses
automatic mode and messages you on Telegram. Every action it takes is messaged and listed in the *Automatic mode*
strip.

**What it needs from you.** The computer must be on and the app running while markets are open (set Windows to never
sleep, or use a small always-on PC or server). Angel One API orders must come from your registered static IP (SEBI
rule). Don't hold the same ETF in the same Angel One account outside the Copilot: the broker reports the stop, not
which shares are whose. And remember what the tests showed: the edge is small (about +0.1R a trade), so automatic
mode makes the plan consistent, not the profits bigger. These connectors were tested with fake broker replies, not a
real account: make the first live month the smallest size possible.

### On TradingView (optional)

You don't need it any more; the app does the same and more. If you like TradingView's charts anyway:

`pine/mari-copilot.pine` is the same Copilot on any chart: it trades every past signal on paper on that chart, keeps
a scorebook per setup, and only stamps **TRADE** (with stop, target and size) when the setup earned it there.
The table shows each setup's record and the current verdict; alerts fire on granted trades. Paste it into the Pine
Editor, add it to a daily or 4-hour chart, and set your account size, risk and costs in its settings.
