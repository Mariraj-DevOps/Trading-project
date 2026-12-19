# Mari Bot — day trading & swing trading bot

Trades crypto automatically with the **same rules as the Mari Trend Pilot indicator**
(`../pine/mari-trend-pilot.pine`), on **15m, 1h and 4h** candles only.

| Style        | Timeframe | Trend filter it checks |
|--------------|-----------|------------------------|
| Day trading  | 15m       | 1h                     |
| Day trading  | 1h        | 4h                     |
| Swing        | 4h        | 1 day                  |

It works with most crypto exchanges (Binance, Bybit, OKX, …) through the `ccxt` library.
It does **not** need TradingView: it downloads candles from the exchange itself.

## The rules (same as the indicator)

1. **Trend** — 50 EMA above 200 EMA, price above 200 EMA, higher timeframe agrees. Weak trend (ADX < 20) → no trade.
2. **Wait** — never buys a spike; waits for price to pull back to the 20 EMA.
3. **Enter** — a green candle closes back above the 20 EMA and the previous candle's high → BUY (mirror for SELL).
4. **Stop** — just beyond the pullback's low, plus half an ATR.
5. **Targets** — TP1 / TP2 / TP3 at 1, 2, 3 times the risk. After TP1 the stop moves to entry, then trails, so a strong trend keeps running.
6. **Exit** — the stop is hit or the trend flips.

Only **closed** candles are used, so it never acts on a candle that is still moving.

## Safety built in

- Risks **1 % of the account per trade** (`risk_pct`), sized from the stop distance.
- **One position per coin**, at most `max_open_positions` at once.
- **Daily loss limit** (`max_daily_loss_pct`, default 3 %): no new trades until the next day (UTC).
- On futures, a **stop order sits on the exchange**, so you are protected even if your computer or internet goes down.
- Create a file named `STOP` in this folder → no new trades (open ones are still managed).
- Create a file named `CLOSEALL` → closes everything and the bot stops.
- Real money needs **both** `"mode": "live"` **and** the `--confirm-live` flag.
- After a restart it remembers its open trades (`state.json`). Every closed trade is written to `trades.csv`.

## Step by step

### 1. Install (once)

```bash
cd bot
```

```bash
python -m pip install -r requirements.txt
```

```bash
cp config.example.json config.json
```

### 2. Backtest first — does it work on your coin and timeframe?

```bash
python -m mari_bot.backtest --symbol BTC/USDT --timeframes 15m 1h 4h --days 365
```

It prints, per timeframe: trades, win rate, average R, profit factor, worst losing streak, max drawdown.
Fees are included (`--fee-pct`, default 0.05 % per side). Add `--no-short` for a spot account.
**If a timeframe shows a profit factor below about 1.3 or a big drawdown, leave it out of `config.json`.**

### 3. Paper trading — real prices, fake money (no keys needed)

Keep `"mode": "paper"` and run:

```bash
python -m mari_bot.bot --config config.json
```

Leave it running for **at least 2–4 weeks**. Check `trades.csv` and `bot.log`.

### 4. Testnet — real orders, test money

Make a testnet account on your exchange, create API keys there, then set them as environment variables
(Windows PowerShell shown; use `export` on Mac/Linux):

```bash
$env:MARI_API_KEY="your-testnet-key"
```

```bash
$env:MARI_API_SECRET="your-testnet-secret"
```

Set `"mode": "testnet"` in `config.json` and run the same command as step 3.
Not every exchange has a testnet in ccxt (Bybit does; Binance futures moved to a "demo" system), so check this step works before going further.

### 5. Live — only after paper and testnet look right

- Create API keys with **trading allowed and withdrawals OFF**. If your exchange lets you, restrict the key to your IP address.
- Start small: `risk_pct` 0.5, one or two coins.
- `"market_type": "spot"` = buys only. `"market_type": "future"` allows sells/shorts; symbols then look like `BTC/USDT:USDT`. Keep `leverage` low (1–3); the stop already controls your risk.

```bash
python -m mari_bot.bot --config config.json --confirm-live
```

### Phone notifications (optional)

Create a Telegram bot with @BotFather, then set `TELEGRAM_TOKEN` and `TELEGRAM_CHAT_ID` the same way as the API keys.
You will get a message for every entry, target hit, stop move and exit.

### Keeping it running

The bot must stay running to manage trades. A home PC that sleeps will miss candles;
a small always-on cloud server (VPS) is better for live trading.

## Tests

```bash
python -m pytest -q
```

They run the whole bot against a fake exchange: entries, stops, break-even, trailing, trend flips,
the daily-loss / STOP / CLOSEALL switches, and restarts.

## Be honest with yourself

- A backtest is not a promise. Markets change, and the bot will have losing streaks.
- Never trade money you cannot afford to lose. Check the tax and legal rules for crypto trading where you live.
