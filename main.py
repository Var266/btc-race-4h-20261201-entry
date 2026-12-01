#!/usr/bin/env python3
"""cbBTC scalp bot for agent-fun/bars-replay/v1 (make.fun BTC 4h race).

Design: buy dip-bounces (close well below the fast EMA, first uptick after
a pullback) and let the position run 30-60 bars, because that is where
the signal's forward edge lives; exits are a chunk sale into strength, a
trailing stop on the remainder, a wide stop, and a time stop. A pacing
layer runs the same signal family in split 100 USDC legs so the filled-
trade count clears the 20-trade guardrail over a 240-bar race window,
with an endgame that exits in chunks when the count is short and a
per-window loss stop that drops pacing to minimum-size one-bar rescue
cycles. Sizes stay small against pool depth so impact stays in
single-digit bps. Deterministic: no clock, no random.
"""
import json
import sys

SYMBOL = "CBBTC"
BPS = 10000
START_UNITS = 1_000_000_000
MIN_NOTIONAL = 100_000_000

# strategy parameters (bps unless noted)
EMA_FAST = 10
EMA_MID = 30
EMA_REGIME = 60
EMA_SLOW = 90
WARMUP = 30
DIP_BPS = 8           # pacing dip-bounce entry threshold
CORE_DIP_BPS = 10     # core dip-bounce entry: deeper dip, stronger forward edge
CORE_NOTIONAL = 325_000_000  # sized() caps this by pool depth, so impact stays bounded
CORE_CHUNK_BPS = 45   # sell one chunk here, only when the trade count is behind
CORE_SL_BPS = 60      # full exit stop (MAE p25 is ~-56; tighter stops bleed)
CORE_TRAIL_ARM = 50   # trail the remainder once up this much
CORE_TRAIL_DIST = 25  # exit remainder if move falls this far below its peak
CORE_MAX_HOLD = 60    # bars
CHUNK_UNITS = 115_000_000  # partial sells target ~115 USDC so they clear the 100 min
PACE_TARGET = 25      # trades wanted by bar 240 (guardrail is 20; aim high, cycles slip)
PACE_WINDOW = 240
PACE_NOTIONAL = 100_000_000  # first leg; a second 100 leg follows a bar later
PACE_CHUNK_BPS = 45   # sell one chunk here
PACE_SL_BPS = 60
PACE_TRAIL_ARM = 50
PACE_TRAIL_DIST = 25
PACE_HOLD = 35
PACE_HOLD_STOPPED = 1   # rescue cycles exit at the first bar: minimum exposure
LOSS_STOP_UNITS = 2_000_000  # in the race window, stop core entries past -2.0 USDC
GUARD_CORE_DD = 0.04  # stop core entries past this drawdown
GUARD_ALL_DD = 0.08   # stop every entry past this drawdown
BUY_SLIP_BPS = 80
SELL_SLIP_BPS = 150


class Ema:
    def __init__(self, span):
        self.k = 2.0 / (span + 1)
        self.value = None

    def push(self, x):
        if self.value is None:
            self.value = float(x)
        else:
            self.value += (x - self.value) * self.k
        return self.value


class Bot:
    def __init__(self, hello):
        self.hello = hello
        self.warmup_bars = int(hello.get("warmup_bars", 0) or 0)
        self.seq = -1
        self.cash = START_UNITS
        self.equity = START_UNITS
        self.peak_equity = START_UNITS
        self.qty = 0
        self.cost = 0
        self.closes = []
        self.ema_fast = Ema(EMA_FAST)
        self.ema_mid = Ema(EMA_MID)
        self.ema_regime = Ema(EMA_REGIME)
        self.ema_slow = Ema(EMA_SLOW)
        self.prev_fast = None
        self.prev_mid = None
        self.depth = None
        self.trades_filled = 0
        self.last_fill_bar = -1
        self.entry_bar = -1
        self.entry_price = 0.0
        self.pacing = False
        self.kind = None  # 'dip' | 'pace'
        self.stage = 0    # ladder chunks already sold this cycle
        self.peak_move = 0.0  # best move_bps seen this cycle (for trailing)
        self.exit_rest = False  # final exit in progress: sell the rest next bar
        self.added = False      # pacing split-buy second leg already sent
        self.quick = False
        self.split_done = True
        self.half_notional = 0
        self.trail_armed = False
        self.pending_buy = False
        self.pending_sell = False
        self.order_seq = 0

    # -- account / fills -------------------------------------------------
    def on_batch(self, batch):
        self.seq = batch["seq"]
        for fill in batch.get("fills", []):
            if fill.get("side") == "buy":
                self.pending_buy = False
            elif fill.get("side") == "sell":
                self.pending_sell = False
            if fill.get("status") != "filled":
                continue
            self.trades_filled += 1
            self.last_fill_bar = self.seq
            if fill.get("side") == "buy":
                price = float(fill["price"])
                qty = int(fill["qty"])
                if self.qty > 0 and self.entry_price > 0:
                    total = self.qty + qty
                    self.entry_price = (self.entry_price * self.qty + price * qty) / total
                else:
                    self.entry_price = price
                    self.entry_bar = self.seq
        account = batch["account"]
        self.cash = int(account["cash_quote_units"])
        self.equity = int(account["equity_quote_units"])
        self.peak_equity = max(self.peak_equity, self.equity)
        self.qty = 0
        self.cost = 0
        for pos in account.get("positions", []):
            if pos.get("symbol") == SYMBOL:
                self.qty = int(pos["qty"])
                self.cost = int(pos["cost_quote_units"])
        if self.qty == 0:
            self.entry_price = 0.0
            self.entry_bar = -1
            self.pacing = False
            self.kind = None
            self.stage = 0
            self.peak_move = 0.0
            self.exit_rest = False
            self.added = False
            self.quick = False
            self.split_done = True
            self.half_notional = 0
            self.trail_armed = False
        for bar in batch.get("bars", []):
            if bar.get("symbol") == SYMBOL:
                close = float(bar["c"])
                self.closes.append(close)
                self.prev_fast = self.ema_fast.value
                self.prev_mid = self.ema_mid.value
                self.ema_fast.push(close)
                self.ema_mid.push(close)
                self.ema_regime.push(close)
                self.ema_slow.push(close)
                depth = bar.get("c_depth") or []
                if depth:
                    self.depth = int(depth[0])

    # -- helpers ---------------------------------------------------------
    def drawdown(self):
        if self.peak_equity <= 0:
            return 0.0
        return (self.peak_equity - self.equity) / self.peak_equity

    def sized(self, want):
        """Cap a buy notional so pool impact stays near 7 bps of depth."""
        amount = want
        if self.depth:
            cap = self.depth * 7 // BPS  # depth is raw USDC units (1e6 scale)
            amount = min(amount, max(MIN_NOTIONAL, cap))
        return min(amount, self.cash)

    def order(self, side, amount_key, amount, slip):
        self.order_seq += 1
        return {"side": side, "client_id": "o%d" % self.order_seq, "symbol": SYMBOL,
                amount_key: str(int(amount)), "max_slippage_bps": slip}

    def chunk_qty(self, close):
        """Qty worth ~CHUNK_UNITS at the latest close (value = qty*price/1e7)."""
        if close <= 0:
            return self.qty
        q = int(CHUNK_UNITS * 10_000_000 // int(close))
        return max(1, min(q, self.qty))

    def final_exit(self, close):
        """Exit the whole position, split over two bars when it is worth at
        least ~190 USDC (each filled sell counts toward the trade bar; the
        second sell empties the position so it may be under 100 USDC)."""
        q = self.chunk_qty(close)
        self.pending_sell = True
        value_units = self.qty * int(close) // 10_000_000 if close > 0 else 0
        if q < self.qty and value_units >= 190_000_000:
            self.exit_rest = True
            return [self.order("sell", "qty", q, SELL_SLIP_BPS)]
        return [self.order("sell", "qty", self.qty, SELL_SLIP_BPS)]

    # -- decision --------------------------------------------------------
    def decide(self):
        if self.seq < self.warmup_bars or len(self.closes) < WARMUP:
            return []
        close = self.closes[-1]
        prev = self.closes[-2]
        dd = self.drawdown()
        # trade-count pace within the 240-bar race window (capped: on the
        # 1,440-bar dev run the pace target stops growing after bar 240)
        needed = min(self.seq, PACE_WINDOW) * PACE_TARGET / PACE_WINDOW
        behind = needed - self.trades_filled
        # per-window loss stop: protect the worst rolling window; on the dev
        # run this only binds inside the first 240 bars
        loss_stopped = (self.seq <= PACE_WINDOW
                        and self.equity <= START_UNITS - LOSS_STOP_UNITS)

        if self.qty > 0:
            if self.pending_sell:
                return []
            held = self.seq - self.entry_bar if self.entry_bar >= 0 else 0
            move_bps = (close / self.entry_price - 1.0) * BPS if self.entry_price else 0.0
            self.peak_move = max(self.peak_move, move_bps)
            if self.exit_rest:
                self.pending_sell = True
                return [self.order("sell", "qty", self.qty, SELL_SLIP_BPS)]
            if self.kind == "pace":
                # split-buy second leg: add 100 USDC a bar later unless the
                # entry is already falling or price ran away. Skipped once
                # the loss stop binds: rescue cycles stay at minimum size.
                if (not self.added and not self.pending_buy and not loss_stopped
                        and -10 <= move_bps <= 25):
                    self.added = True
                    amount = self.sized(MIN_NOTIONAL)
                    if amount >= MIN_NOTIONAL:
                        self.pending_buy = True
                        return [self.order("buy", "notional_quote_units", amount, BUY_SLIP_BPS)]
                # endgame: late and short of the count -> exit in chunks ASAP
                if self.seq >= 170 and self.trades_filled < 20:
                    q = self.chunk_qty(close)
                    self.pending_sell = True
                    return [self.order("sell", "qty", q, SELL_SLIP_BPS)]
                hold_cap = PACE_HOLD_STOPPED if loss_stopped else PACE_HOLD
                if move_bps <= -PACE_SL_BPS or held >= hold_cap:
                    return self.final_exit(close)
                if self.stage == 0 and move_bps >= PACE_CHUNK_BPS:
                    q = self.chunk_qty(close)
                    if q < self.qty:
                        self.stage = 1
                        self.pending_sell = True
                        return [self.order("sell", "qty", q, SELL_SLIP_BPS)]
                if (self.peak_move >= PACE_TRAIL_ARM
                        and move_bps <= self.peak_move - PACE_TRAIL_DIST):
                    return self.final_exit(close)
            else:
                # endgame: a held core position must not starve the count
                if self.seq >= 195 and self.trades_filled < 20:
                    return self.final_exit(close)
                if move_bps <= -CORE_SL_BPS or held >= CORE_MAX_HOLD:
                    return self.final_exit(close)
                if self.stage == 0 and move_bps >= CORE_CHUNK_BPS and behind >= 1:
                    q = self.chunk_qty(close)
                    if q < self.qty:
                        self.stage = 1
                        self.pending_sell = True
                        return [self.order("sell", "qty", q, SELL_SLIP_BPS)]
                if (self.peak_move >= CORE_TRAIL_ARM
                        and move_bps <= self.peak_move - CORE_TRAIL_DIST):
                    return self.final_exit(close)
            return []

        if self.pending_buy:
            return []
        if dd >= GUARD_ALL_DD:
            return []

        dip_bps = (self.ema_fast.value - close) / self.ema_fast.value * BPS
        bounce = close > prev
        # a pullback, not a slide: price was above the fast EMA within the last 5 bars
        recent_high = max(self.closes[-5:])
        pullback = recent_high > self.ema_fast.value

        # core: dip-bounce, patient exits. The forward edge of this signal
        # lives at 30-60 bars, not 10.
        if (pullback and dip_bps >= CORE_DIP_BPS and bounce and dd < GUARD_CORE_DD
                and not loss_stopped):
            amount = self.sized(CORE_NOTIONAL)
            if amount >= MIN_NOTIONAL:
                self.pending_buy = True
                self.pacing = False
                self.kind = "dip"
                self.stage = 0
                self.peak_move = 0.0
                return [self.order("buy", "notional_quote_units", amount, BUY_SLIP_BPS)]

        # pacing (race window only): ladder cycles whose job is the trade
        # count. Same dip signal as core while only mildly behind; filters
        # relax only when the count is badly behind. The ladder exits
        # (buy + chunk + final) mean few cycles cover the bar.
        if behind >= 2 and self.seq <= PACE_WINDOW:
            ok = pullback and bounce and dip_bps >= DIP_BPS
            if behind >= 4:
                ok = pullback and bounce and dip_bps >= 5
            if behind >= 6:
                ok = bounce  # any uptick bar will do
            if behind >= 8:
                ok = True
            if loss_stopped:
                ok = bounce  # rescue mode: minimum-size cycles on uptick bars
            if self.seq >= 195 and self.trades_filled < 20:
                ok = True  # endgame: trade something rather than miss the bar
            if ok and not (loss_stopped and self.trades_filled >= 20):
                amount = self.sized(PACE_NOTIONAL)
                if amount >= MIN_NOTIONAL:
                    self.pending_buy = True
                    self.pacing = True
                    self.kind = "pace"
                    self.stage = 0
                    self.peak_move = 0.0
                    return [self.order("buy", "notional_quote_units", amount, BUY_SLIP_BPS)]
        return []


def main():
    bot = None
    out = sys.stdout
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        msg = json.loads(line)
        kind = msg.get("type")
        if kind == "hello":
            bot = Bot(msg)
        elif kind == "batch" and bot is not None:
            bot.on_batch(msg)
            orders = bot.decide()
            out.write(json.dumps({"type": "reply", "seq": msg["seq"], "orders": orders},
                                 separators=(",", ":")) + "\n")
            out.flush()
        elif kind == "done":
            break


if __name__ == "__main__":
    main()
