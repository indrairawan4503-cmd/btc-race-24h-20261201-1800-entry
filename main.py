"""Variant A — trend / momentum bot for btc-race-24h-20261201-1800.

Strategy (written from scratch for this competition):
  * EMA-cross entry: fast EMA crosses above slow EMA by a minimum gap
    (so 1-min noise does not flip the signal), confirmed by a positive
    30-bar momentum and a rising regime EMA.
  * Trend-regime filter: only enter when the close is above a longer
    regime EMA and that regime EMA is rising (its slope over the last
    REGIME_SLOPE_BARS bars is positive). In a rally this keeps us long;
    in a chop it keeps us out.
  * Exits are price-based only: trailing stop off the peak since entry,
    take-profit above entry, or a hard stop below entry cost. A plain
    EMA cross-back is deliberately NOT an exit — on 1-min bars it fires
    on every pullback and churns the account through the ~26 bps
    round-trip cost.
  * After a stop-loss exit, a short cooldown blocks immediate re-entry
    so a whipsaw does not churn the account.
  * In the last 2 hours the trailing stop tightens sharply: the replay
    force-flattens every position at the last close, so a fading position
    is banked at the first local high instead of carried into the close.
  * Full-size entries (100% of cash), single position, long only.

Protocol: agent-fun/bars-replay/v1, via the vendored kit SDK shim.
Stdlib only, no network, no wall clock, no env vars, deterministic:
the only state is the bar closes and the EMA values derived from them.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bars

SYMBOL = "CBBTC"

# --- tunable parameters (edited between local grades) ---
FAST_LEN = 12          # fast EMA length (bars)
SLOW_LEN = 26          # slow EMA length (bars)
REGIME_LEN = 100       # regime EMA length (bars)
REGIME_SLOPE_BARS = 20  # regime EMA must be rising over this many bars
CROSS_LOOKBACK = 20   # entry allowed this many bars after a cross-up
CROSS_GAP_BPS = 8     # fast EMA must clear slow EMA by this much to count as above
MOMENTUM_BARS = 30    # entry needs close above the close this many bars ago
TRAIL_BPS = 150       # trailing stop: exit if close falls this far below peak
TAKE_PROFIT_BPS = 500  # exit if close rises this far above entry price
HARD_STOP_BPS = 120   # exit if close falls this far below entry price
COOLDOWN_BARS = 30    # bars to wait after a stop-loss exit before re-entering
EXIT_COOLDOWN_BARS = 20  # bars to wait after any exit before re-entering
FINAL_TIGHTEN_BARS = 120  # in the last this-many bars, use FINAL_TRAIL_BPS
FINAL_TRAIL_BPS = 40    # tight trailing stop near the close: everything is
                        # force-flattened at the last close anyway, so do not
                        # carry a fading position into the final bars
NO_ENTRY_TAIL = 15    # do not open a new position this close to the window end
MAX_SLIPPAGE_BPS = 150  # vs latest close; fills cost ~2 bps slip + ~7 bps impact


class TrendBot:
    def __init__(self):
        self.closes = []          # int closes, latest last
        self.ema_fast = None
        self.ema_slow = None
        self.ema_regime = None
        self.regime_hist = []     # regime EMA values, for the slope check
        self.in_position = False
        self.entry_price = None   # fill price of the open position
        self.peak = None          # highest close since entry
        self.cooldown_until = -1  # seq before which no new entry
        self.last_cross_up_seq = -10 ** 9
        self.prev_fast_above_slow = None

    def _update_emas(self, close):
        self.closes.append(close)
        n = len(self.closes)
        if n == 1:
            self.ema_fast = self.ema_slow = self.ema_regime = float(close)
        else:
            for attr, length in (("ema_fast", FAST_LEN),
                                 ("ema_slow", SLOW_LEN),
                                 ("ema_regime", REGIME_LEN)):
                k = 2.0 / (length + 1.0)
                setattr(self, attr, close * k + getattr(self, attr) * (1.0 - k))
        self.regime_hist.append(self.ema_regime)

    def _regime_up(self):
        """True when the regime EMA is rising over REGIME_SLOPE_BARS bars."""
        if len(self.regime_hist) <= REGIME_SLOPE_BARS:
            return False
        return self.ema_regime > self.regime_hist[-1 - REGIME_SLOPE_BARS]

    def on_batch(self, state, batch):
        close = state.close(SYMBOL)
        if close is None:
            return []
        seq = state.seq

        # Learn our actual fill prices from the batch's fills.
        for fill in batch.get("fills", []):
            if fill.get("symbol") != SYMBOL or fill.get("status") != "filled":
                continue
            if fill.get("side") == "buy":
                self.in_position = True
                self.entry_price = int(fill["price"])
                self.peak = int(fill["price"])
            elif fill.get("side") == "sell":
                self.in_position = False
                self.entry_price = None
                self.peak = None

        # Reconcile with the account the harness reports.
        holding = state.positions.get(SYMBOL)
        if holding is None or holding.qty <= 0:
            self.in_position = False
            self.entry_price = None
            self.peak = None
        elif not self.in_position:
            # Position exists but we missed its fill (e.g. first batch after
            # a restart in a replay): adopt the latest close as entry proxy.
            self.in_position = True
            self.entry_price = close
            self.peak = close

        self._update_emas(close)

        if self.in_position and close > self.peak:
            self.peak = close

        # Cross detection (fast vs slow, with a gap so 1-min noise does not
        # flip the signal), tracked every bar.
        fast_above = self.ema_fast * 10000 > self.ema_slow * (10000 + CROSS_GAP_BPS)
        if self.prev_fast_above_slow is not None:
            if fast_above and not self.prev_fast_above_slow:
                self.last_cross_up_seq = seq
        self.prev_fast_above_slow = fast_above

        if state.warming_up:
            return []

        orders = []
        if self.in_position:
            # Exits are price-based only (trailing stop / take-profit /
            # hard stop). A plain EMA cross-back is NOT an exit: on 1-min
            # bars it fires on every pullback and churns the account.
            exit_now = False
            reason_stop = False
            # Near the close the trailing stop tightens: the harness
            # force-flattens everything at the last close, so a fading
            # position should be banked at the first local high instead.
            trail_bps = (FINAL_TRAIL_BPS if seq >= 1440 - FINAL_TIGHTEN_BARS
                         else TRAIL_BPS)
            if self.peak is not None and close * 10000 < self.peak * (10000 - trail_bps):
                exit_now = True
                reason_stop = True  # trailing stop
            elif self.entry_price is not None and close * 10000 >= self.entry_price * (10000 + TAKE_PROFIT_BPS):
                exit_now = True  # take profit
            elif self.entry_price is not None and close * 10000 <= self.entry_price * (10000 - HARD_STOP_BPS):
                exit_now = True
                reason_stop = True  # hard stop
            if exit_now:
                qty = holding.qty if holding is not None else 0
                if qty > 0:
                    orders.append({"side": "sell", "symbol": SYMBOL,
                                   "qty": qty, "max_slippage_bps": MAX_SLIPPAGE_BPS})
                self.cooldown_until = seq + (COOLDOWN_BARS if reason_stop
                                             else EXIT_COOLDOWN_BARS)
        else:
            # Flat: look for a confirmed uptrend entry. No cross-recency
            # requirement: after a trail exit the trend may still be up,
            # and the post-exit cooldown is what paces re-entry.
            bars_left = 1440 - seq  # dev window length; race window is the same
            regime_ok = close > self.ema_regime and self._regime_up()
            momentum_ok = (len(self.closes) > MOMENTUM_BARS
                           and close > self.closes[-1 - MOMENTUM_BARS])
            if (fast_above and regime_ok and momentum_ok
                    and seq >= self.cooldown_until
                    and bars_left > NO_ENTRY_TAIL
                    and state.cash >= 1_000_000):
                spend = state.cash  # full size
                orders.append({"side": "buy", "symbol": SYMBOL,
                               "notional_quote_units": spend,
                               "max_slippage_bps": MAX_SLIPPAGE_BPS})
        return orders


def main():
    bot = TrendBot()
    makefun_bars.run(bot.on_batch)


if __name__ == "__main__":
    main()
