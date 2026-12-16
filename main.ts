// Free Solana Hourly Bars Sprint bot.
//
// Goal: beat equal-weight buy-and-hold over a 72-hour window of hourly OHLCV bars.
// The edge comes from three rules:
//   1. Ride confirmed uptrends: a volatility-adjusted multi-lookback momentum score
//      (3/8/18 bars) concentrates capital in the strongest positive movers.
//   2. Cut losers fast: a held symbol that has fallen ~3.5% over 5 bars while its
//      momentum score is negative is sold immediately, even between rebalances.
//   3. Hold cash in a downtrend: if nothing scores positively the target is empty
//      and everything is sold, so a falling market cannot bleed the account.
//
// The bot is fully deterministic: no clock, no environment, no randomness.

import { runBars } from './vendor/makefun-bars.ts';
import type { BarsState, Batch, BuyInput, OrderInput, SellInput } from './vendor/makefun-bars.ts';

// Lookbacks (bars) and their weights for the momentum score. Short lookbacks react
// quickly, the 18-bar one filters noise; weights sum to 1.
const LOOKBACKS = [3, 8, 18] as const;
const WEIGHTS = [0.45, 0.35, 0.2] as const;

// Volatility is measured over at most this many one-bar returns.
const VOL_WINDOW = 18;

// Wide slippage tolerance so orders fill; the harness's own slippage is far smaller.
const SLIPPAGE_BPS = 1000;

// Emergency exit threshold: 5-bar log return below ln(0.965), i.e. roughly -3.5%.
const EMERGENCY_5BAR_LOG = Math.log(0.965);

// At most four concurrent names keeps the book focused and each position meaningful.
const MAX_SLOTS = 4;

// Per-symbol close history in human price units (raw close / 10^price_scale), so
// log returns are scale-free. Warm-up bars are appended too: momentum is ready to
// trade on the first scored bar.
const closes = new Map<string, number[]>();

// Seq at which each symbol's latest buy was sent. Used to avoid a rebalance
// immediately undoing a fill that has not even had one bar to prove itself.
const lastBoughtSeq = new Map<string, number>();

// Target names bought only after sell proceeds land in cash (a sell's proceeds
// never fund a buy in the same reply).
let pendingBuys: string[] = [];

// The first tradable batch that has scores always rebalances, even off the 3-bar grid.
let firstScoredRebalanceDone = false;

function history(symbol: string): number[] {
  let h = closes.get(symbol);
  if (h === undefined) {
    h = [];
    closes.set(symbol, h);
  }
  return h;
}

/** Append this batch's close for every hello symbol (repeat the last one when unpriced). */
function recordCloses(state: BarsState): void {
  for (const info of state.hello.symbols.values()) {
    const h = history(info.symbol);
    const raw = state.close(info.symbol);
    if (raw === null) {
      // Never priced yet: nothing to record. Otherwise carry the last price forward
      // so lookback indices still mean "bars ago".
      if (h.length > 0) h.push(h[h.length - 1]!);
      continue;
    }
    h.push(Number(raw) / 10 ** info.price_scale);
  }
}

/** Population standard deviation of the last min(18, available) one-bar log returns. */
function recentVol(h: number[]): number {
  const available = h.length - 1;
  const n = Math.min(VOL_WINDOW, available);
  if (n < 2) return 0;
  const rets: number[] = [];
  for (let i = h.length - n; i < h.length; i++) rets.push(Math.log(h[i]! / h[i - 1]!));
  const mean = rets.reduce((a, r) => a + r, 0) / rets.length;
  return Math.sqrt(rets.reduce((a, r) => a + (r - mean) ** 2, 0) / rets.length);
}

/**
 * Volatility-adjusted momentum: weighted mean of ln(last / close[lookback bars ago])
 * divided by vol * sqrt(lookback). Dividing by sqrt(lookback) makes longer horizons
 * comparable to shorter ones; dividing by vol stops a quiet asset from outranking a
 * genuinely strong one just because its returns are noisy. Null until 4 closes.
 */
function score(symbol: string): number | null {
  const h = closes.get(symbol);
  if (h === undefined || h.length <= 3) return null;
  const last = h[h.length - 1]!;
  const vol = recentVol(h);
  let sum = 0;
  let weightSum = 0;
  for (let k = 0; k < LOOKBACKS.length; k++) {
    const lb = LOOKBACKS[k]!;
    if (h.length > lb) {
      const ret = Math.log(last / h[h.length - 1 - lb]!);
      sum += WEIGHTS[k]! * ret / (vol * Math.sqrt(lb) + 1e-9);
      weightSum += WEIGHTS[k]!;
    }
  }
  return weightSum > 0 ? sum / weightSum : null;
}

/** Log return over the last 5 bars, or null when there are not 6 closes yet. */
function fiveBarReturn(symbol: string): number | null {
  const h = closes.get(symbol);
  if (h === undefined || h.length <= 5) return null;
  return Math.log(h[h.length - 1]! / h[h.length - 1 - 5]!);
}

/** All scored symbols, best first; ties break by symbol name for determinism. */
function rankedScores(): { symbol: string; score: number }[] {
  const out: { symbol: string; score: number }[] = [];
  for (const symbol of closes.keys()) {
    const s = score(symbol);
    if (s !== null) out.push({ symbol, score: s });
  }
  out.sort((a, b) => b.score - a.score || (a.symbol < b.symbol ? -1 : a.symbol > b.symbol ? 1 : 0));
  return out;
}

/**
 * Choose the target set: the top `slots` positive scorers, then a hysteresis pass.
 * A held name still ranked within slots+1 and positive keeps its place (replacing
 * the lowest-ranked non-held target member when full), which avoids churning in
 * and out on tiny rank changes and saves fees.
 */
function buildTarget(ranked: { symbol: string; score: number }[], slots: number, held: Set<string>): Set<string> {
  const target: string[] = [];
  for (const r of ranked) {
    if (target.length >= slots) break;
    if (r.score > 0) target.push(r.symbol);
  }
  for (let i = 0; i < ranked.length && i < slots + 1; i++) {
    const r = ranked[i]!;
    if (r.score <= 0 || target.includes(r.symbol) || !held.has(r.symbol)) continue;
    if (target.length < slots) {
      target.push(r.symbol);
      continue;
    }
    // Lowest-ranked non-held member: target is rank ordered, so scan from the end.
    let worst = -1;
    for (let j = target.length - 1; j >= 0; j--) {
      if (!held.has(target[j]!)) {
        worst = j;
        break;
      }
    }
    if (worst >= 0) target[worst] = r.symbol;
  }
  return new Set(target);
}

/**
 * Buy orders for `symbols`, splitting available cash evenly and capping each slice
 * at the harness weight limit. Skips zero slices, dust below the minimum notional,
 * already-held names, unpriced names, and never exceeds `room` orders.
 */
function buyOrders(state: BarsState, symbols: string[], room: number): BuyInput[] {
  const out: BuyInput[] = [];
  if (room <= 0) return out;
  const minNotional = BigInt(state.hello.fees.min_notional_quote_units);
  const list = symbols.filter((s) => !state.positions.has(s) && state.close(s) !== null);
  if (list.length === 0) return out;
  const slice = state.cash / BigInt(list.length);
  if (slice <= 0n) return out;
  // Never let one symbol take more than 35% of cash in a single reply: keeps the
  // book diversified even when only one name qualifies.
  const cashCap = (state.cash * 35n) / 100n;
  for (const symbol of list) {
    if (out.length >= room) break;
    const weight = state.weightRoom(symbol);
    let amount = slice < weight ? slice : weight;
    if (amount > cashCap) amount = cashCap;
    if (amount <= 0n || amount < minNotional) continue;
    out.push({ side: 'buy', symbol, notional_quote_units: amount, max_slippage_bps: SLIPPAGE_BPS });
    lastBoughtSeq.set(symbol, state.seq);
  }
  return out;
}

/**
 * Emergency exits run on every tradable batch: a position down ~3.5% over 5 bars
 * whose momentum has turned negative is sold whole. This is the "cut losers" rule
 * and it deliberately ignores the just-bought guard, because a crash should always
 * be able to exit.
 */
function emergencyExits(state: BarsState): SellInput[] {
  const out: SellInput[] = [];
  for (const [symbol, pos] of state.positions) {
    if (pos.qty <= 0n) continue;
    const r5 = fiveBarReturn(symbol);
    if (r5 === null || !(r5 < EMERGENCY_5BAR_LOG)) continue;
    const s = score(symbol);
    if (s === null || !(s < 0)) continue;
    out.push({ side: 'sell', symbol, qty: pos.qty, max_slippage_bps: SLIPPAGE_BPS });
  }
  return out;
}

function onBatch(state: BarsState, _batch: Batch): OrderInput[] {
  recordCloses(state);

  // Warm-up orders are rejected by the harness: only gather history there.
  if (state.warmingUp) return [];

  const cap = state.hello.caps.max_orders_per_bar;
  const orders: OrderInput[] = [];

  // Emergency exits first: sells take priority and their slots come off the cap.
  for (const sell of emergencyExits(state)) {
    if (orders.length >= cap) break;
    orders.push(sell);
  }

  // Proceeds from a previous rebalance's sells are in cash now: only buy.
  if (pendingBuys.length > 0) {
    const queued = pendingBuys;
    pendingBuys = [];
    orders.push(...buyOrders(state, queued, cap - orders.length));
    return orders;
  }

  const ranked = rankedScores();
  const hasScores = ranked.length > 0;
  // Rebalance on the 3-bar grid, plus the first scored batch so we do not sit out
  // the start of the window.
  const due = hasScores && (!firstScoredRebalanceDone || state.seq % 3 === 0);
  if (!due) return orders;
  firstScoredRebalanceDone = true;

  const slots = Math.min(MAX_SLOTS, state.hello.caps.max_open_positions, cap);
  const held = new Set(state.positions.keys());
  const target = buildTarget(ranked, slots, held);

  // Sell everything that is no longer wanted (including all positions when the
  // target is empty: hold cash in a downtrend).
  const sells: SellInput[] = [];
  for (const [symbol, pos] of state.positions) {
    if (target.has(symbol) || pos.qty <= 0n) continue;
    // Don't dump a name bought on the immediately preceding batch: it has not had
    // a bar to move yet, and the fill may not even be reflected in the account we
    // see. Emergency exits above are exempt from this guard.
    const bought = lastBoughtSeq.get(symbol);
    if (bought !== undefined && state.seq - bought < 2) continue;
    sells.push({ side: 'sell', symbol, qty: pos.qty, max_slippage_bps: SLIPPAGE_BPS });
  }
  const roomForSells = cap - orders.length;
  const sentSells = sells.slice(0, Math.max(0, roomForSells));
  orders.push(...sentSells);

  const notHeld = [...target].filter((s) => !held.has(s));
  if (sentSells.length > 0 || orders.some((o) => o.side === 'sell')) {
    // A sell's proceeds never fund a buy in the same reply: queue for next batch.
    pendingBuys = notHeld;
  } else {
    orders.push(...buyOrders(state, notHeld, cap - orders.length));
  }
  return orders;
}

await runBars({ onBatch });
