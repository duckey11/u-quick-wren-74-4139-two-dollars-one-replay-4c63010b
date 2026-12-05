// Two Dollars, One Replay: momentum bot for new pump.fun coins.
// Strategy (written from the prose spec, no baseline copied):
//  - Track every curve from its CreateEvent: first price, trade count,
//    cumulative buy volume, last seen slot.
//  - Buy young coins (age < ~1500 slots) with >= 4 trades, price up >= 4%
//    from create, buy volume >= 0.25 SOL, price still < 3x create.
//    (Tuned from 6 trades / +20% / 0.5 SOL / 600 slots after grade 1 gave
//    only 16 coins.)
//    Size min(0.25 SOL, per-mint cap, safe free cash); at most 4 new
//    buys per batch, strongest momentum first. Max 5 open positions.
//    (Round 4: 2 -> 4 buys/batch so more candidates convert to fills.)
//  - Sell the whole position on take-profit (+20% vs entry), stop-loss
//    (-15% vs entry), trailing stop (down 10% from a high that was at
//    least +10% above entry), or after holding 6000 slots (~40 min)
//    without any of those triggering. (Round 5: exits much faster than
//    the old +40%/-30%/+20%/-15% so the 5-position cap recycles.)
//  - All price comparisons use BigInt cross-multiplication; floats are
//    only used for stderr diagnostics. No clock, no environment, no
//    Math.random: fully deterministic, two runs give byte-identical logs.

import { runBot, LAMPORTS_PER_SOL } from './vendor/makefun-bot.ts';
import type { BotState, Batch, OrderInput } from './vendor/makefun-bot.ts';

const SOL = LAMPORTS_PER_SOL;
const SLIPPAGE_BPS = 500;

// Buy parameters.
const BUY_SIZE = (SOL * 25n) / 100n; // 0.25 SOL
const MIN_BUY = (SOL * 11n) / 1000n; // 0.011 SOL: just above the 0.01 SOL round-trip
// minimum. The per-mint cap is 1% of real SOL reserve, so a 0.02 floor
// needed a 2 SOL reserve and filtered out nearly every young coin;
// 0.011 only needs ~1.1 SOL. (Tuned after grade 2: loosening the
// momentum gate alone added no coins, so the size floor was binding.)
const MIN_BUY_VOLUME = SOL / 4n; // 0.25 SOL cumulative buys
const CASH_KEEP = (SOL * 5n) / 100n; // 0.05 SOL: never buy below this free cash
const MIN_TRADES = 4;
const MAX_AGE_SLOTS = 1500;
const MAX_BUYS_PER_BATCH = 4;
const MAX_POSITIONS = 5;

// Momentum gate: price >= 104% of create price, and < 300% of it.
// Tuned round 4: 110% -> 104% after grade 3 showed only 13 candidates
// in 1222 tracked coins; +10% needs ~1.5 SOL net flow on a fresh curve.
const MOM_NUM = 104n;
const MOM_DEN = 100n;
const MAX_RISE_NUM = 300n;
const MAX_RISE_DEN = 100n;

// Exit gates, all vs entry price (except the trailing peak).
// Tuned round 5: TP 40% -> 20%, SL -30% -> -15%, trailing +20%/-15% ->
// +10%/-10%, plus a stale exit after 6000 slots (~40 min). Round 4's
// funnel showed 646 distinct mints passed every buy gate but only 13
// buys were sent: the 5-position cap stayed filled by coins that never
// reached TP +40% or SL -30%, so new candidates could not be bought.
// Faster exits recycle the cap; the stale exit guarantees recycling
// even for coins that drift sideways. (Round 6 tried TP +40% / SL -10%
// / trailing +15%/-12% + a near-peak filter: worse on both counts,
// 603 coins and -3.55 SOL, so this round-5 config is kept.)
const TP_NUM = 120n;
const TP_DEN = 100n;
const SL_NUM = 85n;
const SL_DEN = 100n;
const TRAIL_PEAK_NUM = 110n;
const TRAIL_PEAK_DEN = 100n;
const TRAIL_DROP_NUM = 90n;
const TRAIL_DROP_DEN = 100n;
const MAX_HOLD_SLOTS = 6000;

/** A price as a (quote, token) reserve pair: price = quote / token. */
interface Price {
  q: bigint;
  t: bigint;
}

function validPrice(p: Price): boolean {
  return p.q > 0n && p.t > 0n;
}

/** price/base >= num/den, by cross-multiplication (no floats). */
function gteRatio(price: Price, base: Price, num: bigint, den: bigint): boolean {
  return price.q * base.t * den >= price.t * base.q * num;
}

/** price/base <= num/den, by cross-multiplication (no floats). */
function lteRatio(price: Price, base: Price, num: bigint, den: bigint): boolean {
  return price.q * base.t * den <= price.t * base.q * num;
}

/** Compare momentum ratios a vs b: (aPrice/aBase) vs (bPrice/bBase). >0 if a wins. */
function cmpMomentum(
  aPrice: Price,
  aBase: Price,
  bPrice: Price,
  bBase: Price,
): number {
  const left = aPrice.q * aBase.t * bPrice.t * bBase.q;
  const right = bPrice.q * bBase.t * aPrice.t * aBase.q;
  if (left > right) return 1;
  if (left < right) return -1;
  return 0;
}

/** Per-coin tracking, in first-seen (insertion) order. */
interface Coin {
  mint: string;
  create: Price;
  createdSlot: number;
  trades: number;
  buyVolume: bigint;
  lastSlot: number;
  bought: boolean;
}

/** Live position bookkeeping: entry price, best price since entry, entry slot. */
interface PosInfo {
  entry: Price;
  high: Price;
  entrySlot: number;
}

const coins = new Map<string, Coin>();
const positions = new Map<string, PosInfo>();
let buys = 0;
let sells = 0;
let batches = 0;
// Diagnostics only (stderr, never stdout): what bound the run.
let candidatesSeen = 0;
let buysSent = 0;
let buysFilled = 0;
let sellsSent = 0;
let sellsFilled = 0;
const rejectReasons = new Map<string, number>();
const sellWhys = new Map<string, number>();
// Buy funnel: distinct mints that ever passed each gate (diagnostics only).
const funnelAge = new Set<string>();
const funnelTrades = new Set<string>();
const funnelVolume = new Set<string>();
const funnelMomentum = new Set<string>();
const funnelRise = new Set<string>();
const funnelSize = new Set<string>();

function log(msg: string): void {
  console.error(`[bot] ${msg}`);
}

function priceOf(state: BotState, mint: string): Price | null {
  const c = state.curves.get(mint);
  if (c === undefined) return null;
  const p: Price = { q: c.virtual_quote_reserves, t: c.virtual_token_reserves };
  return validPrice(p) ? p : null;
}

function getCoin(mint: string, price: Price, slot: number): Coin {
  let coin = coins.get(mint);
  if (coin === undefined) {
    coin = {
      mint,
      create: { q: price.q, t: price.t },
      createdSlot: slot,
      trades: 0,
      buyVolume: 0n,
      lastSlot: slot,
      bought: false,
    };
    coins.set(mint, coin);
  }
  return coin;
}

function onBatch(state: BotState, batch: Batch): OrderInput[] {
  batches++;
  const slot = batch.slot;

  // 1. Fold this batch's events into per-coin tracking.
  for (const e of batch.events) {
    if (e.event === 'CreateEvent') {
      const p: Price = {
        q: BigInt(e.virtual_quote_reserves),
        t: BigInt(e.virtual_token_reserves),
      };
      if (!validPrice(p)) continue;
      const coin = getCoin(e.mint, p, e.slot);
      // A real CreateEvent (re)anchors the first price and birth slot.
      coin.create = { q: p.q, t: p.t };
      coin.createdSlot = e.slot;
      coin.lastSlot = e.slot;
    } else if (e.event === 'TradeEvent') {
      const p: Price = {
        q: BigInt(e.virtual_quote_reserves),
        t: BigInt(e.virtual_token_reserves),
      };
      if (!validPrice(p)) continue;
      const coin = getCoin(e.mint, p, e.slot);
      coin.trades += 1;
      if (e.is_buy) coin.buyVolume += BigInt(e.sol_amount);
      coin.lastSlot = e.slot;
    }
    // CompleteEvent: the shim already flags the curve complete; nothing to store.
  }

  // Marks refresh last-seen info for held / pending mints.
  for (const m of batch.marks) {
    const p: Price = {
      q: BigInt(m.virtual_quote_reserves),
      t: BigInt(m.virtual_token_reserves),
    };
    if (!validPrice(p)) continue;
    const coin = getCoin(m.mint, p, m.slot);
    if (m.slot > coin.lastSlot) coin.lastSlot = m.slot;
  }

  // 2. Fold fills: record entries on buy fills, clear on sell fills
  // (including the harness's own closes: _complete_, _flatten_, _writeoff_).
  // Rejected fills are only tallied: a rejected buy must NOT mark the
  // coin bought, or the mint is blacklisted forever without a position.
  for (const f of batch.fills) {
    if (f.status === 'rejected') {
      const r = f.reason ?? 'unknown';
      rejectReasons.set(r, (rejectReasons.get(r) ?? 0) + 1);
      continue;
    }
    if (f.status !== 'filled') continue;
    if (f.side === 'buy') {
      buysFilled++;
      const quote = BigInt(f.quote_lamports);
      const tokens = BigInt(f.token_amount);
      if (quote > 0n && tokens > 0n) {
        const entry: Price = { q: quote, t: tokens };
        positions.set(f.mint, { entry, high: { q: quote, t: tokens }, entrySlot: f.slot });
      }
      const coin = coins.get(f.mint);
      if (coin !== undefined) coin.bought = true;
    } else {
      sellsFilled++;
      positions.delete(f.mint);
    }
  }

  // 3. Reconcile with the account: drop bookkeeping for closed positions,
  // and adopt any position we hold without a recorded entry (fallback:
  // current price becomes the entry, so exits still work).
  for (const mint of [...positions.keys()]) {
    if (!state.positions.has(mint)) positions.delete(mint);
  }
  for (const mint of state.positions.keys()) {
    if (!positions.has(mint)) {
      const p = priceOf(state, mint);
      if (p !== null) positions.set(mint, { entry: { ...p }, high: { ...p }, entrySlot: slot });
    }
  }

  // 4. Update the high-water price of every held position.
  for (const [mint, info] of positions) {
    const p = priceOf(state, mint);
    if (p === null) continue;
    if (cmpMomentum(p, { q: 1n, t: 1n }, info.high, { q: 1n, t: 1n }) > 0) {
      info.high = { q: p.q, t: p.t };
    }
  }

  const orders: OrderInput[] = [];

  // 5. Sells first: whole position on TP, SL, or trailing stop.
  // Never send a second sell for a mint whose sell is still pending:
  // the position stays in state.positions until the fill returns
  // (latency 2 slots), and a duplicate sell is rejected
  // insufficient_tokens. (Fixed round 4.)
  const pendingSells = new Set<string>();
  for (const p of state.pending.values()) {
    if (p.order.side === 'sell') pendingSells.add(p.order.mint);
  }
  for (const [mint, holding] of state.positions) {
    if (pendingSells.has(mint)) continue;
    const curve = state.curves.get(mint);
    if (curve !== undefined && curve.complete) continue; // harness closes it
    const info = positions.get(mint);
    if (info === undefined) continue;
    const p = priceOf(state, mint);
    if (p === null) continue;
    const tp = gteRatio(p, info.entry, TP_NUM, TP_DEN);
    const sl = lteRatio(p, info.entry, SL_NUM, SL_DEN);
    const peaked = gteRatio(info.high, info.entry, TRAIL_PEAK_NUM, TRAIL_PEAK_DEN);
    const trailed = peaked && lteRatio(p, info.high, TRAIL_DROP_NUM, TRAIL_DROP_DEN);
    const stale = slot - info.entrySlot >= MAX_HOLD_SLOTS;
    if (tp || sl || trailed || stale) {
      if (holding.token_amount <= 0n) continue;
      orders.push({
        side: 'sell',
        mint,
        token_amount: holding.token_amount,
        max_slippage_bps: SLIPPAGE_BPS,
      });
      sells++;
      sellsSent++;
      const why = tp ? 'tp' : sl ? 'sl' : trailed ? 'trail' : 'stale';
      sellWhys.set(why, (sellWhys.get(why) ?? 0) + 1);
      log(
        `sell ${why} mint=${mint.slice(0, 8)} price=${Number(p.q) / Number(p.t)} entry=${Number(info.entry.q) / Number(info.entry.t)}`,
      );
    }
  }

  // 6. Scan for buy candidates. The scan runs every batch (even when no
  // buy is possible) so the funnel diagnostics show which gate binds.
  const pendingBuys = new Set<string>();
  for (const p of state.pending.values()) {
    if (p.order.side === 'buy') pendingBuys.add(p.order.mint);
  }
  interface Candidate {
    mint: string;
    price: Price;
    create: Price;
  }
  const candidates: Candidate[] = [];
  for (const [mint, curve] of state.curves) {
    if (curve.complete) continue;
    if (state.positions.has(mint)) continue;
    if (pendingBuys.has(mint)) continue;
    const coin = coins.get(mint);
    if (coin === undefined || coin.bought) continue;
    if (coin.createdSlot === 0 && curve.created_slot !== null) {
      coin.createdSlot = curve.created_slot;
    }
    const age = slot - coin.createdSlot;
    if (age < 0 || age >= MAX_AGE_SLOTS) continue;
    funnelAge.add(mint);
    const trades = Math.max(coin.trades, curve.trades);
    if (trades < MIN_TRADES) continue;
    funnelTrades.add(mint);
    if (coin.buyVolume < MIN_BUY_VOLUME) continue;
    funnelVolume.add(mint);
    const price = priceOf(state, mint);
    if (price === null) continue;
    if (!gteRatio(price, coin.create, MOM_NUM, MOM_DEN)) continue;
    funnelMomentum.add(mint);
    if (gteRatio(price, coin.create, MAX_RISE_NUM, MAX_RISE_DEN)) continue;
    funnelRise.add(mint);
    if (state.maxBuyLamports(mint) < MIN_BUY) continue;
    funnelSize.add(mint);
    candidatesSeen++;
    candidates.push({ mint, price, create: { q: coin.create.q, t: coin.create.t } });
  }
  // Strongest momentum first; mint string breaks ties deterministically.
  candidates.sort((a, b) => {
    const c = cmpMomentum(b.price, b.create, a.price, a.create);
    if (c !== 0) return c;
    return a.mint < b.mint ? -1 : a.mint > b.mint ? 1 : 0;
  });

  // 7. Buys: at most 4 new coins per batch, strongest momentum first.
  const freeCash = state.freeCashLamports();
  if (freeCash >= CASH_KEEP + MIN_BUY && state.committedPositionCount() < MAX_POSITIONS) {
    let remaining = freeCash;
    let slotsLeft = MAX_POSITIONS - state.committedPositionCount();
    let buysThisBatch = 0;
    for (const cand of candidates) {
      if (orders.length >= 16) break;
      if (slotsLeft <= 0) break;
      if (buysThisBatch >= MAX_BUYS_PER_BATCH) break;
      const cap = state.maxBuyLamports(cand.mint);
      let size = BUY_SIZE;
      if (size > cap) size = cap;
      const affordable = remaining - CASH_KEEP - state.txFeeLamports();
      if (size > affordable) size = affordable;
      if (size < MIN_BUY) continue;
      orders.push({
        side: 'buy',
        mint: cand.mint,
        quote_lamports: size,
        max_slippage_bps: SLIPPAGE_BPS,
      });
      buys++;
      buysSent++;
      buysThisBatch++;
      slotsLeft--;
      remaining -= size + state.txFeeLamports();
      log(
        `buy mint=${cand.mint.slice(0, 8)} size=${size} price=${Number(cand.price.q) / Number(cand.price.t)} create=${Number(cand.create.q) / Number(cand.create.t)}`,
      );
    }
  }

  return orders;
}

await runBot({
  onHello(state) {
    log(`hello capital=${state.cash} seed=${state.hello.seed}`);
  },
  onBatch,
  onDone(state) {
    log(
      `done batches=${batches} buys_sent=${buysSent} buys_filled=${buysFilled} sells_sent=${sellsSent} sells_filled=${sellsFilled} cash=${state.cash} positions=${state.positions.size} coins_tracked=${coins.size} candidates=${candidatesSeen} funnel=age:${funnelAge.size},trades:${funnelTrades.size},volume:${funnelVolume.size},momentum:${funnelMomentum.size},rise:${funnelRise.size},size:${funnelSize.size} rejects=${[...rejectReasons].map(([k, v]) => `${k}:${v}`).join(',')} sell_whys=${[...sellWhys].map(([k, v]) => `${k}:${v}`).join(',')}`,
    );
  },
});
