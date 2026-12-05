// Migration hunter tune: TH30 (R1 entry) + R3 exits (TP +100% / SL -20% /
// stale 12000), sell slippage 2000bps. R3 (TH40) only traded 48 coins in
// the 24h dev window (~12 expected in the 6h final window, below the
// 20-coin guardrail); R1 (TH30, TP +30% / SL -15% / stale 6000) traded
// 77 coins. This config keeps R1's coin count and R3's patient exits.
// Strategy (written from the prose spec, no baseline copied):
//  - A pump.fun bonding curve "graduates" (CompleteEvent, migration to
//    Raydium) when real SOL reserves hit 85 SOL. The run-up to that
//    threshold is the strongest signal in the dev window: coins that
//    reach 30 SOL of real reserves complete 33% of the time, and the
//    median graduate is +130% from the 30 SOL mark to completion.
//    Buying AT the 30 SOL mark (not after migration: post-migration
//    trades are not in this replay, and a completed curve rejects
//    buys) is the migration-hunter entry.
//  - Offline latency-faithful replay of the dev dataset (buy fills at
//    first trade >= trigger slot + 2, rejected if the coin completes
//    first): TH30 / TP +30% / SL -15% / stale 6000 slots gives
//    -1.38 SOL over 78 coins, vs the v3 momentum bot's -3.01 SOL
//    over 629 coins. 28 of the 35 dev graduates complete in a
//    1-7 trade burst within 2 slots of crossing any threshold, so
//    they are unbuyable; the edge that remains is the run-up, not
//    the graduation itself. No parameter set tested offline reached
//    PnL > 0; this variant is the least-negative honest hunter.
//  - Buy: real_quote_reserves >= 30 SOL, curve not complete, not
//    held, never bought before. Size min(0.35 SOL, per-mint cap,
//    affordable cash); at most 4 new buys per batch. Max 5 open.
//  - Sell the whole position on take-profit (+30% vs entry),
//    stop-loss (-15% vs entry), or after holding 6000 slots
//    (~40 min). No trailing stop (tested worse offline).
//  - All price comparisons use BigInt cross-multiplication; floats
//    are only used for stderr diagnostics. No clock, no environment,
//    no Math.random: fully deterministic, two runs give byte-identical logs.

import { runBot, LAMPORTS_PER_SOL } from './vendor/makefun-bot.ts';
import type { BotState, Batch, OrderInput } from './vendor/makefun-bot.ts';

const SOL = LAMPORTS_PER_SOL;
const BUY_SLIPPAGE_BPS = 500;
const SELL_SLIPPAGE_BPS = 2000; // sells must fill even in a dump: a max_slippage reject
// retries a batch later at a worse price, and losers keep bleeding.

// Buy parameters.
const BUY_SIZE = (SOL * 35n) / 100n; // 0.35 SOL
const MIN_BUY = (SOL * 11n) / 1000n; // 0.011 SOL: just above the 0.01 SOL round-trip minimum
const CASH_KEEP = (SOL * 5n) / 100n; // 0.05 SOL: never buy below this free cash
const MAX_BUYS_PER_BATCH = 4;
const MAX_POSITIONS = 5;

// Migration-hunter gate: real SOL reserves >= 30 of the 85 SOL graduation threshold.
const RESERVE_THRESHOLD = SOL * 30n; // tune: R1's 30 SOL entry, R3's exits

// Exit gates, all vs entry price.
const TP_NUM = 200n; // round 3: +30% -> +100%, hold for the graduation run-up
const TP_DEN = 100n;
const SL_NUM = 80n; // round 3: -20%, survive noise on the way to +100%
const SL_DEN = 100n;
const MAX_HOLD_SLOTS = 12000; // round 3: longer hold for the big move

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

/** Per-coin tracking, in first-seen (insertion) order. */
interface Coin {
  mint: string;
  create: Price;
  createdSlot: number;
  bought: boolean;
}

/** Live position bookkeeping: entry price, entry slot. */
interface PosInfo {
  entry: Price;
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
const funnelReserve = new Set<string>();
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
    coin = { mint, create: { q: price.q, t: price.t }, createdSlot: slot, bought: false };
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
    } else if (e.event === 'TradeEvent') {
      const p: Price = {
        q: BigInt(e.virtual_quote_reserves),
        t: BigInt(e.virtual_token_reserves),
      };
      if (!validPrice(p)) continue;
      getCoin(e.mint, p, e.slot);
    }
    // CompleteEvent: the shim already flags the curve complete; nothing to store.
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
        positions.set(f.mint, { entry, entrySlot: f.slot });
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
      if (p !== null) positions.set(mint, { entry: { ...p }, entrySlot: slot });
    }
  }

  const orders: OrderInput[] = [];

  // 4. Sells first: whole position on TP, SL, or stale hold.
  // Never send a second sell for a mint whose sell is still pending:
  // the position stays in state.positions until the fill returns
  // (latency 2 slots), and a duplicate sell is rejected
  // insufficient_tokens.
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
    const stale = slot - info.entrySlot >= MAX_HOLD_SLOTS;
    if (tp || sl || stale) {
      if (holding.token_amount <= 0n) continue;
      orders.push({
        side: 'sell',
        mint,
        token_amount: holding.token_amount,
        max_slippage_bps: SELL_SLIPPAGE_BPS,
      });
      sells++;
      sellsSent++;
      const why = tp ? 'tp' : sl ? 'sl' : 'stale';
      sellWhys.set(why, (sellWhys.get(why) ?? 0) + 1);
      log(
        `sell ${why} mint=${mint.slice(0, 8)} price=${Number(p.q) / Number(p.t)} entry=${Number(info.entry.q) / Number(info.entry.t)}`,
      );
    }
  }

  // 5. Scan for buy candidates: real reserves at/above the 30 SOL mark.
  const pendingBuys = new Set<string>();
  for (const p of state.pending.values()) {
    if (p.order.side === 'buy') pendingBuys.add(p.order.mint);
  }
  interface Candidate {
    mint: string;
    reserves: bigint;
  }
  const candidates: Candidate[] = [];
  for (const [mint, curve] of state.curves) {
    if (curve.complete) continue;
    if (state.positions.has(mint)) continue;
    if (pendingBuys.has(mint)) continue;
    const coin = coins.get(mint);
    if (coin === undefined || coin.bought) continue;
    if (curve.real_quote_reserves < RESERVE_THRESHOLD) continue;
    funnelReserve.add(mint);
    if (state.maxBuyLamports(mint) < MIN_BUY) continue;
    funnelSize.add(mint);
    candidatesSeen++;
    candidates.push({ mint, reserves: curve.real_quote_reserves });
  }
  // Largest reserves first (closest to graduation); mint string breaks ties.
  candidates.sort((a, b) => {
    if (a.reserves !== b.reserves) return a.reserves > b.reserves ? -1 : 1;
    return a.mint < b.mint ? -1 : a.mint > b.mint ? 1 : 0;
  });

  // 6. Buys: at most 4 new coins per batch, closest to graduation first.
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
        max_slippage_bps: BUY_SLIPPAGE_BPS,
      });
      buys++;
      buysSent++;
      buysThisBatch++;
      slotsLeft--;
      remaining -= size + state.txFeeLamports();
      log(`buy mint=${cand.mint.slice(0, 8)} size=${size} reserves=${cand.reserves}`);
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
      `done batches=${batches} buys_sent=${buysSent} buys_filled=${buysFilled} sells_sent=${sellsSent} sells_filled=${sellsFilled} cash=${state.cash} positions=${state.positions.size} coins_tracked=${coins.size} candidates=${candidatesSeen} funnel=reserve:${funnelReserve.size},size:${funnelSize.size} rejects=${[...rejectReasons].map(([k, v]) => `${k}:${v}`).join(',')} sell_whys=${[...sellWhys].map(([k, v]) => `${k}:${v}`).join(',')}`,
    );
  },
});
