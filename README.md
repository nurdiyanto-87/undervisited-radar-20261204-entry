# Undervisited Radar — rank the next Roblox breakout

Entry for the make.fun bounty **"Undervisited Radar: Rank the Next Roblox
Breakout"** (competition
`u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4`).

`main.py` reads one snapshot — `{"snapshot_date": ..., "games": [...]}` —
and writes a ranked shortlist of at most 10 eligible games
(`visits < 25,000`) expected to reach 100,000 visits within the next
30 days. It reads `/input/<id>.in` and writes `/output/<id>.out`
(or takes input/output paths as arguments, for local testing).

## How it scores

1. **Per-game forecast.** A ridge model predicts log10 of the visits a
   game will gain over the next 30 days, from:
   - recent level (spike-clipped mean of the last 3 days) and how much of
     the needed daily rate that already covers;
   - sustained growth: log-linear slope over the last 7 nonzero days,
     capped, plus 30-day projections of that growth at three decay rates;
   - spike detection: a one-day peak that fades afterwards is penalised,
     steady ramps are not;
   - staying power: favorites/visits share and average session length,
     interacted with growth and with new-launch status;
   - age, number of nonzero days, launch ramp, and the platform-wide
     drift of the week (median growth across all games).
   The weights were fitted on the kit's 12 public practice snapshots.
2. **Breakout probability.** `P = Phi((pred - log10(100000 - visits)) / 0.4)`.
3. **No-breakout weeks.** When the platform drift is strongly negative on
   both measures (median log-slope ≤ −0.018 and median 7-day ratio ≤ 0.92),
   the answer is the empty list — the only answer that scores.
4. **How many to pick.** The list length `k` maximises the expected
   nDCG-style score, simulating the unknown total number of breakouts
   from the probabilities of all eligible games (exact Poisson-binomial
   distribution for the games outside the top 10, deterministic LCG).
   Shorter lists win in quiet weeks; viral weeks take all 10.

## Results on the public examples (kit checker, bar 0.4)

| case | score | | case | score |
|---|---|---|---|---|
| ex1 | 1.000 | | p07 | 0.650 |
| p01 | 0.469 | | p08 | 0.703 |
| p02 | 0.390 | | p09 | 0.647 |
| p03 | 0.531 | | p10 | 1.000 |
| p04 | 0.509 | | p11 | 1.000 |
| p05 | 0.586 | | p12 | 1.000 |
| p06 | 0.354 | | | |

11 of 13 pass (p02 and p06 are near misses just under the 0.4 bar).
Runtime is ~50–260 ms per case (cap 2 s). Output is deterministic:
same input bytes give same output bytes. Pure Python standard library,
no network, no files read besides the input snapshot.
