#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot ({"snapshot_date": ..., "games": [...]}) and writes a
ranked shortlist of at most 10 eligible games (visits < 25,000) that are
expected to reach 100,000 visits within the next 30 days.

How it works (weights fitted on the kit's 12 public practice snapshots):
  1. For every eligible game a small ridge model predicts log10 of the
     visits it will gain over the next 30 days. Its inputs are the game's
     recent level, how fast it has been growing, whether its history looks
     like one fading spike or a steady ramp, its favorites share and
     session length (staying power), its age, and the drift of the whole
     week's platform.
  2. The prediction becomes a breakout probability through a normal CDF
     centred on the gain the game still needs.
  3. When the week's platform drift is clearly negative on both measures,
     the week is treated as a no-breakout week and the answer is the
     empty list -- the only answer that scores there.
  4. Otherwise the list length is chosen to maximise the expected
     nDCG-style score: the unknown total number of breakouts is
     simulated from the probabilities of all eligible games (exact
     Poisson-binomial distribution for the games outside the top 10,
     deterministic LCG draws for the top 10).

Pure standard library. Deterministic: the same input bytes always give
the same output bytes. No network, no randomness beyond a fixed-seed
generator, and no file is read except the input snapshot.
"""

import glob
import json
import math
import os
import statistics
import sys

# --- ridge weights, fitted on the 12 practice snapshots (see fit script) ---
# Target: log10(visits gained in the 30 days after the snapshot).
# Feature order matches game_features() below.
BIAS = 3.4784685050054533
MU = [2.011724741635364, -1.4825151889080477, 0.30848989633530577,
      0.1140646799936564, 0.5232560635044685, 1.341058064516129,
      1.5516363086419542, 0.12731182795698925, 0.8522580645161291,
      0.19653737246538158, 0.08824467780582768, 0.04184203472523578,
      0.16827711075377905, 0.4373770895632144, 0.06589531512922756,
      0.16330752688172043, 0.30522946451582833, 0.42515590805992964,
      0.24625928899330432, 0.039823890281648365, -0.01132550006699971,
      0.5077732516163442, 0.05801432419688136, 0.0014254429795805146,
      0.07096774193548387, 0.8178618627327883, 0.15485903184680155,
      0.29410624601114116]
SD = [0.6371690150280347, 0.6507578696980617, 0.9688342026132187,
      0.23575957528864674, 0.29315632385092383, 0.6651694576430882,
      0.6869423068513257, 0.3333219561013634, 0.2876971381497694,
      0.9809179493209003, 0.7922205793187328, 0.7255345743619441,
      0.5912475003838433, 1.5102284860849458, 0.20405007578216403,
      0.48547454452752337, 0.8180540961654922, 0.5181238092620929,
      0.5465056336502729, 2.2035373357927455, 0.7546985158175513,
      2.32047980133842, 4.641070386980315, 0.11013692499069684,
      0.2567709515113858, 0.13731784809141653, 0.9784191780303882,
      0.3290763836924601]
W = [1.3514624935629946, -0.7796172094676169, 0.43537774943270147,
     0.14509412215449233, 0.026262504975961685, 0.025057807357719338,
     0.0055171542811655915, 0.3411623034237902, 0.13365023344034077,
     -1.1593039920295045, 0.30411175099500004, 0.7236679846145264,
     0.017042320337021893, 0.03598683793646798, 0.021339526013760372,
     0.0670427781308363, -0.2913908153535654, -0.018656540618135268,
     -0.2064613597028017, 0.012231228382104066, 0.0008968806849210021,
     0.05906871706917947, 0.05463388447523631, 0.011805997262390296,
     -0.029917068103656817, 0.013323201231535318, 0.08314783413513883,
     -0.0413913057559301]

SIGMA = 0.4            # spread of the probability mapping
SLOPE_GATE = -0.018    # drift slope at/below this (with the ratio gate) -> empty week
RATIO_GATE = 0.92
NSIM = 4000            # simulations for choosing the list length
TIE_EPS = 0.01         # prefer the shorter list when scores tie this closely


def daily_slope(values):
    """Slope of a log-linear fit of values against 0..n-1 (per day)."""
    n = len(values)
    if n < 2:
        return 0.0
    logs = [math.log(v) for v in values]
    mid = (n - 1) / 2.0
    mean_y = sum(logs) / n
    denom = sum((x - mid) ** 2 for x in range(n))
    if denom == 0:
        return 0.0
    numer = sum((x - mid) * (y - mean_y) for x, y in zip(range(n), logs))
    return numer / denom


def week_drift(games):
    """Median per-game growth across the whole snapshot.

    Returns (median log-slope over each game's last 7 nonzero days,
    median ratio of last-7-days visits to first-7-days visits).
    Viral weeks drift up, quiet weeks drift down, and weeks where
    nothing breaks out drift down hardest.
    """
    slopes = []
    ratios = []
    for g in games:
        days = g["daily_visits"]
        nz = [v for v in days if v > 0]
        if len(nz) >= 7:
            slopes.append(daily_slope(nz[-7:]))
        first_week = sum(days[:7])
        if first_week > 0:
            ratios.append(sum(days[-7:]) / first_week)
    if not slopes:
        return 0.0, 1.0
    return statistics.median(slopes), statistics.median(ratios)


def game_features(g, drift):
    """One feature vector per eligible game, in MU/SD/W order."""
    days = g["daily_visits"]
    n = len(days)
    nz = [v for v in days if v > 0]
    nnz = len(nz)
    med_nz = statistics.median(nz) if nz else 0
    cap = 3 * max(med_nz, 1)
    clipped = [min(v, cap) for v in days]   # spike-clipped series
    last3 = sum(clipped[-3:]) / 3.0
    tail = nz[-7:]                          # last 7 nonzero days
    growth = daily_slope(tail) if len(tail) >= 2 else 0.0
    peak = max(days) if days else 0
    peak_at = days.index(peak) if days else 0
    # A one-day spike that fades: huge peak versus a typical day, and the
    # days after the peak fall far below it. Steady growers score ~0.
    if peak > 0 and peak_at + 1 < len(days):
        after = days[peak_at + 1:]
        post_ratio = (sum(after) / len(after) / peak) if after else 1.0
        spike = math.log10((peak + 1) / (med_nz + 1)) * (1.0 - post_ratio)
    else:
        spike = 0.0
    need = (100000 - g["visits"]) / 30.0    # daily visits needed, on average
    fav = min(g["favorites"] / max(1, g["visits"]), 0.15)
    sess = min(g["avg_session_min"], 25.0)
    age = g["days_since_release"]
    is_new = 1.0 if age <= 4 else 0.0
    # Sustained daily growth rate, capped so one wild week cannot dominate.
    rate = min(0.30, max(-0.05, growth))

    def projected(decay):
        # Project 30 days out: level grows at `rate`, growth decays.
        total = 0.0
        level = last3
        r = rate
        for _ in range(30):
            level *= math.exp(r)
            total += level
            r *= decay
        return total

    level_log = math.log10(last3 + 1)
    return [
        level_log,                                     # log level
        math.log10((last3 + 1) / need),               # log coverage of need
        rate * 10,                                     # sustained growth
        spike,                                         # spike shape
        fav * 10,                                      # favorites share
        sess / 10,                                     # session length
        math.log10(age),                               # log age
        is_new,                                        # fresh launch
        nnz / 14.0,                                    # nonzero days share
        math.log10((projected(0.97) + 1) / need),     # projection, slow decay
        math.log10((projected(0.90) + 1) / need),     # projection, mid decay
        math.log10((projected(0.80) + 1) / need),     # projection, fast decay
        rate * 10 * fav * 10,                         # growth x favorites
        rate * 10 * sess / 10,                        # growth x session
        is_new * fav * 10,                            # new x favorites
        is_new * sess / 10,                           # new x session
        is_new * level_log,                           # new x level
        (1.0 - min(1.0, abs(rate) * 10)) * fav * 10 * sess / 10,  # flat x staying
        spike * level_log,                            # spike x level
        drift * 100,                                  # platform drift
        drift * 100 * is_new,                         # drift x new
        drift * 100 * rate * 10,                      # drift x growth
        drift * 100 * level_log,                      # drift x level
        math.log((tail[-1] + 1) / (tail[0] + 1)) if is_new and len(tail) >= 2 else 0.0,  # launch ramp
        1.0 if (is_new and nnz >= 3) else 0.0,       # new with history
        (sum(days[-3:]) / 3.0) / max(days[-3:]) if days and max(days[-3:]) > 0 else 0.0,  # sustain
        math.log((days[-1] + 1) / (days[-2] + 1)) if n >= 2 else 0.0,  # last-day move
        (statistics.pstdev(tail) / max(1.0, statistics.mean(tail))) if len(tail) >= 2 else 0.0,  # volatility
    ]


def norm_cdf(z):
    """Standard normal CDF."""
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def pick_count(probs, order):
    """List length maximising the expected score.

    The score's denominator depends on the unknown total number of
    breakouts B, so B is simulated: breakouts among the games outside
    the top 10 come from their exact Poisson-binomial distribution
    (dynamic programming), breakouts among the top 10 are drawn per
    simulation. All randomness comes from a fixed-seed LCG, so the
    choice is deterministic.
    """
    top = [probs[i] for i in order[:10]]
    in_top = set(order[:10])
    rest = [p for i, p in enumerate(probs) if i not in in_top]
    # P(B_rest = b), buckets 0..10, bucket 11 means more than 10.
    dist = [1.0] + [0.0] * 11
    for p in rest:
        nxt = [0.0] * 12
        for b in range(12):
            if dist[b] == 0.0:
                continue
            nxt[b if b < 11 else 11] += dist[b] * (1.0 - p)
            nxt[b + 1 if b < 10 else 11] += dist[b] * p
        dist = nxt
    state = 20261204

    def rnd():
        nonlocal state
        state = (1103515245 * state + 12345) % 2147483648
        return state / 2147483648.0

    w = [1.0 / math.log2(i + 2) for i in range(10)]
    denom = [0.0]
    for i in range(10):
        denom.append(denom[-1] + w[i])
    kmax = min(10, len(top))  # cannot pick more games than exist
    expected = [0.0] * 11
    for _ in range(NSIM):
        u = rnd()
        acc = 0.0
        b_rest = 11
        for b in range(12):
            acc += dist[b]
            if u < acc:
                b_rest = b
                break
        hits = [rnd() < p for p in top]
        total = b_rest + sum(hits)
        capped = min(10, total)
        for k in range(kmax + 1):
            if k == 0:
                s = 1.0 if total == 0 else 0.0
            elif total == 0:
                s = 0.0
            else:
                num = sum(w[i] for i in range(k) if hits[i])
                s = num / denom[max(k, capped)]
            expected[k] += s
    expected = [e / NSIM for e in expected]
    best = max(expected[:kmax + 1])
    # Prefer the shorter list when expected scores are nearly tied:
    # extra picks dilute the score when their probabilities are thin.
    for k, e in enumerate(expected[:kmax + 1]):
        if e >= best - TIE_EPS:
            return k
    return int(max(range(kmax + 1), key=lambda k: expected[k]))


def rank(snapshot):
    games = snapshot["games"]
    drift, ratio = week_drift(games)
    if drift <= SLOPE_GATE and ratio <= RATIO_GATE:
        return []  # no-breakout week: only the empty list scores
    eligible = [g for g in games if g["visits"] < 25000]
    if not eligible:
        return []
    probs = []
    for g in eligible:
        f = game_features(g, drift)
        pred = BIAS + sum(
            W[j] * (f[j] - MU[j]) / SD[j] for j in range(len(W))
        )
        need30 = 100000 - g["visits"]
        probs.append(norm_cdf((pred - math.log10(need30)) / SIGMA))
    order = sorted(
        range(len(eligible)),
        key=lambda i: (-probs[i], eligible[i]["id"]),
    )
    k = pick_count(probs, order)
    return [eligible[i]["id"] for i in order[:k]]


def main():
    in_path = None
    out_path = None
    if len(sys.argv) >= 3:
        in_path, out_path = sys.argv[1], sys.argv[2]
    elif len(sys.argv) == 2:
        in_path = sys.argv[1]
    if in_path is None:
        found = sorted(glob.glob("/input/*.in"))
        if found:
            in_path = found[0]
            out_path = os.path.join(
                "/output", os.path.basename(in_path)[:-3] + ".out"
            )
    if in_path is not None:
        with open(in_path, "r", encoding="utf-8") as fh:
            snapshot = json.load(fh)
    else:  # local testing fallback: snapshot on stdin, answer on stdout
        snapshot = json.load(sys.stdin)
    try:
        ranked = rank(snapshot)
    except Exception as exc:  # never crash a case; an empty list still scores
        print("rank failed: %r" % (exc,), file=sys.stderr)
        ranked = []
    text = json.dumps({"ranked": ranked}, separators=(",", ":"))
    if out_path is not None:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
    else:
        sys.stdout.write(text + "\n")


if __name__ == "__main__":
    main()
