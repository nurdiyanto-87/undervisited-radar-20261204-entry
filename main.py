#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot ({"snapshot_date": ..., "games": [...]}) and writes a
ranked shortlist of at most 10 eligible games (visits < 25,000) expected
to reach 100,000 visits within the 30 days after the snapshot.

Approach, fitted on the kit's 12 public practice snapshots:
  * A ridge model predicts log10 of the visits a game gains over the
    next 30 days, from its recent level, its growth rate, whether its
    history looks like a fading one-day spike or a steady ramp, its
    staying power (favorites share, session length), its age, and the
    drift of the whole week's platform.
  * That prediction becomes a breakout probability through a normal CDF
    centred on the gain the game still needs to reach 100,000.
  * When the platform drift is clearly negative on both measures the
    week is treated as a no-breakout week and the answer is the empty
    list, the only answer that scores there.
  * Otherwise the list length is chosen to maximise the expected
    nDCG-style score: the unknown number of breakouts is simulated
    from every eligible game's probability (exact Poisson-binomial
    distribution for the games outside the top 10, fixed-seed draws
    for the top 10).

Pure standard library. Deterministic: the same input bytes always give
the same output bytes. No network, no file read except the snapshot.
"""

import glob
import json
import math
import os
import statistics
import sys

# --- ridge constants, fitted in-session on the 12 practice snapshots ---
# Target: log10(30-day gain + 1). Feature order matches describe_game().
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
      0.29410624601114116, 3.5005397248293715, 0.39641602307069546,
      0.39019969278033795]
SD = [0.6371690150280347, 0.6507578696980617, 0.9688342026132187,
      0.23575957528864674, 0.29315632385092383, 0.6651694576430882,
      0.6869423068513257, 0.3333219561013634, 0.2876971381497694,
      0.9809179493209003, 0.7922205793187328, 0.7255345743619441,
      0.5912475003838433, 1.5102284860849458, 0.20405007578216403,
      0.48547454452752337, 0.8180540961654922, 0.5181238092620929,
      0.5465056336502729, 2.2035373357927455, 0.7546985158175513,
      2.32047980133842, 4.641070386980315, 0.11013692499069684,
      0.2567709515113858, 0.13731784809141653, 0.9784191780303882,
      0.3290763836924601, 0.5710929919093938, 0.349632255119212,
      0.3365850778841562]
W = [0.1750033266558383, 0.16064422281511392, -0.09510026900793239,
     0.17890615596518583, 0.018529855954456147, 0.02164996207573785,
     0.0968238246327594, 0.2952876870860828, 0.301242156952188,
     -0.12088820841728949, 0.1974426273174825, 0.30664463955478627,
     0.021845992906418032, 0.031883719462033895, 0.02388694769439508,
     0.06629200469699213, -0.19637449717775773, -0.008338585102857655,
     -0.24796355392516456, -0.0020471994237050133, 0.004086980892526736,
     0.04590262533381053, 0.06343762130075309, 0.028034398156044926,
     -0.04459553144796649, 0.006987112618534081, 0.09250573205949428,
     -0.0937670576718447, -0.04485472947092302, 0.20016720578072897,
     -0.06522111776994281]

SIGMA = 0.35       # spread of the probability mapping
EMPTY_SLOPE = -0.018  # drift slope at/below this (with the ratio gate) -> empty week
EMPTY_RATIO = 0.92
DRAWS = 4000       # simulations for choosing the list length
CLOSE = 0.01       # prefer the shorter list when scores tie this closely


def loglin_slope(vals):
    """Per-day slope of a log-linear fit of vals against 0..n-1."""
    n = len(vals)
    if n < 2:
        return 0.0
    logs = [math.log(v) for v in vals]
    mid = (n - 1) / 2.0
    mean_y = sum(logs) / n
    den = sum((x - mid) ** 2 for x in range(n))
    if den == 0:
        return 0.0
    num = sum((x - mid) * (y - mean_y) for x, y in zip(range(n), logs))
    return num / den


def platform_drift(games):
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
            slopes.append(loglin_slope(nz[-7:]))
        first_week = sum(days[:7])
        if first_week > 0:
            ratios.append(sum(days[-7:]) / first_week)
    if not slopes:
        return 0.0, 1.0
    return statistics.median(slopes), statistics.median(ratios)


def _grow_out(level0, rate, decay, days=30):
    """Total visits over `days` days, level growing at `rate`, decaying."""
    total = 0.0
    level = level0
    r = rate
    for _ in range(days):
        level *= math.exp(r)
        total += level
        r *= decay
    return total


def describe_game(g, drift):
    """One feature vector per eligible game, in MU/SD/W order."""
    days = g["daily_visits"]
    n = len(days)
    nz = [v for v in days if v > 0]
    nnz = len(nz)
    med = statistics.median(nz) if nz else 0
    cap = 3.0 * max(med, 1)
    clipped = [min(v, cap) for v in days]  # spike-clipped series
    last3 = sum(clipped[-3:]) / 3.0
    tail = nz[-7:]  # last 7 nonzero days
    growth = loglin_slope(tail) if len(tail) >= 2 else 0.0
    rate = min(0.30, max(-0.05, growth))  # sustained daily growth, capped
    peak = max(days) if days else 0
    peak_at = days.index(peak) if days else 0
    # A one-day spike that fades: huge peak versus a typical day, and the
    # days after the peak fall far below it. Steady growers score ~0.
    if peak > 0 and peak_at + 1 < n:
        after = days[peak_at + 1:]
        post = (sum(after) / len(after) / peak) if after else 1.0
        spike = math.log10((peak + 1) / (med + 1)) * (1.0 - post)
    else:
        spike = 0.0
    need = (100000 - g["visits"]) / 30.0  # daily visits needed, on average
    fav = min(g["favorites"] / max(1, g["visits"]), 0.15)
    sess = min(g["avg_session_min"], 25.0)
    age = g["days_since_release"]
    new = 1.0 if age <= 4 else 0.0
    level_log = math.log10(last3 + 1)
    grow10 = rate * 10
    fav10 = fav * 10
    sess10 = sess / 10.0
    drift100 = drift * 100
    ramp = 0.0
    if new and len(tail) >= 2:
        ramp = math.log((tail[-1] + 1) / (tail[0] + 1))
    sustain = 0.0
    if days and max(days[-3:]) > 0:
        sustain = (sum(days[-3:]) / 3.0) / max(days[-3:])
    last_move = 0.0
    if n >= 2:
        last_move = math.log((days[-1] + 1) / (days[-2] + 1))
    vol = 0.0
    if len(tail) >= 2:
        vol = statistics.pstdev(tail) / max(1.0, statistics.mean(tail))
    return [
        level_log,                                    # recent level
        math.log10((last3 + 1) / need),              # coverage of need
        grow10,                                       # sustained growth
        spike,                                        # spike shape
        fav10,                                        # favorites share
        sess10,                                       # session length
        math.log10(age),                              # log age
        new,                                          # fresh launch
        nnz / 14.0,                                   # nonzero days share
        math.log10((_grow_out(last3, rate, 0.97) + 1) / need),  # proj, slow decay
        math.log10((_grow_out(last3, rate, 0.90) + 1) / need),  # proj, mid decay
        math.log10((_grow_out(last3, rate, 0.80) + 1) / need),  # proj, fast decay
        grow10 * fav10,                               # growth x favorites
        grow10 * sess10,                              # growth x session
        new * fav10,                                  # new x favorites
        new * sess10,                                 # new x session
        new * level_log,                              # new x level
        (1.0 - min(1.0, abs(rate) * 10)) * fav10 * sess10,  # flat x staying
        spike * level_log,                            # spike x level
        drift100,                                     # platform drift
        drift100 * new,                               # drift x new
        drift100 * grow10,                            # drift x growth
        drift100 * level_log,                         # drift x level
        ramp,                                         # launch ramp
        1.0 if (new and nnz >= 3) else 0.0,          # new with history
        sustain,                                      # last-3 steadiness
        last_move,                                    # last-day move
        vol,                                          # tail volatility
        math.log10(g["visits"] + 1),                 # overall level
        sum(days[-7:]) / max(1, g["visits"]),        # recent share of visits
        (n - 1 - peak_at) / max(1, n),               # how long ago the peak was
    ]


def gauss_cdf(z):
    """Standard normal CDF."""
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def best_length(probs, order):
    """List length maximising the expected score.

    The score's denominator depends on the unknown total number of
    breakouts B, so B is simulated: breakouts among the games outside
    the top 10 come from their exact Poisson-binomial distribution
    (dynamic programming), breakouts among the top 10 are drawn per
    simulation. All randomness comes from a fixed-seed generator, so
    the choice is deterministic.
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
    state = 987654321

    def rnd():
        nonlocal state
        state = (1664525 * state + 1013904223) % 4294967296
        return state / 4294967296.0

    w = [1.0 / math.log2(i + 2) for i in range(10)]
    prefix = [0.0]
    for i in range(10):
        prefix.append(prefix[-1] + w[i])
    kmax = min(10, len(top))  # cannot pick more games than exist
    expected = [0.0] * 11
    for _ in range(DRAWS):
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
                s = num / prefix[max(k, capped)]
            expected[k] += s
    expected = [e / DRAWS for e in expected]
    best = max(expected[:kmax + 1])
    # Prefer the shorter list when expected scores are nearly tied:
    # extra picks dilute the score when their probabilities are thin.
    for k, e in enumerate(expected[:kmax + 1]):
        if e >= best - CLOSE:
            return k
    return int(max(range(kmax + 1), key=lambda k: expected[k]))


def choose(snapshot):
    games = snapshot["games"]
    drift, ratio = platform_drift(games)
    if drift <= EMPTY_SLOPE and ratio <= EMPTY_RATIO:
        return []  # no-breakout week: only the empty list scores
    eligible = [g for g in games if g["visits"] < 25000]
    if not eligible:
        return []
    probs = []
    for g in eligible:
        f = describe_game(g, drift)
        pred = BIAS + sum(
            W[j] * (f[j] - MU[j]) / SD[j] for j in range(len(W))
        )
        need30 = 100000 - g["visits"]
        probs.append(gauss_cdf((pred - math.log10(need30)) / SIGMA))
    order = sorted(
        range(len(eligible)),
        key=lambda i: (-probs[i], eligible[i]["id"]),
    )
    k = best_length(probs, order)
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
        ranked = choose(snapshot)
    except Exception as exc:  # never crash a case; an empty list still scores
        print("choose failed: %r" % (exc,), file=sys.stderr)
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
