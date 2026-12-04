#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot ({"snapshot_date": ..., "games": [...]}) and writes a
ranked shortlist of at most 10 eligible games (visits < 25,000) expected to
reach 100,000 visits within the next 30 days.

Method (fitted on the kit's 12 public practice snapshots):
  1. Per game, a ridge model predicts log10 of the visits it will gain over
     the next 30 days, from its recent level, its sustained growth rate, how
     spike-like its history is, its favorites share, session length, age,
     and the platform-wide drift of the week.
  2. That prediction turns into a breakout probability
     P = Phi((pred - log10(100000 - visits)) / 0.4).
  3. A week whose platform drift is strongly negative on both measures is a
     no-breakout week: the only scoring answer is the empty list.
  4. Otherwise the number of picks k is chosen to maximise the expected
     nDCG-style score, simulating the unknown breakout count from the
     probabilities of all eligible games (deterministic LCG, fixed seed).

Pure standard library. Deterministic: same input bytes give same output
bytes. No network, no randomness, no reads outside the input file.
"""

import glob
import json
import math
import os
import statistics
import sys

# --- fitted weights (ridge, lambda=1, fitted on the 12 practice snapshots) ---
# Target: log10(visits gained in the 30 days after the snapshot).
# Feature order is the order of `features()` below.
BIAS = 3.4784685050054533
MU = [2.011724741635361, -1.4825151889080468, 0.30848989633530527,
      0.11406467999365644, 0.523256063504469, 1.3410580645161283,
      1.551636308641951, 0.12731182795698925, 0.8522580645161282,
      0.19653737246538133, 0.08824467780582756, 0.04184203472523585,
      0.16827711075377885, 0.4373770895632143, 0.06589531512922761,
      0.16330752688172043, 0.30522946451582816, 0.42515590805992937,
      0.24625928899330407, 0.03982389028165439, -0.011325500066999878,
      0.5077732516163483, 0.058014324196877146, 0.001425442979580513,
      0.07096774193548387, 0.8178618627327896, 0.1548590318468017,
      0.294106246011141]
SD = [0.637169016028035, 0.650757870698061, 0.9688342036132206,
      0.23575957628864666, 0.2931563248509238, 0.6651694586430896,
      0.6869423078513243, 0.33332195710135826, 0.2876971391497669,
      0.9809179503209006, 0.7922205803187324, 0.7255345753619435,
      0.5912475013838434, 1.5102284870849467, 0.2040500767821657,
      0.48547454552751634, 0.8180540971654794, 0.518123810262092,
      0.5465056346502718, 2.2035373367927433, 0.7546985168175498,
      2.320479802338417, 4.641070387980315, 0.11013692599069838,
      0.25677095251138715, 0.13731784909141653, 0.9784191790303878,
      0.3290763846924599]
W = [1.0438098568613208, -0.2870689045536594, 0.40784635101602795,
     0.1637803424802, 0.025645253796435338, 0.025183528659886902,
     -0.004904433066863313, 0.32306346654124235, 0.1325121211797572,
     -0.8894091341382426, 0.16830141749134692, 0.44084814286095375,
     0.01778386282746369, 0.03493044562467839, 0.021925225676128625,
     0.06648431063577405, -0.2801259006458082, -0.018171084416898818,
     -0.22391991038228704, 0.012017417014275573, 0.000355944360163939,
     0.05743091901142656, 0.056208801330769206, 0.009344624809823232,
     -0.026349836406000922, 0.012953249473233862, 0.08485179860106493,
     -0.0534460507653313]

SIGMA = 0.4          # spread of the breakout-probability mapping
DRIFT_SLOPE_GATE = -0.018   # below this (with the ratio gate) -> no-breakout week
DRIFT_RATIO_GATE = 0.92
NSIM = 4000         # simulations for the pick-count choice
EPS_TIE = 0.01      # prefer the smaller k when expected scores tie this closely


def log_slope(values):
    """Slope of a log-linear fit of values against 0..n-1 (per day)."""
    n = len(values)
    if n < 2:
        return 0.0
    ys = [math.log(v) for v in values]
    mx = (n - 1) / 2.0
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in range(n))
    if den == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(range(n), ys)) / den


def platform_drift(games):
    """Median per-game growth across the whole snapshot.

    Returns (median log-slope over each game's last 7 nonzero days,
    median ratio of last-7-days visits to first-7-days visits).
    Viral weeks drift up, quiet weeks drift down, no-breakout weeks
    drift down hardest.
    """
    slopes = []
    ratios = []
    for g in games:
        d = g["daily_visits"]
        nz = [v for v in d if v > 0]
        if len(nz) >= 7:
            slopes.append(log_slope(nz[-7:]))
        if sum(d[:7]) > 0:
            ratios.append(sum(d[-7:]) / max(1, sum(d[:7])))
    if not slopes:
        return 0.0, 1.0
    return statistics.median(slopes), statistics.median(ratios)


def features(g, drift):
    """One feature vector per eligible game, in MU/SD/W order."""
    d = g["daily_visits"]
    n = len(d)
    nz = [v for v in d if v > 0]
    nnz = len(nz)
    med_nz = statistics.median(nz) if nz else 0
    cap = 3 * max(med_nz, 1)
    dc = [min(v, cap) for v in d]          # spike-clipped series
    last3c = sum(dc[-3:]) / 3.0
    tail = nz[-7:]                          # last 7 nonzero days
    slope = log_slope(tail) if len(tail) >= 2 else 0.0
    mx = max(d) if d else 0
    imax = d.index(mx) if d else 0
    # A one-day spike that fades: huge max vs the typical day, and the
    # days after the max fall far below it. Steady growers score ~0.
    if mx > 0 and imax + 1 < len(d):
        post = d[imax + 1:]
        post_ratio = (sum(post) / len(post) / mx) if post else 1.0
        spike = math.log10((mx + 1) / (med_nz + 1)) * (1.0 - post_ratio)
    else:
        spike = 0.0
    need = (100000 - g["visits"]) / 30.0    # daily visits needed, on average
    favr = min(g["favorites"] / max(1, g["visits"]), 0.15)
    sess = min(g["avg_session_min"], 25.0)
    days = g["days_since_release"]
    new = 1.0 if days <= 4 else 0.0
    s_c = min(0.30, max(-0.05, slope))       # sustained daily growth rate

    def proj(decay):
        # Project 30 days: level grows at s_c, growth itself decays.
        tot = 0.0
        v = last3c
        r = s_c
        for _ in range(30):
            v *= math.exp(r)
            tot += v
            r *= decay
        return tot

    ll = math.log10(last3c + 1)
    return [
        ll,                                            # log_level
        math.log10((last3c + 1) / need),              # log_cov
        s_c * 10,                                      # slope
        spike,                                         # spike
        favr * 10,                                     # favr
        sess / 10,                                     # sess
        math.log10(days),                              # log_days
        new,                                           # new
        nnz / 14.0,                                    # nnz
        math.log10((proj(0.97) + 1) / need),          # proj97
        math.log10((proj(0.90) + 1) / need),          # proj90
        math.log10((proj(0.80) + 1) / need),          # proj80
        s_c * 10 * favr * 10,                         # slope_x_favr
        s_c * 10 * sess / 10,                         # slope_x_sess
        new * favr * 10,                              # new_x_favr
        new * sess / 10,                              # new_x_sess
        new * ll,                                     # new_x_level
        (1.0 - min(1.0, abs(s_c) * 10)) * favr * 10 * sess / 10,  # flat_x_stay
        spike * ll,                                   # spike_x_level
        drift * 100,                                  # drift
        drift * 100 * new,                            # drift_x_new
        drift * 100 * s_c * 10,                       # drift_x_slope
        drift * 100 * ll,                             # drift_x_level
        math.log((tail[-1] + 1) / (tail[0] + 1)) if new and len(tail) >= 2 else 0.0,  # launch_ramp
        1.0 if (new and nnz >= 3) else 0.0,          # new_nnz3
        (sum(d[-3:]) / 3.0) / max(d[-3:]) if d and max(d[-3:]) > 0 else 0.0,  # sustain
        math.log((d[-1] + 1) / (d[-2] + 1)) if n >= 2 else 0.0,  # last_drop
        (statistics.pstdev(tail) / max(1.0, statistics.mean(tail))) if len(tail) >= 2 else 0.0,  # vol
    ]


def phi(z):
    """Standard normal CDF."""
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def choose_k(probs, order):
    """Pick the list length maximising expected score.

    The score's denominator depends on the unknown total number of
    breakouts B, so B is simulated: breakouts among the games outside
    the top 10 come from their exact Poisson-binomial distribution
    (dynamic programming), breakouts among the top 10 are drawn per
    simulation. All randomness comes from a fixed-seed LCG, so the
    choice is deterministic.
    """
    top = [probs[i] for i in order[:10]]
    top_set = set(order[:10])
    rest = [p for i, p in enumerate(probs) if i not in top_set]
    # P(B_rest = b), buckets 0..10, bucket 11 = more than 10.
    dist = [1.0] + [0.0] * 11
    for p in rest:
        nd = [0.0] * 12
        for b in range(12):
            if dist[b] == 0.0:
                continue
            nd[b if b < 11 else 11] += dist[b] * (1.0 - p)
            nd[b + 1 if b < 10 else 11] += dist[b] * p
        dist = nd
    state = 20261204

    def rnd():
        nonlocal state
        state = (1103515245 * state + 12345) % 2147483648
        return state / 2147483648.0

    w = [1.0 / math.log2(i + 2) for i in range(10)]
    den = [0.0]
    for i in range(10):
        den.append(den[-1] + w[i])
    kmax = min(10, len(top))  # cannot pick more games than exist
    exp = [0.0] * 11
    for _ in range(NSIM):
        u = rnd()
        c = 0.0
        brest = 11
        for b in range(12):
            c += dist[b]
            if u < c:
                brest = b
                break
        correct = [rnd() < p for p in top]
        total = brest + sum(correct)
        bc = min(10, total)
        for k in range(kmax + 1):
            if k == 0:
                s = 1.0 if total == 0 else 0.0
            elif total == 0:
                s = 0.0
            else:
                num = sum(w[i] for i in range(k) if correct[i])
                s = num / den[max(k, bc)]
            exp[k] += s
    exp = [e / NSIM for e in exp]
    best = max(exp[:kmax + 1])
    # Prefer the shorter list when expected scores are nearly tied:
    # extra picks dilute the score if the extra probabilities are thin.
    for k, e in enumerate(exp[:kmax + 1]):
        if e >= best - EPS_TIE:
            return k
    return int(max(range(kmax + 1), key=lambda k: exp[k]))


def rank(snapshot):
    games = snapshot["games"]
    drift, dratio = platform_drift(games)
    if drift <= DRIFT_SLOPE_GATE and dratio <= DRIFT_RATIO_GATE:
        return []  # no-breakout week: only the empty list scores
    eligible = [g for g in games if g["visits"] < 25000]
    if not eligible:
        return []
    probs = []
    for g in eligible:
        f = features(g, drift)
        pred = BIAS + sum(
            W[j] * (f[j] - MU[j]) / SD[j] for j in range(len(W))
        )
        need30 = 100000 - g["visits"]
        probs.append(phi((pred - math.log10(need30)) / SIGMA))
    order = sorted(range(len(eligible)), key=lambda i: (-probs[i], eligible[i]["id"]))
    k = choose_k(probs, order)
    return [eligible[i]["id"] for i in order[:k]]


def main():
    in_path = None
    out_path = None
    if len(sys.argv) >= 3:
        in_path, out_path = sys.argv[1], sys.argv[2]
    elif len(sys.argv) == 2:
        in_path = sys.argv[1]
    if in_path is None:
        ins = sorted(glob.glob("/input/*.in"))
        if ins:
            in_path = ins[0]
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
