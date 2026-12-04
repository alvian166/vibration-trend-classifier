"""Vibration trend classification and onset estimation (make.fun entry).

For every .in file in MAKEFUN_INPUT_DIR (default /input) holding one JSON
object {"timestamps": [...], "values": [...]}, write the matching .out file
in MAKEFUN_OUTPUT_DIR (default /output) holding one JSON object
{"label": <label>, "onset_time": <number|null>}.

Method
------
1.  Split off the low "floor" readings logged while the source is inactive:
    a tight low cluster separated from the operating level by a wide
    multiplicative gap, or, when there is no clean gap, readings below a
    fraction of the series median.  The remaining readings are "active".
2.  Rules A/B: fewer than 15 active readings, or an active span under
    14 days, is insufficient_data regardless of shape.
3.  Look for a confirmed spike: a multi-reading elevation whose later
    readings return most of the way to the earlier baseline
    (spike_recovery).  Confirmation mirrors the brief: at least 6 active
    readings spanning at least 10 days before onset, and at least 7 at or
    after onset spanning at least 14 days.
4.  Otherwise look for a confirmed level shift.  If the post-change
    segment keeps rising through the end it is a sustained_rise (onset
    from a flat-then-linear hinge fit); if it settles it is a step_stable
    (onset at the shift, walked back over a finite ramp).
5.  A clear upward departure only at the very end that cannot be
    confirmed is rule C: insufficient_data, unless it is a lone glitch, a
    restart transient, or a return to an earlier regime (no_change).
    Anything else is no_change.

Everything is deterministic and uses only the standard library.
"""

import json
import math
import os
from statistics import median

CHANGE_LABELS = ("sustained_rise", "step_stable", "spike_recovery")


# ---------------------------------------------------------------- helpers

def _pct(sorted_vals, p):
    n = len(sorted_vals)
    if n == 1:
        return sorted_vals[0]
    k = (n - 1) * p
    f = int(math.floor(k))
    c = min(f + 1, n - 1)
    return sorted_vals[f] + (sorted_vals[c] - sorted_vals[f]) * (k - f)


def _mad_sigma(xs, med=None):
    if med is None:
        med = median(xs)
    return 1.4826 * median([abs(x - med) for x in xs])


def _prefix(xs):
    out = [0.0]
    for x in xs:
        out.append(out[-1] + x)
    return out


def _mean(prefix, a, b):
    return (prefix[b] - prefix[a]) / (b - a)


# ------------------------------------------------------- floor/active split

def active_series(ts, vs):
    """Return (times, values) of the active readings, floor removed."""
    n = len(ts)
    sv = sorted(vs)
    thr = None
    # Candidate A: a wide multiplicative gap with a tight, much lower
    # cluster beneath it (the inactive floor).
    best = None
    for i in range(n - 1):
        frac = (i + 1) / n
        if frac > 0.90:
            break
        if sv[i] <= 0:
            continue
        ratio = sv[i + 1] / sv[i]
        if ratio < 2.0:
            continue
        lower = sv[:i + 1]
        upper = sv[i + 1:]
        tight = _pct(lower, 0.9) / max(_pct(lower, 0.1), 1e-12)
        # A lower cluster holding most of the series is only the floor
        # when it sits far below the operating level; a genuine earlier
        # baseline (a step's first plateau) is never that far below.
        limit = 0.15 if frac <= 0.55 else 0.08
        if tight <= 2.2 and median(lower) <= limit * median(upper):
            if best is None or ratio > best[0]:
                best = (ratio, sv[i], sv[i + 1])
    if best is not None:
        thr = math.sqrt(best[1] * best[2])
    else:
        # Candidate B: no clean gap; drop readings far below the median.
        cand = 0.35 * median(vs)
        below = sum(1 for v in vs if v <= cand)
        if 0 < below <= 0.70 * n:
            thr = cand
    if thr is None:
        return list(ts), list(vs)
    at = [ts[i] for i in range(n) if vs[i] > thr]
    av = [vs[i] for i in range(n) if vs[i] > thr]
    return at, av


# ------------------------------------------------------------- spike search

def find_spike(at, y, yw):
    """Best confirmed spike as (onset_index, ) or None.

    Scans split pairs (start, end) of an elevated run with prefix means on
    winsorised log-values, then verifies the top pairs with medians and
    the brief's confirmation counts and spans.
    """
    na = len(y)
    prefix = _prefix(yw)
    if na <= 600:
        pos = list(range(na))
    else:
        step = na / 600.0
        pos = sorted(set(int(i * step) for i in range(601)))
    cand = []
    for ii in range(len(pos)):
        k1 = pos[ii]
        if k1 < 6:
            continue
        pre_m = _mean(prefix, 0, k1)
        for jj in range(ii + 1, len(pos)):
            k2 = pos[jj]
            if k2 - k1 < 3 or na - k2 < 3:
                continue
            run_m = _mean(prefix, k1, k2)
            post_m = _mean(prefix, k2, na)
            up = run_m - pre_m
            down = run_m - post_m
            if up >= 0.30 and down >= 0.55 * up:
                cand.append((min(up, down), k1, k2))
    cand.sort(reverse=True)
    for _, k1, k2 in cand[:8]:
        pre, run, post = y[:k1], y[k1:k2], y[k2:]
        if len(pre) < 6 or len(run) < 4:
            continue
        if at[k1 - 1] - at[0] < 10:          # pre-onset span
            continue
        if na - k1 < 7 or at[-1] - at[k1] < 14:   # post-onset count/span
            continue
        if at[k2 - 1] - at[k1] < 1.0:        # run must span some time
            continue
        pre_med = median(pre)
        run_med = median(run)
        post_med = median(post)
        up = run_med - pre_med
        # The elevation must clear the local noise, not just a fixed bar:
        # chance bumps in a noisy stretch reach a fixed bar too easily.
        if up < max(0.30, 1.9 * _mad_sigma(pre, pre_med)):
            continue
        if run_med - post_med < max(0.20, 1.5 * _mad_sigma(post, post_med)):
            continue
        if post_med - pre_med > 0.45 * up:   # must recover most of the way
            continue
        # The run must be genuinely elevated throughout, not a crest of
        # the ordinary wobble: most of its readings sit well above the
        # earlier baseline.
        above = sum(1 for v in run if v > pre_med + 0.45 * up)
        if above < 0.70 * len(run):
            continue
        # A short elevation right after a long silence that decays away is
        # a restart transient, not a spike.
        if at[k1] - at[k1 - 1] >= 5 and len(run) <= 5 and at[k2 - 1] - at[k1] <= 2:
            continue
        # The mean-based scan can start the run a few readings into the
        # elevation; walk back over readings that are clearly elevated so
        # the onset sits at the first of them.
        thr_elev = pre_med + 0.45 * up
        while (
            k1 - 1 >= 6
            and y[k1 - 1] > thr_elev
            and at[k1 - 2] - at[0] >= 10
        ):
            k1 -= 1
        return k1
    return None


# -------------------------------------------------------- level-shift search

def level_splits(at, y, yw, sigma0):
    """Median-verified upward level splits, best first: [(z, shift, k)]."""
    na = len(y)
    prefix = _prefix(yw)
    scored = []
    for k in range(6, na - 6):
        shift = _mean(prefix, k, na) - _mean(prefix, 0, k)
        if shift <= 0:
            continue
        se = sigma0 * math.sqrt(1.0 / k + 1.0 / (na - k)) + 1e-9
        scored.append((shift / se, k))
    scored.sort(reverse=True)
    seen = []
    for _, k in scored[:10]:
        for kk in (k - 1, k, k + 1):
            if 6 <= kk <= na - 7 and kk not in seen:
                seen.append(kk)
    out = []
    for k in seen:
        pre, post = y[:k], y[k:]
        pm, qm = median(pre), median(post)
        shift = qm - pm
        if shift <= 0:
            continue
        sp = _mad_sigma(pre, pm)
        sq = _mad_sigma(post, qm)
        se = 1.2533 * math.sqrt(sp * sp / k + sq * sq / (na - k))
        out.append((shift / max(se, 0.01), shift, k))
    out.sort(key=lambda r: (r[0], r[1]), reverse=True)
    return out


def confirmed_level(at, na, k):
    return (
        k >= 6
        and at[k - 1] - at[0] >= 10
        and na - k >= 7
        and at[-1] - at[k] >= 14
    )


# -------------------------------------------------------------- hinge search

def hinge_fit(at, y, yw):
    """Best flat-then-linear fit on winsorised log-values.

    Returns (sse_single_constant, sse_hinge, k_hinge, slope_per_day).
    """
    na = len(y)
    pt = _prefix(at)
    py = _prefix(yw)
    pty = _prefix([a * b for a, b in zip(at, yw)])
    ptt = _prefix([a * a for a in at])
    pyy = _prefix([b * b for b in yw])

    def sse_const(a, b):
        m = _mean(py, a, b)
        return (pyy[b] - pyy[a]) - (b - a) * m * m

    def sse_line(a, b):
        n_ = b - a
        st = pt[b] - pt[a]
        sy = py[b] - py[a]
        sty = pty[b] - pty[a]
        stt = ptt[b] - ptt[a]
        syy = pyy[b] - pyy[a]
        den = n_ * stt - st * st
        if den <= 0:
            return sse_const(a, b), 0.0
        slope = (n_ * sty - st * sy) / den
        inter = (sy - slope * st) / n_
        sse = (
            syy
            - 2 * inter * sy
            - 2 * slope * sty
            + n_ * inter * inter
            + 2 * inter * slope * st
            + slope * slope * stt
        )
        return max(sse, 0.0), slope

    sse0 = sse_const(0, na)
    best = None
    for k in range(6, na - 6):
        s2, slope = sse_line(k, na)
        tot = sse_const(0, k) + s2
        if best is None or tot < best[0]:
            best = (tot, k, slope)
    return sse0, best[0], best[1], best[2]


def sse_two_const(yw):
    """SSE of the best two-constant fit on winsorised log-values."""
    na = len(yw)
    py = _prefix(yw)
    pyy = _prefix([b * b for b in yw])

    def sse_const(a, b):
        m = _mean(py, a, b)
        return (pyy[b] - pyy[a]) - (b - a) * m * m

    best = None
    for k in range(6, na - 6):
        tot = sse_const(0, k) + sse_const(k, na)
        if best is None or tot < best:
            best = tot
    return best


def ols_slope(at, y, a, b):
    """Least-squares slope of y on t over indices [a, b)."""
    n_ = b - a
    if n_ < 2:
        return 0.0
    st = sum(at[a:b])
    sy = sum(y[a:b])
    sty = sum(at[i] * y[i] for i in range(a, b))
    stt = sum(at[i] * at[i] for i in range(a, b))
    den = n_ * stt - st * st
    if den <= 0:
        return 0.0
    return (n_ * sty - st * sy) / den


def slope_tstat(at, y, a, b):
    """(slope, t-statistic) of the least-squares fit over indices [a, b),
    with a MAD-based residual scale so outliers cannot fake a trend."""
    n_ = b - a
    if n_ < 4:
        return 0.0, 0.0
    st = sum(at[a:b])
    sy = sum(y[a:b])
    sty = sum(at[i] * y[i] for i in range(a, b))
    stt = sum(at[i] * at[i] for i in range(a, b))
    den = n_ * stt - st * st
    if den <= 0:
        return 0.0, 0.0
    slope = (n_ * sty - st * sy) / den
    inter = (sy - slope * st) / n_
    resid = [y[i] - (inter + slope * at[i]) for i in range(a, b)]
    med_r = median(resid)
    sigma = 1.4826 * median([abs(r - med_r) for r in resid])
    if sigma <= 1e-9:
        return slope, 0.0
    se = sigma / math.sqrt(sum((at[i] - st / n_) ** 2 for i in range(a, b)))
    if se <= 0:
        return slope, 0.0
    return slope, slope / se


def rise_onset(at, y, head_end):
    """Onset of a sustained rise: the last time the series was still at
    the head's level, just before it departs for good.

    The head of a rise case wobbles between recurring operating levels,
    which pulls a least-squares hinge kink far too early.  The departure
    is instead the final dip of a short rolling median below a band over
    the head median: after a genuine departure the series never comes
    back, while head wobbles always do.
    """
    na = len(y)
    head = y[:head_end] if head_end >= 3 else y[: max(3, na // 4)]
    band = median(head) + 0.15
    last_below = -1
    for i in range(na):
        lo = max(0, i - 1)
        hi = min(na, i + 2)
        if median(y[lo:hi]) < band:
            last_below = i
    if last_below < 0 or last_below >= na - 1:
        return None
    return (at[last_below] + at[last_below + 1]) / 2


# ------------------------------------------------------------------- solver

def solve(ts, vs):
    at, av = active_series(ts, vs)
    na = len(at)
    # Rule A: too few active readings.  Rule B: active span too short.
    if na < 15:
        return "insufficient_data", None
    if at[-1] - at[0] < 14:
        return "insufficient_data", None

    y = [math.log(v) for v in av]
    med_y = median(y)
    yw = [min(max(v, med_y - 3.0), med_y + 3.0) for v in y]

    diffs = [
        y[i + 1] - y[i]
        for i in range(na - 1)
        if at[i + 1] - at[i] <= 3
    ]
    if len(diffs) >= 5:
        sigma0 = 1.4826 * median([abs(d) for d in diffs]) / math.sqrt(2)
    else:
        sigma0 = _mad_sigma(y, med_y)
    sigma0 = max(sigma0, 0.02)

    # 1) A confirmed spike is specific evidence (elevation + recovery),
    #    but a strong level shift that starts no later than the spike
    #    wins: a noisy plateau can throw up a chance bump, while the
    #    shift explains the whole post segment.
    k_spike = find_spike(at, y, yw)

    # 2) Level shift and hinge (rise) evidence.
    splits = level_splits(at, y, yw, sigma0)
    best = None
    for z, shift, k in splits:
        if shift >= 0.13 and z >= 4 and confirmed_level(at, na, k):
            best = (z, shift, k)
            break

    if k_spike is not None:
        # The level path wins only when the shift clearly precedes the
        # spike and the stretch between them already sits at the shifted
        # level: then the "spike" is a bump on the new plateau.  When the
        # two start together, the spike is the change itself.
        level_first = False
        if best is not None and best[1] >= 0.35 and best[2] <= k_spike - 3:
            between = median(y[best[2]:k_spike]) - median(y[: best[2]])
            level_first = between >= 0.6 * best[1]
        if not level_first:
            onset = (at[k_spike - 1] + at[k_spike]) / 2
            return "spike_recovery", onset

    sse0, sse_h, k_h, slope_h = hinge_fit(at, y, yw)
    hinge_ok = (
        6 <= k_h <= na - 7
        and at[k_h - 1] - at[0] >= 10
        and at[-1] - at[k_h] >= 14
    )
    rise_amount = slope_h * (at[-1] - at[k_h]) if hinge_ok else 0.0
    pre_h = median(y[:k_h]) if hinge_ok else 0.0
    end_med = median(y[int(0.8 * na):])

    def rise_result():
        # Onset: the final departure of the series from the head's level.
        # The band crossing lags the true departure by roughly band/slope
        # when the rise starts gently; give back part of that lag.
        head_end = max(10, min(na // 3, k_h + 10))
        onset = rise_onset(at, y, head_end)
        if onset is None:
            onset = (at[k_h - 1] + at[k_h]) / 2
        elif slope_h > 0.005:
            onset = max(onset - min(0.4 * 0.15 / slope_h, 3.0), at[0])
        return "sustained_rise", onset

    if best is not None:
        _, _, k = best
        # A step's plateau is flat; if the post segment's level is still
        # materially higher at its end than at its start, the change is a
        # sustained rise.  Compare time-based quarters of the post
        # segment (reading density varies too much for index quarters),
        # skipping the first stretch, which may hold transition readings.
        post_t = at[k:]
        post = y[k:]
        span = post_t[-1] - post_t[0]
        head = [
            v
            for t, v in zip(post_t, post)
            if post_t[0] + 0.12 * span <= t <= post_t[0] + 0.42 * span
        ]
        if len(head) < 2:
            head = [v for t, v in zip(post_t, post) if t <= post_t[0] + 0.30 * span]
        tail = [v for t, v in zip(post_t, post) if t >= post_t[-1] - 0.25 * span]
        if len(head) >= 2 and len(tail) >= 2:
            post_rise = median(tail) - median(head)
        else:
            post_rise = 0.0
        # Endpoint check on the post segment past its transition
        # readings: catches rises whose middle is too flat for the
        # quarter comparison (e.g. a rise that slows as it climbs).
        skip = max(1, int(0.15 * len(post)))
        core = post[skip:]
        if len(core) >= 6:
            end_rise = median(core[-3:]) - median(core[:3])
        else:
            end_rise = 0.0
        # Trend check past the transition stretch: a plateau has no
        # significant slope, a rise keeps one even when it slows.
        j0 = k
        while j0 < na and at[j0] < post_t[0] + 0.18 * span:
            j0 += 1
        slope_amt = 0.0
        slope_t = 0.0
        if na - j0 >= 6 and at[-1] - at[j0] >= 8:
            s_, t_ = slope_tstat(at, y, j0, na)
            slope_amt = s_ * (at[-1] - at[j0])
            slope_t = t_
        if (
            post_rise >= 0.24
            or (end_rise >= 0.30 and post_rise >= 0.15)
            or (slope_amt >= 0.20 and slope_t >= 2.5 and post_rise >= 0.08)
        ):
            return rise_result()
        if post_rise > 0.10 and sse_h <= 0.88 * sse_two_const(yw):
            # Grey zone: the flat-then-linear model only beats two
            # constants clearly when the series truly keeps rising.
            return rise_result()
        pre_med = median(y[:k])
        post_med = median(y[k:])
        # Walk back over a finite ramp: readings above the shift's lower
        # reaches just before the split belong to the transition.
        mid_level = pre_med + 0.35 * (post_med - pre_med)
        r = k
        steps = 0
        while r - 1 >= 1 and y[r - 1] > mid_level and steps < 12:
            r -= 1
            steps += 1
        onset = (at[r - 1] + at[r]) / 2
        return "step_stable", onset

    if (
        hinge_ok
        and slope_h > 0
        and rise_amount >= 0.32
        and end_med - pre_h >= 0.30
        and sse_h <= 0.80 * sse0
    ):
        # A gradual rise no single level split confirms: the hinge model
        # must clearly beat one constant for the whole series, and the
        # middle of the post-hinge stretch must already be elevated (a
        # lone tail bump does not lift the middle).
        mid = [
            y[i]
            for i in range(k_h, na)
            if at[k_h] + (at[-1] - at[k_h]) / 3 <= at[i] <= at[k_h] + 2 * (at[-1] - at[k_h]) / 3
        ]
        if len(mid) < 2 or median(mid) >= pre_h + 0.15:
            return rise_result()

    # 3) Rule C: a clear upward departure only at the very end that cannot
    #    be confirmed (too few readings after it, or too short a span).
    #    The baseline is the local stretch just before the tail: a change
    #    earlier in the series must not make the tail look like one.
    for m in range(2, 13):
        k = na - m
        if k < 6:
            break
        post = y[k:]
        if m > 6 and at[-1] - at[k] >= 14:
            continue
        window = y[max(0, k - 20):k]
        if len(window) >= 4 and at[k - 1] - at[k - len(window)] < 5:
            continue
        pre_med = median(window)
        post_med = median(post)
        if post_med - pre_med < 0.22:
            continue
        # Lone-glitch tail: one wild reading carries the elevation.
        top = max(post)
        rest = [v for v in post if v != top]
        if rest and median(rest) - pre_med < 0.22:
            continue
        # Return to an earlier high regime is not a new departure.
        early_med = median(y[: max(6, na // 4)])
        if abs(post_med - early_med) <= 0.10 and pre_med < post_med - 0.2:
            return "no_change", None
        # Restart transient: right after a long silence and decaying.
        if at[k] - at[k - 1] >= 5 and post[-1] < post[0] - 0.1:
            return "no_change", None
        return "insufficient_data", None

    return "no_change", None


# ---------------------------------------------------------------------- main

def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
            data = json.loads(fh.readline())
        label, onset = solve(data["timestamps"], data["values"])
        out = {"label": label, "onset_time": onset}
        out_name = name[: -len(".in")] + ".out"
        with open(os.path.join(out_dir, out_name), "w", encoding="utf-8") as fh:
            fh.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
