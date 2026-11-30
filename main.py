"""Vibration Trend Classification and Onset Estimation.

Reads one JSON line per .in file in MAKEFUN_INPUT_DIR (default /input):
  {"timestamps": [...], "values": [...]}
and writes one JSON line per matching .out file in MAKEFUN_OUTPUT_DIR:
  {"label": <one of five>, "onset_time": <number or null>}

Pure Python 3.13 standard library, deterministic, no network, no clock.

Method (all in log10 of the amplitudes, where steps are additive):
  1. drop inactive floor readings (a tight low cluster split by a large
     log-gap from the rest);
  2. flag isolated glitches (kept for the active counts/spans, dropped
     from every fit);
  3. rules A/B for insufficient_data;
  4. a global single-changepoint search (constant-before / constant- or
     linear-after) over the whole series, plus a two-changepoint spike
     search; a change counts only when its fitted level shift is clear
     (over 0.06 dex) and the variance gain is large;
  5. rule C for a departure only at the very end with 2-5 readings;
  6. shape: spike if the tail recovered most of the way, else rise if the
     post-onset level still climbs, else a step.
"""
import json
import math
import os
import sys
from bisect import bisect_left, insort

DEBUG = os.environ.get("VIB_DEBUG") == "1"

LEVEL_DEX = 0.06      # a level shift must exceed this to count as a change
GAIN_MULT = 20.0      # variance gain must exceed this many noise units


def dbg(*a):
    if DEBUG:
        print(*a, file=sys.stderr)


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    if n % 2:
        return s[n // 2]
    return 0.5 * (s[n // 2 - 1] + s[n // 2])


def mad_sigma(xs):
    if not xs:
        return 0.0
    m = median(xs)
    return 1.4826 * median([abs(x - m) for x in xs])


def rolling_median(ts, ys, half):
    """Centered rolling median over a time window [t-half, t+half].

    The window is kept sorted, so the median is the middle element(s)
    directly -- no re-sort at every position (that is O(n*w log w)
    and dominates the runtime on dense series)."""
    n = len(ts)
    out = [0.0] * n
    win = []
    lo = 0
    hi = 0
    for i in range(n):
        t = ts[i]
        while hi < n and ts[hi] <= t + half:
            insort(win, ys[hi])
            hi += 1
        while lo < n and ts[lo] < t - half:
            j = bisect_left(win, ys[lo])
            if j < len(win) and win[j] == ys[lo]:
                win.pop(j)
            lo += 1
        m = len(win)
        if m == 0:
            out[i] = ys[i]
        elif m % 2:
            out[i] = win[m // 2]
        else:
            out[i] = 0.5 * (win[m // 2 - 1] + win[m // 2])
    return out


class SegFit:
    """Prefix sums for O(1) constant / linear segment SSE in log space."""

    def __init__(self, t, y):
        n = len(t)
        self.n = n
        self.t = t
        self.y = y
        self.st = [0.0] * (n + 1)
        self.stt = [0.0] * (n + 1)
        self.sy = [0.0] * (n + 1)
        self.syy = [0.0] * (n + 1)
        self.sty = [0.0] * (n + 1)
        for i in range(n):
            self.st[i + 1] = self.st[i] + t[i]
            self.stt[i + 1] = self.stt[i] + t[i] * t[i]
            self.sy[i + 1] = self.sy[i] + y[i]
            self.syy[i + 1] = self.syy[i] + y[i] * y[i]
            self.sty[i + 1] = self.sty[i] + t[i] * y[i]

    def const_sse(self, a, b):
        n = b - a
        if n <= 0:
            return 0.0
        sy = self.sy[b] - self.sy[a]
        syy = self.syy[b] - self.syy[a]
        v = syy - sy * sy / n
        return v if v > 0.0 else 0.0

    def const_level(self, a, b):
        n = b - a
        return (self.sy[b] - self.sy[a]) / n if n > 0 else 0.0

    def lin_fit(self, a, b):
        """(slope, intercept_at_t0, sse) of the least-squares line on [a,b).

        Returns slope 0 and const SSE when the time span is degenerate.
        """
        n = b - a
        if n <= 1:
            return 0.0, self.const_level(a, b), self.const_sse(a, b)
        st = self.st[b] - self.st[a]
        stt = self.stt[b] - self.stt[a]
        sy = self.sy[b] - self.sy[a]
        syy = self.syy[b] - self.syy[a]
        sty = self.sty[b] - self.sty[a]
        den = n * stt - st * st
        if den <= 1e-12:
            return 0.0, sy / n, self.const_sse(a, b)
        slope = (n * sty - st * sy) / den
        icept = (sy - slope * st) / n  # value at t = 0
        sse = syy - icept * sy - slope * sty
        return slope, icept, (sse if sse > 0.0 else 0.0)

    def lin_sse(self, a, b):
        return self.lin_fit(a, b)[2]


def solve(ts, vs):
    n = len(ts)
    if n == 0:
        return "insufficient_data", None
    y = [math.log10(v) if v > 0 else -30.0 for v in vs]

    # ---- 1. floor detection: the largest log-gaps, best first ----
    # Inactive floor readings form a tight low cluster split from the
    # rest by a large log-gap. Try the gaps in descending order: a
    # genuine step also makes a gap, but its low side mixes floor
    # readings with the pre-step baseline, so it is wide, not tight.
    order = sorted(range(n), key=lambda i: y[i])
    ys = [y[i] for i in order]
    gaps = sorted(((ys[k] - ys[k - 1], k) for k in range(3, n - 2)),
                  reverse=True)
    floor = [False] * n
    for gap, k in gaps:
        if gap < 0.15:
            break
        med_lo = median(ys[:k])
        med_hi = median(ys[k:])
        ratio = 10.0 ** (med_lo - med_hi)
        if ratio > 0.35:
            continue
        # the floor cluster itself must be tight
        lo = ys[:k]
        q1 = lo[len(lo) // 4]
        q3 = lo[(3 * len(lo)) // 4]
        if q3 - q1 >= 0.35:
            continue
        t_lo = [ts[i] for i in order[:k]]
        t_hi = [ts[i] for i in order[k:]]
        separated = max(t_lo) < min(t_hi) or max(t_hi) < min(t_lo)
        if (not separated) or ratio <= 0.05:
            for i in order[:k]:
                floor[i] = True
            break
    active = [i for i in range(n) if not floor[i]]
    dbg("floor:", sum(floor), "active:", len(active))

    # ---- 2. glitch flagging on active readings ----
    # A glitch is an isolated reading: it deviates from its neighbours
    # and neither immediate neighbour is near it. A reading that has a
    # neighbour at nearly the same level is part of a sustained
    # elevation (a short spike or a step), not a glitch.
    aglitch = [False] * n
    ay = [y[i] for i in active]
    m = len(active)
    for j in range(m):
        # a reading above its local median that has a neighbour at
        # nearly the same level is part of a sustained elevation (a
        # short spike or a step), not a glitch; a dip is a glitch
        # even when two adjacent readings dip together
        neigh = [ay[k] for k in range(max(0, j - 3), min(m, j + 4)) if k != j]
        if len(neigh) < 4:
            continue
        med = median(neigh)
        if ay[j] > med:
            if j > 0 and abs(ay[j] - ay[j - 1]) <= 0.15:
                continue
            if j + 1 < m and abs(ay[j] - ay[j + 1]) <= 0.15:
                continue
        spread = mad_sigma(neigh)
        if abs(ay[j] - med) > max(0.25, 5.0 * max(spread, 0.02)) and spread < 0.15:
            aglitch[active[j]] = True
    dbg("glitches:", sum(aglitch))

    act_t = [ts[i] for i in active]
    act_y = [y[i] for i in active]  # glitches included: the tail check
    # must still see a rule-C departure, which looks like glitches
    fit_idx = [i for i in active if not aglitch[i]]
    ft = [ts[i] for i in fit_idx]
    fy = [y[i] for i in fit_idx]
    fn = len(fit_idx)

    # ---- 3. rules A and B ----
    if len(active) < 15:
        return "insufficient_data", None
    if act_t[-1] - act_t[0] < 14.0:
        return "insufficient_data", None
    if fn < 8:
        return "insufficient_data", None

    # noise sigma from first differences of fit log values
    diffs = [fy[i + 1] - fy[i] for i in range(fn - 1)]
    sig = max(mad_sigma(diffs) / math.sqrt(2.0), 0.005)
    dbg("sigma:", round(sig, 4))

    # smoothing for onset/shape work (centered rolling median, +-2 days)
    s = rolling_median(ft, fy, 2.0)
    s = rolling_median(ft, s, 2.0)
    sdiffs = [s[i + 1] - s[i] for i in range(fn - 1)]
    sig_s = max(mad_sigma(sdiffs) / math.sqrt(2.0), 0.004)

    seg = SegFit(ft, fy)
    sse0 = seg.const_sse(0, fn)

    # ---- 4. global single-changepoint search ----
    # step model: constant / constant
    best_s = None  # (sse, k, L0, L1)
    best_s_up = None  # best step split with L1 > L0 (spike anchor)
    for k in range(3, fn - 2):
        sse = seg.const_sse(0, k) + seg.const_sse(k, fn)
        L0 = seg.const_level(0, k)
        L1 = seg.const_level(k, fn)
        if best_s is None or sse < best_s[0]:
            best_s = (sse, k, L0, L1)
        if L1 > L0 and (best_s_up is None or sse < best_s_up[0]):
            best_s_up = (sse, k, L0, L1)
    # rise model: constant / linear (positive slope only)
    best_r = None  # (sse, k, L0, slope, icept)
    for k in range(3, fn - 2):
        slope, icept, sse_lin = seg.lin_fit(k, fn)
        if slope <= 0:
            continue
        sse = seg.const_sse(0, k) + sse_lin
        if best_r is None or sse < best_r[0]:
            best_r = (sse, k, seg.const_level(0, k), slope, icept)
    dbg("sse0:", round(sse0, 3),
        "best step:", None if best_s is None else (round(best_s[0], 3), best_s[1],
                                                    round(best_s[2], 3), round(best_s[3], 3)),
        "best rise:", None if best_r is None else (round(best_r[0], 3), best_r[1],
                                                    round(best_r[2], 3), round(best_r[3], 5)))

    gain_needed = GAIN_MULT * sig * sig
    cand = None  # (model, k, L0, tau, extra)
    if best_s is not None:
        # changes are upward only: a step to a higher plateau (a
        # downward "step" is a drift, not a change)
        d = best_s[3] - best_s[2]
        if d > LEVEL_DEX and sse0 - best_s[0] > gain_needed:
            cand = ("step", best_s[1], best_s[2], ft[best_s[1]], best_s[3])
    if best_r is not None:
        # fitted rise from the split to the end
        slope, icept = best_r[3], best_r[4]
        end_level = icept + slope * ft[-1]
        d = end_level - best_r[2]
        if d > LEVEL_DEX and sse0 - best_r[0] > gain_needed:
            if cand is None or best_r[0] < best_s[0]:
                # onset: where the fitted line crosses the pre level
                k = best_r[1]
                L0 = best_r[2]
                # line value at ft[k]
                at_k = icept + slope * ft[k]
                if at_k > L0:
                    tau = ft[k] - (at_k - L0) / slope
                    if k > 0:
                        tau = max(tau, ft[k - 1])
                    tau = min(tau, ft[k])
                else:
                    tau = ft[k]
                cand = ("rise", k, L0, tau, (slope, icept))
    dbg("candidate:", cand if cand is None else (cand[0], cand[1], round(cand[2], 3),
                                                 round(cand[3], 2)))

    # ---- 5. spike search (two changepoints), anchored on the best
    # upward step split. Runs before the candidate check: a spike
    # dilutes the single-changepoint post level, so it may leave no
    # candidate at all, and a spike can also make the rise model win.
    # (The best overall step split can be downward, which is the wrong
    # anchor for an upward spike.) ----
    anchor = best_s_up if best_s_up is not None else best_s
    if anchor is not None:
        L0_sp = cand[2] if cand is not None else anchor[2]
        spike = _spike_search(seg, ft, fy, anchor[1], L0_sp, sig, sse0)
        if spike is not None:
            k1, k2, tau_sp, L1 = spike
            dbg("spike: k1", k1, "k2", k2, "tau", round(tau_sp, 2), "L1", round(L1, 3))
            # confirmation for the spike onset
            pre = [t for t in act_t if t < tau_sp]
            post = [t for t in act_t if t >= tau_sp]
            if len(pre) >= 6 and (len(pre) <= 1 or pre[-1] - pre[0] >= 10.0) and \
                    len(post) >= 7 and (len(post) <= 1 or post[-1] - post[0] >= 14.0):
                return "spike_recovery", round(tau_sp, 4)
            # spike fit found but not confirmed: fall through to the
            # ordinary step/rise decision (the change may be a step
            # whose tail dips, not a spike).

    if cand is None:
        return _tail_check(act_t, act_y, sig)
    model, k, L0, tau, extra = cand

    # ---- onset from the first persistent crossing of 15% of the total
    # change on the smoothed series (the changepoint split of a slow
    # rise lands far too early; the crossing does not). The crossing is
    # kept as a candidate and refined per shape below; the changepoint
    # time is used for the confirmation counts. ----
    post_s = s[k:]
    top3 = median(sorted(post_s, reverse=True)[:3]) if post_s else L0
    last5 = median(s[-5:]) if fn >= 5 else s[-1]
    Lref = max(top3, last5)
    tau_x = _crossing_tau(ft, s, L0, Lref, sig_s)
    dbg("crossing:", tau_x)

    # ---- 6. rule C: departure only at the very end, 2-5 elevated readings ----
    pre = [t for t in act_t if t < tau]
    post = [t for t in act_t if t >= tau]
    if 2 <= len(post) <= 5:
        first_post = post[0]
        if pre:
            mid = 0.5 * (pre[-1] + first_post)
            if act_t[-1] - mid < 7.0:
                return "insufficient_data", None

    # ---- 7. confirmation ----
    if len(pre) < 6 or (len(pre) > 1 and pre[-1] - pre[0] < 10.0) or \
            len(post) < 7 or (len(post) > 1 and post[-1] - post[0] < 14.0):
        # a change that fails confirmation may still be a rule-C tail
        # departure (2-5 elevated readings at the very end)
        if _tail_check(act_t, act_y, sig)[0] == "insufficient_data":
            return "insufficient_data", None
        return "no_change", None

    # ---- 8. rise vs step: is the level still climbing between the
    # first third and the last third of the post-onset span, and
    # between the middle third and the last third? A step has reached
    # its plateau by the first third (its ramp is over), so the
    # medians agree; a rise keeps climbing from the start. The middle
    # group is taken from readings already at the plateau level when
    # there are enough of them, so a long ramp does not fake a rise.
    # (A wandering baseline can lift the middle-vs-last climb while
    # the first-vs-last climb stays flat, so both are required.) ----
    t_post0 = ft[k]
    t_post1 = ft[-1]
    span = t_post1 - t_post0
    if span <= 0:
        return "step_stable", round(tau, 4)
    last_grp = [s[i] for i in range(k, fn)
                if ft[i] >= t_post1 - span / 3.0]
    first_grp = [s[i] for i in range(k, fn)
                 if ft[i] < t_post0 + span / 3.0]
    mid_all = [s[i] for i in range(k, fn)
               if t_post0 + span / 3.0 <= ft[i] < t_post0 + 2.0 * span / 3.0]
    L_last = median(last_grp) if last_grp else s[-1]
    L_first = median(first_grp) if first_grp else L_last
    mid_plateau = [v for v in mid_all if abs(v - L_last) <= 0.05]
    mid_grp = mid_plateau if len(mid_plateau) >= 3 else mid_all
    L_mid = median(mid_grp) if mid_grp else L_last
    se = sig * math.sqrt(1.0 / max(1, len(mid_grp)) +
                         1.0 / max(1, len(last_grp)))
    climb_mid = L_last - L_mid
    climb_first = L_last - L_first
    dbg("rise-vs-step: L_first", round(L_first, 3), "L_mid", round(L_mid, 3),
        "L_last", round(L_last, 3), "climb_first", round(climb_first, 3),
        "climb_mid", round(climb_mid, 3), "need", round(max(LEVEL_DEX, 2.0 * se), 3))
    # a decelerating rise flattens early, so the thirds can agree while
    # the level still climbs: also test the slope of the last half of
    # the post span (a step's plateau is flat there)
    half0 = t_post0 + span / 2.0
    jh = [i for i in range(k, fn) if ft[i] >= half0]
    last_half_rise = 0.0
    last_half_sig = 0.0
    if len(jh) >= 5:
        sl, ic, _ = seg.lin_fit(jh[0], fn)
        last_half_rise = sl * (ft[-1] - ft[jh[0]])
        # standard error of the slope
        tt = [ft[i] for i in jh]
        tm = sum(tt) / len(tt)
        sxx = sum((x - tm) ** 2 for x in tt)
        if sxx > 0:
            last_half_sig = sig / math.sqrt(sxx) * (ft[-1] - ft[jh[0]])
    dbg("rise-vs-step: last-half rise", round(last_half_rise, 3),
        "1.5se", round(1.5 * last_half_sig, 3))
    if (climb_first > max(LEVEL_DEX, 2.0 * se) and
            climb_mid > max(LEVEL_DEX, 2.0 * se)) or \
            (last_half_rise > 0.08 and
             last_half_rise > 1.5 * last_half_sig):
        # sustained rise: refine the onset by extrapolating the clear
        # rise back to the local pre level (the level just before it,
        # which a global pre median understates when operating levels
        # or cycles are present).
        tau = _rise_refine(ft, fy, tau_x if tau_x is not None else tau, L0, s)
        return "sustained_rise", round(tau, 4)
    # step: the step model itself must show a clear upward level
    # change, otherwise this is a wandering baseline, not a change
    if best_s is None or best_s[3] - best_s[2] <= LEVEL_DEX:
        return "no_change", None
    # step onset: the last time the smoothed series is still at the
    # pre level before the changepoint (the transition's start)
    tau = _step_onset(ft, fy, k, best_s[2], best_s[3], sig)
    return "step_stable", round(tau, 4)


def _rise_refine(ft, fy, tau0, L0, s=None):
    """Extrapolate the clear rise back to the pre level.

    tau0 is a conservative (late) estimate of the onset. The rise line
    is fit on the raw values at/after it (the smoothed series' rolling
    median makes flat plateaus that flatten the slope); the crossing
    with the pre level is the onset. Two passes: first with the
    candidate's global pre level L0, then with the local pre level
    (median of the smoothed values just before the first estimate),
    because the pre level just before the onset can differ from the
    global median when operating levels or cycles are present. Falls
    back to tau0 when a fit is degenerate.
    """
    span = ft[-1] - tau0
    w = min(15.0, span / 3.0)
    post = [(ft[i], fy[i]) for i in range(len(ft))
            if tau0 <= ft[i] <= tau0 + w]
    if len(post) < 5:
        post = [(ft[i], fy[i]) for i in range(len(ft)) if ft[i] >= tau0]
    if len(post) < 5:
        return tau0
    n = len(post)
    st = sum(t for t, _ in post)
    sy = sum(v for _, v in post)
    stt = sum(t * t for t, _ in post)
    sty = sum(t * v for t, v in post)
    den = n * stt - st * st
    if den <= 1e-12:
        return tau0
    slope = (n * sty - st * sy) / den
    if slope <= 0:
        return tau0
    icept = (sy - slope * st) / n  # line value at t = 0

    def extrap(level):
        tau1 = (level - icept) / slope
        if tau0 - 20.0 <= tau1 <= tau0:
            return tau1
        return None

    tau1 = extrap(L0)
    dbg("rise_refine: tau0", round(tau0, 2), "L0", round(L0, 3),
        "slope", round(slope, 5), "line@tau0", round(icept + slope * tau0, 3),
        "tau1", None if tau1 is None else round(tau1, 2), "npost", n)
    if tau1 is None:
        return tau0
    if s is not None:
        pre = [s[i] for i in range(len(ft)) if tau1 - 10.0 <= ft[i] < tau1]
        if len(pre) >= 3:
            L0l = median(pre)
            tau2 = extrap(L0l)
            dbg("rise_refine: L0l", round(L0l, 3),
                "tau2", None if tau2 is None else round(tau2, 2))
            if tau2 is not None:
                return tau2
    return tau1


def _crossing_tau(ft, s, L0, Lref, sig_s):
    """First persistent crossing of L0 + 15% of the total change on the
    smoothed series (linear interpolation between the bracketing
    readings). Persistent means the median of the next 10 days stays
    above the threshold, so a brief transient does not count. None
    when the series never crosses it."""
    total = Lref - L0
    if total <= 0:
        return None
    thr = L0 + max(0.15 * total, 2.5 * sig_s)
    n = len(ft)
    for i in range(n):
        if s[i] > thr:
            fwd = [s[j] for j in range(i, n) if ft[j] <= ft[i] + 10.0]
            if len(fwd) >= 3 and median(fwd) > thr:
                if i > 0 and s[i - 1] <= thr:
                    frac = (thr - s[i - 1]) / (s[i] - s[i - 1])
                    return ft[i - 1] + frac * (ft[i] - ft[i - 1])
                return ft[i]
    return None


def _step_onset(ft, fy, k, L0, L1, sig):
    """Last time at or before the changepoint where the (raw) series is
    still at the pre level: the transition's start. Uses raw values,
    not the smoothed series, because the smoother's look-ahead smears
    the transition backwards by days. Works for an abrupt step (last
    pre reading) and a ramp (ramp's start). When the next reading is
    far away (a step across an inactive period), the onset lies in
    the gap and the gap's midpoint is the best estimate."""
    if L1 <= L0:
        return ft[k]
    d = L1 - L0
    thr = L0 + max(0.25 * d, 2.0 * sig)
    t_pre = None
    i_pre = None
    for i in range(k + 1):
        if fy[i] <= thr:
            t_pre = ft[i]
            i_pre = i
    if t_pre is None:
        return ft[k]
    if i_pre is not None and i_pre + 1 < len(ft):
        gap = ft[i_pre + 1] - t_pre
        if gap > 5.0:
            return 0.5 * (t_pre + ft[i_pre + 1])
    return t_pre


def _spike_search(seg, ft, fy, k1, L0, sig, sse0):
    """Two-changepoint spike fit with the first changepoint near k1.

    Returns (k1, k2, tau, middle_level) or None. The middle segment must
    be clearly elevated and the last segment back near the pre level.
    """
    fn = seg.n
    # O(n): search k2 with k1 fixed, then refine k1 once with k2 fixed.
    base = seg.const_sse(0, k1)
    best = None
    for kk2 in range(k1 + 3, fn - 2):
        sse = base + seg.const_sse(k1, kk2) + seg.const_sse(kk2, fn)
        if best is None or sse < best[0]:
            best = (sse, kk2)
    if best is None:
        return None
    kk2 = best[1]
    best1 = None
    for kk1 in range(max(3, k1 - 25), min(kk2 - 2, k1 + 26)):
        sse = seg.const_sse(0, kk1) + seg.const_sse(kk1, kk2) + \
            seg.const_sse(kk2, fn)
        if best1 is None or sse < best1[0]:
            best1 = (sse, kk1)
    if best1 is None:
        return None
    sse_p, kk1 = best1
    sse_s = seg.const_sse(0, k1) + seg.const_sse(k1, fn)
    mid = seg.const_level(kk1, kk2)
    last = seg.const_level(kk2, fn)
    pre = seg.const_level(0, kk1)
    gain = sse_s - sse_p
    dbg("spike fit: sse_p", round(sse_p, 3), "sse_s", round(sse_s, 3),
        "gain", round(gain, 3), "mid", round(mid, 3), "last", round(last, 3),
        "pre", round(pre, 3), "need", round(GAIN_MULT * sig * sig, 4))
    if mid - pre > LEVEL_DEX and (mid - last) > LEVEL_DEX and \
            gain > GAIN_MULT * sig * sig:
        # elevated phase must be multi-reading and multi-day
        if kk2 - kk1 >= 3 and ft[kk2 - 1] - ft[kk1] >= 2.0:
            # the recovery tail must be substantial and back near the
            # pre level (a step whose last readings dip does not count)
            if fn - kk2 >= 5 and ft[-1] - ft[kk2] >= 5.0 and \
                    (last - pre) < 0.5 * (mid - pre):
                return kk1, kk2, ft[kk1], mid
    return None


def _tail_check(act_t, act_y, sig):
    """No changepoint found (or confirmation failed): look for a rule-C
    tail departure.

    A clear upward departure only at the very end, 2-5 elevated readings.
    The elevated readings form the last elevated block; a few baseline
    readings may follow them. Uses the active values (glitches included:
    a tail departure looks like glitches to the flagger) and the early
    level as the baseline.
    """
    n = len(act_t)
    if n < 8:
        return "no_change", None
    early = [act_y[i] for i in range(n) if act_t[i] <= act_t[0] + 10.0]
    if len(early) < 3:
        early = act_y[:6]
    L0 = median(early)
    delta = max(0.05, 3.0 * sig)
    elev = [i for i in range(n) if act_y[i] > L0 + delta]
    if not elev:
        return "no_change", None
    # the last elevated block (contiguous run ending at the last
    # elevated reading)
    block = [elev[-1]]
    j = elev[-1] - 1
    while j >= 0 and act_y[j] > L0 + delta:
        block.append(j)
        j -= 1
    block.reverse()
    if 2 <= len(block) <= 5:
        first = block[0]
        pre = [t for t in act_t if t < act_t[first]]
        if pre:
            mid = 0.5 * (pre[-1] + act_t[first])
            if act_t[-1] - mid < 7.0:
                # no earlier elevated block of >=2 (the departure is
                # only at the end; isolated earlier highs are glitches)
                earlier = [i for i in elev if i < first]
                run = 1
                earlier_block = False
                for a, b in zip(earlier, earlier[1:]):
                    if b == a + 1:
                        run += 1
                        if run >= 2:
                            earlier_block = True
                    else:
                        run = 1
                if not earlier_block:
                    tail_med = median([act_y[i] for i in block])
                    if abs(tail_med - L0) > max(0.05, 2.0 * sig):
                        return "insufficient_data", None
    return "no_change", None


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(fn for fn in os.listdir(in_dir) if fn.endswith(".in"))
    for name in names:
        stem = name[:-3]
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as f:
            data = json.loads(f.read())
        ts = [float(t) for t in data["timestamps"]]
        vs = [float(v) for v in data["values"]]
        label, onset = solve(ts, vs)
        out = {"label": label, "onset_time": onset}
        with open(os.path.join(out_dir, stem + ".out"), "w", encoding="utf-8") as f:
            f.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
