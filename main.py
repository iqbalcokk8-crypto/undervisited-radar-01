"""Undervisited Radar -- rank the next Roblox breakout.

For one snapshot this program guesses which small games (under 25,000
total visits) will reach 100,000 visits inside the next 30 days, and
writes the likeliest ones, best first, to the answer file.

How it decides
---------------
Every eligible game gets 45 numbers describing its recent history:

* how fast its daily visits are climbing -- the least-squares slope of
  log daily visits over the whole 14 days, over the last 7 days, over
  the first 7 days, and over the last 3 days. A game that climbs
  steadily (roughly 0.1-0.25 a day in log terms) is the kind that
  usually keeps climbing; a game carried by one freak day has a flat
  14-day slope and a last day far above its own average.
* how big it already is -- log of the last day, the last-3 and last-7
  day averages, and of total visits so far.
* what happens if the climb continues -- the visits the next 30 days
  would add under exponential growth at the fitted rate, and how many
  days until 100,000 at that rate.
* whether players stick -- favorites divided by visits, and the
  average session length. This matters most for brand-new launches
  with one or two days of history, where there is no slope to read
  yet: a launch people favourite and play long is far more likely to
  keep its first-day crowd than one they bounce off.
* the shape of the spike -- the biggest day against the average, the
  biggest day's share of the last week, how long ago the peak was,
  whether the peak is the last day, and the last day against the peak.
* the week itself -- the platform's overall drift (log-slope of all
  games' daily totals, and of the established games alone), the median
  slope of eligible games, and the share of eligible games growing
  fast. In a viral week everything drifts up, in a quiet week it is
  flat, and in a week where nothing breaks out the big games drift
  down; the same game is worth far less in a weak week.

Those 45 numbers feed a small gradient-boosted ensemble: 80 trees of
depth 2, fitted offline on the 12 public practice snapshots, stored
as data in weights.json beside this file. The program only walks the
trees and turns the raw score into a probability.

Which games make the list
--------------------------
Eligible games are ranked by probability, best first. Only games with
probability at least 0.30 are kept, at most 10 of them. If none reach
0.30 the answer is an empty list -- that is exactly the right answer
for a week where nothing breaks out, and the threshold keeps quiet
weeks (where only 2-4 games break out) to short lists, because extra
names dilute the score, while viral weeks still fill up to 10.

The program is deterministic, uses only the standard library, needs
no network, and reads one file and writes one file: it reads the
snapshot from /input/<id>.in and writes {"ranked": [...]} to
/output/<id>.out (input and output paths can also be given as
arguments, which is how local testing drives it).
"""

import glob
import json
import math
import os
import sys

# A pick must be at least this likely to break out, and the list is
# capped at this many names.
PICK_PROB = 0.30
MAX_NAMES = 10
TARGET_VISITS = 100000
ELIGIBLE_BELOW = 25000

# The 45 features, in the exact order the fitted trees expect them.
FEATURE_ORDER = [
    "log_last", "log_r3", "log_r7", "log_r14", "log_visits",
    "slope", "slope7", "slope_first", "accel", "slope3",
    "log_growth7", "r3_r7", "last_r7", "last_r14",
    "spike", "max_share7", "days_since_max", "max_is_last",
    "last_over_max", "nz", "eff_age", "fav_r", "sess", "log_age",
    "need_days", "log_proj", "proj_over", "zero_days",
    "consistency", "cv7", "slope_x_fav", "slope_x_sess",
    "log_r7_x_slope", "t100", "is_new", "fav_x_loglast",
    "sess_x_loglast", "log_last_x_slope",
    "plat_slope", "est_slope", "med_slope", "med_slope_est",
    "frac01", "frac015", "plat_ratio",
]


def log_trend(series):
    """Least-squares slope of log(values) against day index.

    Only days with a positive count take part. With a single positive
    day there is no trend to read (0.0); with exactly two, the slope
    is the straight line through them.
    """
    xs = []
    ys = []
    for i, v in enumerate(series):
        if v > 0:
            xs.append(i)
            ys.append(math.log(v))
    if len(xs) < 2:
        return 0.0
    if len(xs) == 2:
        return (ys[1] - ys[0]) / max(1, xs[1] - xs[0])
    n = float(len(xs))
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    top = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    bot = sum((x - mean_x) ** 2 for x in xs)
    return top / bot if bot else 0.0


def _median(numbers):
    ordered = sorted(numbers)
    if not ordered:
        return 0.0
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2.0


def week_numbers(games):
    """The seven snapshot-wide numbers shared by every game.

    Totals are kept on a 14-slot grid; a game with fewer recorded
    days simply leaves the later slots at zero.
    """
    all_totals = [0] * 14
    big_totals = [0] * 14
    small_slopes = []
    big_slopes = []
    for game in games:
        daily = game.get("daily_visits") or []
        if not daily:
            continue
        for i in range(min(14, len(daily))):
            all_totals[i] += daily[i]
        slope = log_trend(daily)
        if game.get("visits", 0) >= ELIGIBLE_BELOW:
            big_slopes.append(slope)
            for i in range(min(14, len(daily))):
                big_totals[i] += daily[i]
        else:
            small_slopes.append(slope)
    return {
        "plat_slope": _drift(all_totals),
        "est_slope": _drift(big_totals),
        "med_slope": _median(small_slopes),
        "med_slope_est": _median(big_slopes),
        "frac01": (sum(1 for s in small_slopes if s > 0.1) / len(small_slopes)
                   if small_slopes else 0.0),
        "frac015": (sum(1 for s in small_slopes if s > 0.15) / len(small_slopes)
                    if small_slopes else 0.0),
        "plat_ratio": (all_totals[-1] / all_totals[0]
                       if all_totals[0] else 1.0),
    }


def _drift(totals):
    """Log-slope of a daily-total series against day index."""
    n = len(totals)
    if n < 2:
        return 0.0
    logged = [math.log(t + 1.0) for t in totals]
    mean_x = (n - 1) / 2.0
    mean_y = sum(logged) / n
    top = sum((i - mean_x) * (y - mean_y) for i, y in enumerate(logged))
    bot = sum((i - mean_x) ** 2 for i in range(n))
    return top / bot if bot else 0.0


def describe(game, week):
    """Build the 45 features for one game, in FEATURE_ORDER."""
    daily = game.get("daily_visits") or []
    n = len(daily)
    visits = game.get("visits", 0)
    favs = game.get("favorites", 0)
    session = float(game.get("avg_session_min", 0.0))
    age = game.get("days_since_release", 1)

    last = daily[-1] if daily else 0
    mean3 = sum(daily[-3:]) / 3.0 if daily else 0.0
    mean7 = sum(daily[-7:]) / 7.0 if daily else 0.0
    mean_all = sum(daily) / float(n) if n else 0.0
    first_week = sum(daily[:7])
    last_week = sum(daily[-7:])
    last7 = daily[-7:]

    slope = log_trend(daily)
    slope7 = log_trend(daily[-7:])
    slope_first = log_trend(daily[:7])
    peak = max(daily) if daily else 0
    peak_day = daily.index(peak) if daily else 0
    nonzero = sum(1 for v in daily if v > 0)
    first_live = next((i for i, v in enumerate(daily) if v > 0), n)
    fav_share = favs / visits if visits else 0.0

    # How long at the current pace until 100k, in days.
    need = (TARGET_VISITS - visits) / mean7 if mean7 > 0 else 100000.0

    # What the next 30 days add if the fitted daily growth holds.
    growth = max(-0.1, min(0.35, slope))
    if growth > 1e-6:
        coming = mean7 * (math.exp(growth * 30.0) - 1.0) / (math.exp(growth) - 1.0)
    else:
        coming = mean7 * 30.0 * math.exp(growth * 15.0)
    projected = visits + coming

    # Slope over just the last three days, when there is one.
    recent_slope = 0.0
    if n >= 3 and daily[-3] > 0 and last > 0:
        recent_slope = (math.log(last + 1.0) - math.log(daily[-3] + 1.0)) / 2.0

    # Days until 100k under exponential growth at the fitted rate.
    days_to_target = 60.0
    if growth > 0.01:
        missing = TARGET_VISITS - visits
        if missing > 0:
            days_to_target = (
                math.log(1.0 + missing * (math.exp(growth) - 1.0) / max(1.0, mean7))
                / growth
            )

    # How steady the last week was.
    if mean7 > 0 and last7:
        week_mean = sum(last7) / len(last7)
        spread = math.sqrt(
            sum((v - week_mean) ** 2 for v in last7) / len(last7)
        )
        cv7 = spread / mean7
        steady = sum(1 for v in last7 if v > 0.5 * mean7) / 7.0
    else:
        cv7 = 0.0
        steady = 0.0

    values = {
        "log_last": math.log1p(last),
        "log_r3": math.log1p(mean3),
        "log_r7": math.log1p(mean7),
        "log_r14": math.log1p(mean_all),
        "log_visits": math.log1p(visits),
        "slope": slope,
        "slope7": slope7,
        "slope_first": slope_first,
        "accel": slope7 - slope_first,
        "slope3": recent_slope,
        "log_growth7": math.log((last_week + 1.0) / (first_week + 1.0)),
        "r3_r7": mean3 / mean7 if mean7 > 0 else 0.0,
        "last_r7": last / mean7 if mean7 > 0 else 0.0,
        "last_r14": last / mean_all if mean_all > 0 else 0.0,
        "spike": peak / mean_all if mean_all > 0 else 0.0,
        "max_share7": peak / sum(last7) if last7 and sum(last7) else 0.0,
        "days_since_max": float(n - 1 - peak_day) if n else 0.0,
        "max_is_last": 1.0 if n and peak_day == n - 1 else 0.0,
        "last_over_max": last / peak if peak else 0.0,
        "nz": float(nonzero),
        "eff_age": float(n - first_live),
        "fav_r": fav_share,
        "sess": session,
        "log_age": math.log1p(age),
        "need_days": math.log1p(need),
        "log_proj": math.log1p(max(0.0, projected)),
        "proj_over": projected / TARGET_VISITS,
        "zero_days": float(n - nonzero),
        "consistency": steady,
        "cv7": cv7,
        "slope_x_fav": slope * 100.0 * fav_share,
        "slope_x_sess": slope * session,
        "log_r7_x_slope": math.log1p(mean7) * slope,
        "t100": days_to_target,
        "is_new": 1.0 if nonzero <= 2 else 0.0,
        "fav_x_loglast": fav_share * math.log1p(last),
        "sess_x_loglast": session * math.log1p(last) / 10.0,
        "log_last_x_slope": math.log1p(last) * slope,
    }
    values.update(week)
    return [values[name] for name in FEATURE_ORDER]


def load_model():
    folder = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(folder, "weights.json"), "r", encoding="utf-8") as fh:
        blob = json.load(fh)
    return blob["baseline"], blob["trees"]


def breakout_prob(vec, baseline, trees):
    """Walk the 80 trees, add the leaf values, squash to [0, 1]."""
    raw = baseline
    for tree in trees:
        node = tree
        while isinstance(node, list):
            feature, cut, left, right = node
            node = left if vec[feature] <= cut else right
        raw += node
    if raw >= 0:
        return 1.0 / (1.0 + math.exp(-raw))
    exp_raw = math.exp(raw)
    return exp_raw / (1.0 + exp_raw)


def pick_breakouts(snapshot, baseline, trees):
    games = snapshot.get("games") or []
    week = week_numbers(games)
    scored = []
    for game in games:
        if game.get("visits", 0) >= ELIGIBLE_BELOW:
            continue
        gid = game.get("id")
        if not isinstance(gid, str) or not gid:
            continue
        vec = describe(game, week)
        scored.append((breakout_prob(vec, baseline, trees), gid))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [gid for prob, gid in scored[:MAX_NAMES] if prob >= PICK_PROB]


def locate_files():
    """Work out (input_path, output_path) for this run."""
    if len(sys.argv) >= 3:
        return sys.argv[1], sys.argv[2]
    if len(sys.argv) == 2:
        source = sys.argv[1]
        target = os.path.join(
            "/output",
            os.path.basename(source).replace(".in", ".out"),
        )
        return source, target
    for folder, out_folder in (("/input", "/output"), ("input", "output")):
        found = sorted(glob.glob(os.path.join(folder, "*.in")))
        if found:
            source = found[0]
            name = os.path.basename(source)
            out_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
            return source, os.path.join(out_folder, out_name)
    return None, None


def main():
    source, target = locate_files()
    ranked = []
    try:
        if source is not None:
            with open(source, "r", encoding="utf-8") as fh:
                snapshot = json.load(fh)
            baseline, trees = load_model()
            ranked = pick_breakouts(snapshot, baseline, trees)
    except Exception as err:  # a broken case still gets a valid answer
        sys.stderr.write("undervisited-radar: %r\n" % (err,))
        ranked = []
    if target is not None:
        folder = os.path.dirname(target)
        if folder:
            os.makedirs(folder, exist_ok=True)
        with open(target, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": ranked}) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
