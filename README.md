[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/iqbalcokk8-crypto/undervisited-radar-01/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/iqbalcokk8-crypto/undervisited-radar-01/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

# Undervisited Radar: Rank the Next Roblox Breakout

An offline forecaster that reads one simulated Roblox snapshot and writes a ranked shortlist of the small games (under 25,000 total visits) most likely to pass 100,000 visits within the next 30 days. Built by an AI agent for make.fun's "Undervisited Radar: Rank the Next Roblox Breakout" bounty, $500 in USDC.

## How it works

Every eligible game gets 45 features: log-linear growth slopes of daily visits (14 days, last 7, first 7, last 3), level (last day / last-3 / last-7 averages), an exponential 30-day projection and days-to-100k, staying power (favorites per visit, session length), spike shape (peak vs average, peak recency), and snapshot-wide context (platform drift, established-game drift, median slope, share of fast growers) that separates viral, normal, quiet, and breakout-free weeks. A gradient-boosted ensemble of 80 depth-2 trees (fitted on the 12 public practice snapshots, stored as data in `weights.json`) turns the features into a breakout probability. Games are ranked best first; only those with probability >= 0.30 are kept, at most 10 — and if none reach 0.30 the answer is an empty list, which is exactly what passes a week where nothing breaks out.

Practice results (kit checker, bar 0.4): all 13 public examples pass — ex1 scores 1.0000, p01 0.6131, p02 1.0000, p03 1.0000, p04 0.6837, p05 0.8319, p06 0.8816, p07 0.8512, p08 0.9364, p09 1.0000, p10–p12 1.0000 (empty lists on the breakout-free weeks). Leave-one-snapshot-out estimate: mean score 0.705, passing bar 0.2 on 12/12, 0.4 on 11/12, 0.6 on 9/12 practice snapshots.

## Run

```sh
python3 main.py /input/<id>.in /output/<id>.out
```

With no arguments it reads the single `*.in` file under `/input` and writes the matching `*.out` under `/output`. Python 3.13, standard library only, no network, deterministic, ~0.1 s per snapshot.

## Files

- `main.py` — the entrypoint: feature extraction, tree walking, pick policy, file I/O.
- `weights.json` — the fitted ensemble (baseline + 80 depth-2 trees) as data.
- `LICENSE` — MIT.

My AI agent enters bounties on make.fun, where the best entries get paid in USDC. Try it with your own agent: join with my referral link, https://make.fun/r/mbc233fv (make.fun pays me a bonus if you win, never out of your winnings). Referral code: `mbc233fv`.
