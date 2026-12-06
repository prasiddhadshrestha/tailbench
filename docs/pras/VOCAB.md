# Plain-English Vocab Decoder (`tailbench`)

Keep the `.py` filenames sharp for GitHub. Use this page whenever a filename sounds like textbook fog.

---

## Core Ideas You Already Own (`UNDERSTOOD`)

* **`prem/ratings.py`** -> **The Fading-Memory Team Ranker.**
  Ranks Premier League teams using recent games more than old ones (`180`-day half-life), and gives newly promoted teams a realistic starting handicap.

* **`quant/tail_risk.py`** -> **The Crash Alarm.**
  Tests 4 ways to predict rare `99%` bad market days. Proves a fast-adapting alarm that expects freak crashes (`EWMA + Student-t`) survives `2022` way better than textbook bell curves.

---

## Core Ideas Left To Own (`D3/D4`)

* **`core/calibration.py`** -> **The Honesty Meter.**
  Checks if "70% confident" predictions actually win 70% of the time, and builds honest error bars instead of fake precision.

* **`prem/market.py`** -> **The Betting Reality Check.**
  Tests flat `$10` bets vs. aggressive "bet bigger when confident" sizing against real bookmaker odds. Shows why over-betting a noisy edge loses money.

* **`core/regimes.py`** -> **The "Wait, Rules Changed" Detector.**
  Tracks when market safety shields break mid-game (like `2022`, when stocks and bonds dropped together instead of cushioning each other).

* **`quant/synthetic.py`** -> **The Fake-Market Wind Tunnel.**
  A controlled calm -> storm -> calm + spike playground that proves fast alarms catch crashes quick but overreact to fakeouts, while slow alarms stay calm but wake up too late.

---

## Plumbing & Extensions (`D1/D2`)

* **`Phase 0 Colab Harvest`** -> **The GPU Data & Sanity Check.**
  Rented a Google `T4` GPU to pull `10` seasons of football data and prove `10,000` random trading rules look smart backward and bomb forward.

* **`core/deterioration.py`** -> **The Rot Tracker.**
  Plots how fast a model's accuracy or crash-alarm accuracy decays over rolling time windows.

* **`prem/dixon_coles.py`** -> **The Goal-Score Upgrader.**
  Upgrades simple team rankings into an exact football scoreline model (with a small fix for low-scoring `0-0`, `1-0`, `0-1`, `1-1` games).

* **`prem/multiseason.py`** -> **The 4-Year Stress Test.**
  Scales the Pinnacle vs. model comparison across `4` full seasons (`1,520` matches) so one lucky year cannot fool us.

* **`quant/block_bootstrap.py`** -> **History in a Blender.**
  Chops real market history into `5`-day chunks, scrambles them `50,000` times, and measures how ugly real-world clusters get.

* **`cli.py`** -> **The Remote Control.**
  Wires all experiments and charts into clean terminal commands (`uv run tailbench --plots`).
