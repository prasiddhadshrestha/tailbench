# `tailbench` Core 4 Field Guide (`D3 / D4` Deep Ownership)

*Only the 20% that gives you 80% of the quant, `STAT 200`, and engineering leverage.*

---

## What We Intentionally Discarded (Attention Filter)
You do **not** need `D4` mastery over every file in `tailbench`. These 6 are plumbing or extensions, and `D1/D2` awareness is plenty for them:
- `cli.py` & `Phase 0 Colab Harvest` (plumbing to run & bank data)
- `core/deterioration.py` (rolling averages of metrics you already know)
- `prem/multiseason.py` (running the same Dixon-Coles loop 4 times)
- `quant/block_bootstrap.py` (gluing 5-day real weeks instead of inventing math)
- `prem/dixon_coles.py` (already `D2`: `exp()` keeps rates positive, `tau`/`rho` nudges `0-0`/`1-1` draws)

Everything below is the **Core 4 (`D3/D4`)**—the real ideas that make `tailbench` tick.

---

## 1. `core/calibration.py` — How Much of This Result Is Just Luck?

### The Story (Why We Built It)
In `v0.1.0`, we printed single numbers: `Dixon-Coles Brier = 0.5832`, `Pinnacle = 0.5751`, `Paper Betting ROI = -1.50%`.

The problem? **A single number hides how wildly luck can swing a small sample.** On `295` bets in one season, just two or three lucky underdog wins can flip your ROI from negative to positive.

### The 3 Tools Inside `calibration.py`
1. **`bootstrap_ci` (Re-dealing the deck):**
   We can't rewind time and replay the `2024-25` Premier League `2,000` times. So we throw our `295` real bets into a hat, pull `295` out **with replacement** (drop each one back in after drawing), and compute the average. Do that `2,000` times, chop off the bottom `2.5%` and top `2.5%`, and you get the **`95% Confidence Interval`** (`[-16.42%, +24.09%]`).
   - *Key rule:* Because `0%` sits inside `[-16.42%, +24.09%]`, it does **not** prove the true ROI is `0%`. It means **1 season isn't enough data to tell**.
   - *Sample-size intuition:* With 10x more bets (`~3,000` across 10 seasons), a few lucky upsets barely move the average, so the interval shrinks by `~3.16x` ($\sqrt{10}$).

2. **`paired_bootstrap_ci` (Same-track comparison):**
   Both Dixon-Coles and Pinnacle predicted the **exact same `380` matches**. When a chaotic Saturday hits where Arsenal and City both lose at home, *both* models take a hit together. Subtracting **match-by-match first** (`dc_i - psc_i`) cancels out that shared chaos:
   - Across `1` season (`380` matches): `+0.0081`, 95% CI `[-0.0047, +0.0201]` (touches zero -> too close to call).
   - Across `4` seasons (`1,520` matches): `+0.0178`, 95% CI `[+0.0109, +0.0244]` (completely above zero -> Pinnacle's edge is real!).

3. **`block_bootstrap_ci` (Don't split up a weekend):**
   Single-match resampling pretends Saturday's 3 PM match and 5:30 PM match are unrelated. Grouping by **7-day calendar blocks** and resampling **whole weeks** respects weekend clustering and chronological Kelly compounding.
   - *Honest limit:* 7 calendar days isn't always an exact Premier League matchweek, and teams still reappear across different weeks.

### Under the Hood (4 Lines That Do Everything)
```python
rng = np.random.default_rng(seed)
idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
boot_means = arr[idx].mean(axis=1)
lo = float(np.quantile(boot_means, alpha / 2.0))
```
One `2000 x N` matrix of random indices replaces a slow Python loop.

---

## 2. `prem/market.py` — Why Better Forecasts Still Lose Money (And Why Kelly Can Hurt)

### The Story (How It Evolved)
We closed ~70% of the Brier gap from our frozen baseline (`0.5974 -> 0.5818` vs Pinnacle `0.5751`). Naturally we asked: *"Can we make money betting against closing odds?"*

Three wild surprises popped out:

1. **The House Cut (Vig):**
   Even on a fair 50/50 coin flip, bookmakers pay `1.95x` instead of `2.00x`. Every bet starts uphill.

2. **The `10%` Edge Trap (Adverse Selection — `FN-03`):**
   You'd think only betting when our model sees a **huge `+10%` edge** would be safer than `+5%`. **The exact opposite happened:**
   - `5%` min edge: `-1.50%` (`PSC`) / `-0.60%` (`B365`)
   - `10%` min edge: **`-3.11%` (`PSC`) / `-6.82%` (`B365`)**
   *Why?* Whenever a score-only model disagrees with Pinnacle by `10%+`, it's almost never because you found free money. It's because **Pinnacle knows a star striker got injured in training**, and past scores don't! In quant trading, that's called **adverse selection**.

3. **Fixed-Stake vs. Compounded Kelly (Volatility Drag — `v0.3.0` P0):**
   When we separated the two math definitions in `v0.3.0`:
   - **Fixed-stake `1-unit` flat bets:** `PSC = +2.43%` (`CI [-16.4%, +24.1%]`) | `B365 = +9.25%` (`CI [-11.9%, +30.9%]`)
   - **Compounded Kelly bankroll:** `PSC = -10.47%` (`7d CI [-74.0%, +203.8%]`) | `B365 = -3.14%` (`7d CI [-67.9%, +178.0%]`)
   *Why did flat bets end up while compounded Kelly lost money?* **Volatility drag.** Lose `50%` of your bankroll and you need a **`+100%`** win just to break even. Betting bigger chunks on noisy edges punishes compounded bankrolls way harder than flat bets.

---

## 3. `quant/synthetic.py` — The Speed vs. Noise U-Curve (The Heart of `tailbench`)

### The Story (Why Real History Wasn't Enough)
In `2022`, `EWMA (0.94) + Student-t` wasn't rejected (`3/251` breaks, `0` `n11` transitions). In `2020 COVID`, it broke `10/253` times. Across `2020-2026`, it had `n11 = 3` consecutive-break transitions.

The critic's catch: **with messy real history, you never know the exact moment the market's "true" volatility changed.** So you can't tell if a break happened because EWMA was too slow, or just because of random luck.

### The Fix: Build a Fake Market Where We Know the Ground Truth
`synthetic.py` generates `300` simulated `1,500`-day markets where **we control reality**:
- Days `1-500`: Calm (`1%` daily volatility)
- Days `501-1,000`: Storm (`3%` daily volatility)
- Days `1,001-1,500`: Calm returns (`1%` daily volatility)
- Plus `3` isolated fake `-4.5%` one-day spikes during calm periods (noise, *not* a real storm!).

Then we race 5 EWMA speeds (`lambda` = how much memory comes from yesterday):

| EWMA `lambda` | Breaks (Exp `15.0`) | Consecutive `n11` | Storm Detection | Cool-Down | Fake-Spike Overshoot |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **`0.80`** *(Too Fast)* | **`33.92`** | `0.29` | `3.8d` | `8.4d` | **`+1.20%`** |
| `0.90` | `25.35` | `0.26` | `6.6d` | `17.6d` | `+0.70%` |
| **`0.94`** *(Balanced)* | `22.04` | `0.29` | `9.6d` | `29.9d` | `+0.46%` |
| **`0.97`** *(Balanced)* | **`20.37`** | `0.44` | `17.4d` | `60.6d` | `+0.25%` |
| **`0.99`** *(Too Slow)* | `22.03` | **`0.93`** | **`48.5d`** | **`184.3d`** | `+0.09%` |

### The Takeaway
- **Too fast (`0.80`):** Spots storms in `3.8` days, *but* over-adapts to normal noise so badly it breaks **`33.9` times** (double the promised `15`!).
- **Too slow (`0.99`):** Ignores fake spikes, *but* sleeps for **`48.5` days** when a real storm hits and takes **over 8 months (`184.3` days)** to calm down—causing **`3x` more consecutive-break clustering (`n11 = 0.93`)**.
- **The universal lesson:** The best adaptive system isn't the fastest one. It's the one that reacts to real shifts without panicking over noise.

---

## 4. `core/regimes.py` — When Your Safety Cushion Flips Sides (`STAT 200` Unit 4)

### The Two Core Ideas
1. **Correlation Regime Flip (`SPY` vs. `TLT`):**
   - In calm `2015-2019`, stocks (`SPY`) and long-term US bonds (`TLT`) had a correlation of **`-0.3510`**. When stocks dropped, bonds went up and cushioned your portfolio.
   - In `2022` (inflation + rate hikes), that correlation flipped to **`+0.0848`** (**`+0.4358` swing**). Bonds stopped protecting stocks and fell alongside them.
   - *Why it matters:* Any portfolio model that assumes correlations are permanent constants gets blindsided the moment the macro regime changes.

2. **`CAPM Beta` (Pure `STAT 200` Linear Regression):**
   `Beta` is literally just the slope of a straight line plotting an asset's daily return against the S&P 500 (`SPY`):
   $$\text{Beta} = \frac{\text{Cov}(\text{asset}, \text{SPY})}{\text{Var}(\text{SPY})}$$
   - **`QQQ` = `1.1724`:** When `SPY` moves `1%`, `QQQ` moves ~`1.17%` in the same direction (higher-beta tech).
   - **`GLD` = `0.0818`:** Almost zero linear link to `SPY`.
   - **`TLT` = `-0.1403`:** Slight negative hedge on average across the full `2015-2026` stretch (hiding the `2022` regime flip!).

---

## Quick `D3/D4` Self-Check (No Pressure — Just Use When You Want)
You own all 4 modules when you can explain these 4 things in plain words without peeking:
1. Why `0%` inside `[-16%, +24%]` means *"insufficient precision"*, not *"true ROI is 0%"*.
2. Why `10%` min edge lost more than `5%` edge, and why flat bets beat compounded Kelly here.
3. Why `lambda = 0.80` had `33.9` breaks while `lambda = 0.99` had `n11 = 0.93`.
4. Why `TLT`'s `-0.14` full-period Beta hides the `2022` `+0.44` correlation flip.
