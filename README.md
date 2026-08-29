# I spent nine months building an FX machine-learning system. Then I added transaction costs.

Between May 2024 and January 2025 I built an algorithmic trading system: a feature library, thousands of engineered features, calibrated stacking classifiers, six trained models, and an always-on MetaTrader 5 bot that placed orders on six instruments.

**It ran on a demo account** (`Alpari-MT5-Demo`). No live capital was ever at risk through this code and there is no live P&L to report. The bot itself is at [`mt5-trading-bot`](https://github.com/homayoun-asghari/mt5-trading-bot).

On 25 January 2025 it reported an annualised Sharpe ratio of **9.73** — the best of three figures the notebook prints (6.51 unfiltered, 7.20 after the Bollinger filter, 9.73 after the Kelly filter). All three are wrong, for the reasons below.

On 26 January I wrote a backtest that charged spread, slippage and commission. It returned **−11.75%**.

This repository is the nineteen days between those two facts, in the order they happened.

---

## Provenance

> Reconstructed in 2026 from a filesystem archive. This work was never under version control at the time. **Commit dates are the real modification times of the original notebooks**, recovered with `stat`, accurate to the second. The nineteen-day sequence below is genuine — nothing was reordered to make a better story. Commits dated 2026 are this README.
>
> One limit worth stating: a modification time is not an authorship time. It records when a file was last written, which for a copied or re-saved file is later than when the work was done. This drive holds duplicated trees, so some files were certainly moved between them. These dates are therefore a faithful transcription of the filesystem's timeline and a **floor** on when the work happened — not independent proof of authorship on that date.

## The sequence

| Date | File | Result |
|---|---|---|
| 2025-01-25 | `train_EURUSD`, `final_test` | Sharpe 6.51 / 7.20 / **9.73**, annualised return 0.90 |
| 2025-01-26 | `MT5_mimic` | **−11.75%** with costs |
| 2025-01-27 | `ML_filter` | 69.35% vs a 65% base rate |
| 2025-01-28 | `NB_08_MACD_RSI` | Optimised RSI: multiple **0.935** |
| 2025-01-28 | `mac_and_cheese` | 140 bars in position out of 87,294 |
| 2025-02-02 | `pure_mean_reversion` | 25 years: **worse than doing nothing** |
| 2025-02-11 | `MMM_1` | First genuine holdout: 61.23% |
| 2025-02-12 | `MMM_4` | ML removed. Sharpe **1.73** |

## Why the original number was fake

Seven errors in the original pipeline, and an eighth I made writing this up. Each of the seven is visible in `01-the-claim/final_test.ipynb` — my own code. (The bar and trade counts below, 93,341 and 20,011, come from `train_EURUSD.ipynb` in the same directory.)

**1 — Random splits on time series.**

```python
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
```

On 15-minute bars with overlapping rolling-window features, bar *t* lands in train and bar *t+1* in test with nearly identical feature values. This does not measure forecasting. It measures whether a nearest neighbour exists in the training set — and one always does.

**2 — The regime model is fit on the entire dataset before splitting.**

```python
hmm_model = GaussianHMM(n_components=5, covariance_type="full", n_iter=100, random_state=42)
hmm_model.fit(feature_matrix_scaled)      # all 93,341 bars
```

The HMM's regime label and its five state probabilities are **six of the twelve features**. Half the feature vector was computed with knowledge of the future. A chronological split would not have fixed this.

**3 — The scaler is also fit before the split.** Same class of leak, smaller magnitude.

**4 — No transaction costs, on a strategy that trades 20,011 times.** The per-bar edge was on the order of 4e-7 in log return. EURUSD spread is 0.6–1.5 pips, i.e. 6e-5 to 1.4e-4. **The costs are two to three orders of magnitude larger than the edge.** There was never a version of this that survived contact with a broker.

**5 — The Sharpe ratio is arithmetically inflated.**

```python
annualized_factor = 24960   # number of 15-minute bars in a year
mean_return = np.mean(df_filtered['strategy']) * annualized_factor
std_return  = np.std(df_filtered['strategy']) * np.sqrt(annualized_factor)
```

`df_filtered` has already been reduced to only the bars that trade. Annualising by the *full* year's bar count over a subset inflates the mean without a matching adjustment. The number is not a Sharpe ratio under any reading.

**6 — Drawdown is measured on the wrong series.** `cumsum` of log returns over the filtered subsequence, so the timeline has holes in it and the "−0.04" describes something that never happened to an account.

**7 — The retraining gate selects for overfitting.** The live bot retrained monthly and accepted the new model only if it beat the stored metrics. Both sides of that comparison are in-sample. It looks like risk control. It is a ratchet.

## The error that actually matters

In **October 2024** I was splitting chronologically:

```python
train_size = int(0.8 * len(df))
X_train, X_test = X[:train_size], X[train_size:]
```

By **December** the production models had reverted to `train_test_split`. I knew, and then I un-knew it, while shipping. That is the finding — not that I lacked the knowledge, but that delivery pressure quietly reversed it and nothing in my process caught it.

## What survived — and error number eight, which I made while writing this

`05-what-survived/MMM_4.ipynb`: daily-MACD bias selecting between momentum and 2.5σ mean reversion on H4 bars. No machine learning. It prints:

```
Annualized Strategy Return: 0.50
Annualized Sharpe Ratio:    1.73
Maximum Drawdown:          -0.22
```

**Those numbers are wrong too, by the same error I spend this README criticising.** `MMM_4` computes its metrics on `df_filtered`, which holds **one row per trade** — and then annualises with `annualized_factor = 1521`, the number of H4 *bars* in a year:

```python
df_filtered = df[(df['entry_price'] != df['entry_price'].shift(1))].copy()   # one row per trade
annualized_factor = 1521                                                     # bars per year
mean_return = np.mean(df_filtered['profit']) * annualized_factor
std_return  = np.std(df_filtered['profit']) * np.sqrt(annualized_factor)
```

The printed win rate, `40.20021074815595`, is exactly `763/1898` — so the strategy makes **1,898 trades over 25 years, about 76 a year, not 1,521.** The mean is inflated about 20×, the standard deviation by √20, and the Sharpe by √20 ≈ 4.5×.

| | Printed | Restated on trade frequency |
|---|---|---|
| Annualised return | 0.50 | **0.025** |
| Sharpe ratio | 1.73 | **0.39** |

So the honest ending is worse than the one I first wrote. I originally called 1.73 "the only plausible Sharpe in three years of work." It is about **0.39**, still gross of transaction costs, and on a rule that was designed while looking at the whole series. Nothing in this archive produced a defensible edge.

The full restatement, including `MMM_1`, is in [`mmm-strategy`](https://github.com/homayoun-asghari/mmm-strategy#what-is-wrong-with-it). `MMM_2` and `MMM_3` are unaffected — they compute a per-bar series, where 1,521 is the right factor.

*Found in August 2026, after this repository was already published. It is the eighth instance of the same mistake, and I made it while documenting the first seven.*

## What is still wrong with this repository

- **`MMM_1` and `ML_filter` still use random splits.** I moved to H4 and simplified, but I did not go back and fix the validation method everywhere. The 61.23% holdout in `MMM_1` is genuine; the accuracy figures around it are not.
- **`MMM_4`'s Sharpe 1.73 is still gross of costs.** It is plausible, not proven. Given everything above, treat it as untested.
- The `MMM_1` holdout is **n=423**, and the rule it filters was designed while looking at the whole series.
- These are notebooks, not software. No tests, no packaging.

## Layout

```
01-the-claim/                   the pipeline and the number it produced
02-the-cost-test/               the simulator that broke it
03-optimised-and-still-losing/  can any parameter set win with costs on?
04-twenty-five-years/           the long-horizon check
05-what-survived/               H4, no ML
```


## Attribution

Three files in `03-optimised-and-still-losing/` are not mine. `RSIBacktester.py`, `MACDBacktester.py` and
`NB_08_MACD_RSI.ipynb` are course files from **Alexander Hagmann's *Algorithmic Trading A-Z* on Udemy**, changed by
about four lines to point at my own data. I kept them because they carry an explicit transaction-cost parameter and a
`scipy.optimize.brute` optimiser, which is exactly what was needed to ask "can any parameter set win once costs are
on?" — but the classes, their API and their docstrings are Hagmann's. They are also published, credited, in
[`algotrading-course-notebooks`](https://github.com/homayoun-asghari/algotrading-course-notebooks).

Everything in `01-the-claim/`, `02-the-cost-test/`, `04-twenty-five-years/` and `05-what-survived/` is my own.

---

Every number in this README was read directly out of the notebook outputs in this repository. Nothing is estimated.
