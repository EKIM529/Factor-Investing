# Machine Learning Factor Models Against the Index

**Five machine-learning models and a fixed factor recipe race each other for ten years on point-in-time S&P 500
stocks (2016 to 2026). Can any of them beat simply holding the S&P 500 index fund (SPY) after trading costs?**

> [!NOTE]
> This is research, not investment advice.

**Short answer: no.** USD 1,000,000 in SPY grew to **USD 4.16 million**. The best model, gradient boosted trees,
reached **USD 3.49 million**. No model is shown to beat SPY, or the fixed recipe that every model starts from.

![Growth of USD 1,000,000 after costs, 2016 to 2026, for SPY, the equal weight index and the six racers](figures/fig1_growth.png)

*Figure 1. Growth of USD 1,000,000 after costs, log scale, 1 November 2016 to 30 October 2026. No racer finishes
above SPY. Chart names are explained in [The racers](#the-racers).*

## Abstract

Factor investing ranks stocks by traits such as value, momentum and quality, and recent research suggests that
machine learning can combine these traits better than a fixed recipe (Gu, Kelly and Xiu 2020). We test this in a
ten-year walk-forward race on the stocks that were S&P 500 members on each date. At 120 month ends, six racers score
every member from 25 published factor features and buy the top 20% in equal weights at the next day's open, paying
10 basis points per trade. SPY returned 15.32% a year and the racers 5.17% to 13.33%. Every Holm-adjusted p-value is
1.000, so no model is shown to beat SPY or the fixed recipe. The two hedged neural networks lost less in bad
markets, but a plain mix of SPY and Treasury bills with the same market exposure did better on both return and
drawdown.

## Results at a glance

**The accounts.** USD 1,000,000 invested on 1 November 2016, valued on 30 October 2026, after 10 bp trading costs.

| Portfolio | Name in charts | Final value (USD) | Annual return | Sharpe ratio | Max drawdown | Beta |
|---|---|--:|--:|--:|--:|--:|
| **SPY** (S&P 500 index fund) | `SPY` | **4,155,934** | **15.32%** | **0.75** | −33.72% | 1.00 |
| Equal weight index of the same stocks | `equal weight index` | 3,392,392 | 13.00% | 0.63 | −39.68% | 1.01 |
| Gradient boosted trees | `forest_gb` | 3,492,438 | 13.33% | 0.61 | −41.91% | 1.05 |
| Baseline (fixed recipe) | `baseline` | 3,300,150 | 12.69% | 0.59 | −44.76% | 0.98 |
| Random forest | `forest` | 3,192,002 | 12.31% | 0.58 | −36.79% | 1.02 |
| Linear model | `linear` | 1,849,589 | 6.35% | 0.29 | −43.12% | 1.07 |
| Regime neural network | `mlp_regime` | 1,721,080 | 5.58% | 0.40 | −14.25% | 0.34 |
| Plain neural network | `mlp` | 1,655,771 | 5.17% | 0.35 | −17.31% | 0.33 |

Annual return is the compound annual growth rate. The Sharpe ratio uses daily returns above the Treasury-bill rate,
annualized with $`\sqrt{252}`$. Beta is measured against SPY on monthly returns.

**Did any model win?** Each test compares a model's monthly return with its yardstick's (Equation 3). A Holm p-value
below 0.05 would mean the model wins. None comes close.

| Racer | Gap vs SPY (points a month) | Holm p | Gap vs baseline (points a month) | Holm p |
|---|--:|--:|--:|--:|
| Linear model | −0.67 | 1.000 | −0.48 | 1.000 |
| Random forest | −0.22 | 1.000 | −0.05 | 1.000 |
| Gradient boosted trees | −0.13 | 1.000 | +0.04 | 1.000 |
| Plain neural network | −0.88 | 1.000 | −0.71 | 1.000 |
| Regime neural network | −0.85 | 1.000 | −0.67 | 1.000 |

## Summary

- **No model beat SPY.** Every racer trailed SPY on average, by 0.13 to 0.88 percentage points a month, and beat it
  in only 37.5% to 43.3% of months. Even with zero trading costs, the best model would have ended at
  USD 3.91 million, still below SPY.
- **Learning the weights barely helped.** Only gradient boosted trees led the fixed recipe, by 0.04 points a month.
  A cost of 19.18 bp per trade would wipe that lead out, and leaving out 2020 turns it into a shortfall.
- **Part of the gap is equal weighting, not stock picking.** Every racer holds its picks in equal weights, while SPY
  weights by market value. The equal weight index of the same stocks also trailed SPY (13.00% against 15.32% a year),
  and the baseline, random forest and boosted trees stayed within 0.06 points a month of it.
- **The hedge cut losses but added no value.** The two hedged networks had maximum drawdowns of 17.31% and 14.25%,
  against 33.72% for SPY. A plain SPY and Treasury-bill mix with the same beta still returned more (6.79% and 6.98%
  a year, against 5.17% and 5.58%) with smaller drawdowns.
- **Bottom line.** These models should not replace simply holding SPY. The next step is to repair the debt data
  (see [Limitations](#limitations)) and run the race again with every setting frozen.

## How the race works

![Research pipeline: data, 25 features, model score, portfolio, account, arena tests; and the walk-forward schedule](figures/fig2_pipeline.png)

*Figure 2. Research pipeline and walk-forward schedule. Models train only on past months, refit every 3 months
(the linear model every month) and retune every 12 months.*

At the end of every month from 31 October 2016 to 30 September 2026 (120 decisions):

1. **Universe.** The stocks that were S&P 500 members on that date, including companies that later left the index.
2. **Features.** 25 published factor features per stock in nine families: value, quality, low risk, momentum, payout
   yield, growth and investment, size, short-term reversal and liquidity. Each month each feature is turned into a
   percentile rank between 0 and 1, and a missing value becomes the neutral 0.5.
3. **Score.** Each racer scores every stock. A model may only learn from past months whose results are already
   known, so it never sees the future.
4. **Portfolio.** Buy the top 20% by score (at least 20 stocks) in equal weights at the next day's open, paying
   10 bp on every dollar traded.
5. **Judging.** Compare each racer's monthly returns with SPY (the main question) and with the baseline (the second
   question).

**Data:** daily prices from Yahoo Finance (adjusted for splits and dividends, so every return is a total return),
SEC company filings, the history of S&P 500 membership, factor returns from the Ken French Data Library, and the
13-week Treasury-bill yield. A filing counts only from the day after it was filed.

### The racers

| Racer | Name in charts | How it scores a stock |
|---|---|---|
| Baseline | `baseline` | the equal-weight average of the 25 ranks (Equation 1); it never changes |
| Linear model | `linear` | Lasso or Ridge regression on the 25 ranks |
| Random forest | `forest` | the average of 300 decision trees |
| Gradient boosted trees | `forest_gb` | trees added one at a time, each fixing the errors of the ones before |
| Plain neural network | `mlp` | two hidden layers of 1,024 units, with a cash and SPY-short hedge |
| Regime neural network | `mlp_regime` | the plain network plus a market-stress probability as a 26th input, with the same hedge |

### How the models were trained

Every learning model follows the same walk-forward routine, like a trader working in real time:

- **What it learns.** The inputs are the 25 feature ranks. The target is the stock's rank of next-month total return
  among that month's members, centred to run from −0.5 to 0.5, so that every month counts equally.
- **Only the past.** At decision month $`t`$ a model trains on months up to $`t-1`$, whose next-month returns are
  already known. The training window grows by one month each month.
- **Refit and retune.** The linear model refits every month and the others every 3 months. Every 12 months each
  model chooses its settings again.
- **Choosing settings.** Candidate settings are drawn at random from a grid, and last year's winner is always added.
  Each candidate is scored on up to three time-ordered validation folds, each the 12 months after a one-month gap,
  with at least 36 training months before it. The score is the mean monthly rank IC: the correlation between the
  ranks of a model's scores and the ranks of next month's returns. The linear model takes the best candidate; the
  trees and networks take the simplest one within one standard error of the best.
- **Recency.** A model can weight all past months equally or give recent months more weight (a 36-month half-life).
  This is one of the settings it chooses.
- **Shared start.** Until its first own fit, every model holds the baseline portfolio.

How each model is built:

- **Baseline** (`models/baseline_composite.py`). No training: the average of the 25 direction-adjusted ranks
  (Equation 1).
- **Linear model** (`models/linear_lasso_ridge.py`, `models/linear_solvers.py`; NumPy and SciPy). A weighted sum of
  the standardized ranks. Ridge shrinks every weight toward zero and is solved directly; Lasso also sets some weights
  to exactly zero and is solved by coordinate descent along a path of penalties.
- **Random forest** (`models/random_forest.py`; scikit-learn `RandomForestRegressor`). Each tree grows on a random
  half-size sample of the training rows, and the score is the average of the trees. Candidates are compared with
  100 trees; the final model grows 300.
- **Gradient boosted trees** (`models/boosted_trees.py`; scikit-learn `HistGradientBoostingRegressor`). Small trees
  are added one after another, each fitted to what is still wrong and shrunk by a learning rate and an L2 penalty.
  Early stopping is off, because its random validation split would mix past and future months.
- **Plain neural network** (`models/mlp_net.py`; PyTorch). Two hidden layers of 1,024 SiLU units with dropout
  (1,077,249 weights), trained with Adam on batches of 1,024 rows to minimize the recency-weighted squared error
  against the target. Early stopping on the 12 most recent months sets how long to train; three copies with
  different random seeds are then trained on all months and averaged. Each refit continues from the last weights
  (warm start). If at a retune the network's validation rank IC trails the baseline's by more than one paired
  standard error, it holds the baseline for that year.
- **Regime neural network** (`models/mlp_regime.py`, `models/regime.py`). The same network with a 26th input
  (1,078,273 weights): the stress probability $`p`$ from a two-state Gaussian hidden Markov model, fitted by
  Baum–Welch on SPY's monthly returns up to the decision month only. In plain words, it guesses from recent returns
  whether the market is calm or stressed.

**The hedge** (`models/hedge.py`, both networks). Each month a network puts a share $`\sqrt{1-p}`$ of the account
into its picks and sells SPY short against a share $`1-\sqrt{1-p}`$ of those holdings, keeping the rest in cash at
the Treasury-bill rate. Its net market exposure is then $`1-p`$. It is never net short or leveraged, the short is at
most 25% of the account, and borrowing SPY costs 0.25% a year. If the stress model's fit looks broken or gives no
number, $`p = 0.5`$. The plain network uses $`p`$ only for the hedge; the regime network also feeds it to the network.

| Model | Refit | Settings searched at each yearly retune | Candidates tried |
|---|---|---|---|
| Linear model | every month | {Lasso, Ridge} × 20 penalties × recency | all 80 |
| Random forest | every 3 months | depth {3, 5, 8} × min leaf {100, 300, 1000} × features per split {0.33, 0.5} × recency | 8 of 36, plus last winner |
| Gradient boosted trees | every 3 months | learning rate {0.03, 0.1} × rounds {100, 300} × leaves {15, 31} × min leaf {100, 400} × L2 {0, 1} × recency | 8 of 64, plus last winner |
| Both neural networks | every 3 months | dropout {0.1, 0.3} × learning rate {0.001, 0.0003} × recency | 6 of 8, plus last winner |

Min leaf is the smallest number of training rows (stock-months) in a tree leaf. Recency is equal weighting or a 36-month half-life.

### Main formulas

**(1) Baseline score.** The score of stock $`i`$ is the average of its 25 feature ranks:

```math
s_i = \frac{1}{25}\sum_{j=1}^{25}\tilde{X}_{ij}
```

$`\tilde{X}_{ij}`$ is the percentile rank of feature $`j`$ for stock $`i`$, turned around to $`1 - X_{ij}`$ when
a lower value is better, so that higher is always better. Each feature counts 4%. The learning models replace
$`s_i`$ with their own score.

**(2) Monthly account return after costs.**

```math
R_t = \frac{1}{n_t}\sum_{i=1}^{n_t} r_{i,t+1} - C_t, \qquad C_t = \frac{c\sum_i \lvert T_i - H_i \rvert}{V_t}, \qquad c = 10\ \text{bp}
```

$`r_{i,t+1}`$ is the next-month return of pick $`i`$ and $`n_t`$ is the number of picks (20% of the members, at
least 20). $`T_i`$ and $`H_i`$ are the target and current holding in dollars, $`V_t`$ is the account value, and
$`C_t`$ is the trading cost as a share of the account.

**(3) Paired monthly test.**

```math
d_m = R^{\text{model}}_m - R^{\text{SPY}}_m, \qquad t = \frac{\bar{d}}{\mathrm{se}(\bar{d})}
```

Subtracting SPY's return each month cancels the market moves both share. $`\bar{d}`$ is the mean monthly
difference and $`\mathrm{se}(\bar{d})`$ its equal weighted cosine (EWC) standard error, which stays reliable
when good and bad months come in streaks. $`t`$ is read against a $`t`$ distribution with 9 degrees of freedom, and
the test is one-sided: does the model beat its yardstick? The Holm adjustment across the five racers keeps the
chance of any false win at 5% or less. The same test compares each racer with the baseline.

**(4) Sharpe ratio.**

```math
\mathrm{SR} = \frac{\mathrm{mean}(R - r_f)}{\mathrm{sd}(R - r_f)}\sqrt{12}
```

$`R`$ is the monthly return and $`r_f`$ the 13-week Treasury-bill return. Monthly returns are annualized with
$`\sqrt{12}`$ (Figure 4B), and the daily Sharpe ratios in the results table with $`\sqrt{252}`$.

**(5) Maximum drawdown.**

```math
\mathrm{MDD} = \min_t\left(\frac{V_t}{\max_{s \le t} V_s} - 1\right)
```

The largest fall of the account value $`V_t`$ from its previous peak $`\max_{s \le t} V_s`$.

## More results

### Year by year

![Calendar-year return of each model minus SPY's, in percentage points, 2016 to 2026](figures/fig3_yearly_vs_spy.png)

*Figure 3. Each model's calendar-year return minus SPY's, in percentage points. The 2016 column covers November and
December only, and the 2026 column January to October.*

In 2022 SPY lost 18.18% while the baseline gained 0.16%. SPY then led every racer in 2023, 2024 and 2025. The
networks fell furthest behind in 2019, when they were heavily hedged during a strong year.

### Risk

![Panel A: daily drawdowns from the previous peak. Panel B: monthly Sharpe ratios with 90% intervals](figures/fig4_drawdown_sharpe.png)

*Figure 4. A: the daily drawdown from the previous peak, with each maximum in the legend. B: the annualized monthly
Sharpe ratio over all 120 months with a 90% interval.*

The hedged networks had the smallest drawdowns, but most racers fell further than SPY, which also has the highest
Sharpe ratio (0.86 on monthly returns). The 90% intervals overlap heavily, and those of the linear model and both networks include zero.

### The network hedge

![Hedged and unhedged growth of USD 1 for the two networks, and the hedge effect by year](figures/fig5_network_hedge.png)

*Figure 5. The hedge of the two networks over their own 117 months. Left: growth of USD 1 hedged (solid) and fully
invested in the same picks (dashed). Right: hedged minus unhedged return by year, in percentage points.*

The hedge cut the plain network's worst month from a loss of 23.71% to 8.79%, but it cost far more in rising years
than it saved in falling ones: USD 1 grew to USD 1.50 hedged, against USD 3.41 fully invested in the same picks.
By calendar year, it helped only in 2018 and 2022.

### Trading costs and what the models used

![Panel A: final value at 0, 10 and 50 bp per trade. Panel B: permutation importance of each feature family](figures/fig6_costs_importance.png)

*Figure 6. A: each racer's final value at 0, 10 and 50 bp per trade, with SPY dashed. B: permutation importance,
the drop in monthly rank IC × 1,000 when one feature family is shuffled. Outlined cells have 90% intervals that
exclude zero.*

Even at zero cost no racer reaches SPY, and at 50 bp the trees fall below the baseline because they trade the most.
Only 6 of 54 importance cells are clearly above zero, and only payout yield matters in three models. This shows what
the models used, not what works.

## Limitations

- **Debt data flaw.** The total-debt reading misses some SEC debt tags (Coca-Cola reads USD 0 of debt), which
  touches 7 of the 25 features. Dropping those 7 features from the baseline changed its return by only −0.05 points
  a month, but the learning models were not rerun.
- **Survivorship.** About 7.6% of member-months have no price, mostly companies later acquired. The estimated gap of
  0.65% a year flatters the racers but not SPY, so the shortfall against SPY is, if anything, understated.
- **Hindsight.** The tests were written down before the run on the real data, but after the race years were known.
  The network size and the hedge rule were set after trial runs on real past prices.
- **Power.** With about 117 months per model, the tests find a true edge of 0.28 to 0.73 points a month 80% of the
  time. Smaller edges could hide.

## Repository layout

| File | What it holds |
|---|---|
| `arena.py` | the arena: the tests, Holm adjustment, Fama-French alphas, regimes, cost break-even and Sharpe statistics |
| `models/baseline_composite.py` | the baseline |
| `models/linear_lasso_ridge.py`, `models/linear_solvers.py` | the linear model and its Ridge and Lasso solvers |
| `models/random_forest.py` | the random forest |
| `models/boosted_trees.py` | gradient boosted trees |
| `models/mlp_net.py` | the plain neural network |
| `models/mlp_regime.py` | the regime neural network |
| `models/regime.py` | the hidden Markov stress model |
| `models/hedge.py` | the cash and SPY-short hedge of both networks |
| `figures/` | the charts on this page |

The shared library these files use (the account simulation, validation folds, statistical tests and simulations) is
not part of this repository, so the code does not run on its own.

## References

Links go to the publisher's official version, which may be behind a paywall.

1. Bailey, D. H. and M. López de Prado, 2014. The deflated Sharpe ratio: correcting for selection bias, backtest
   overfitting and non-normality. *Journal of Portfolio Management*, volume 40, issue 5.
   [publisher](https://doi.org/10.3905/jpm.2014.40.5.094)
2. Banz, R. W., 1981. The relationship between return and market value of common stocks. *Journal of Financial
   Economics*, volume 9, issue 1. [publisher](https://doi.org/10.1016/0304-405X%2881%2990018-0)
3. Basu, S., 1977. Investment performance of common stocks in relation to their price-earnings ratios. *Journal of
   Finance*, volume 32, issue 3. [publisher](https://doi.org/10.1111/j.1540-6261.1977.tb01979.x)
4. Bergstra, J. and Y. Bengio, 2012. Random search for hyper-parameter optimization. *Journal of Machine Learning
   Research*, volume 13. [publisher](https://www.jmlr.org/papers/volume13/bergstra12a/bergstra12a.pdf)
5. Boudoukh, J., R. Michaely, M. Richardson and M. R. Roberts, 2007. On the importance of measuring payout yield.
   *Journal of Finance*, volume 62, issue 2. [publisher](https://doi.org/10.1111/j.1540-6261.2007.01226.x)
6. Breiman, L., 2001. Random forests. *Machine Learning*, volume 45, issue 1.
   [publisher](https://doi.org/10.1023/A:1010933404324)
7. Breiman, L., J. H. Friedman, R. A. Olshen and C. J. Stone, 1984. *Classification and Regression Trees*.
   Wadsworth. [publisher](https://doi.org/10.1201/9781315139470)
8. Brown, S. J., W. Goetzmann, R. G. Ibbotson and S. A. Ross, 1992. Survivorship bias in performance studies.
   *Review of Financial Studies*, volume 5, issue 4. [publisher](https://doi.org/10.1093/rfs/5.4.553)
9. Carhart, M. M., 1997. On persistence in mutual fund performance. *Journal of Finance*, volume 52, issue 1.
   [publisher](https://doi.org/10.1111/j.1540-6261.1997.tb03808.x)
10. Cooper, M. J., H. Gulen and M. J. Schill, 2008. Asset growth and the cross-section of stock returns. *Journal of
    Finance*, volume 63, issue 4. [publisher](https://doi.org/10.1111/j.1540-6261.2008.01370.x)
11. Datar, V. T., N. Y. Naik and R. Radcliffe, 1998. Liquidity and stock returns: an alternative test. *Journal of
    Financial Markets*, volume 1, issue 2. [publisher](https://doi.org/10.1016/S1386-4181%2897%2900004-9)
12. Elfwing, S., E. Uchibe and K. Doya, 2018. Sigmoid-weighted linear units for neural network function
    approximation in reinforcement learning. *Neural Networks*, volume 107.
    [publisher](https://doi.org/10.1016/j.neunet.2017.12.012)
13. Fama, E. F. and K. R. French, 1992. The cross-section of expected stock returns. *Journal of Finance*,
    volume 47, issue 2. [publisher](https://doi.org/10.1111/j.1540-6261.1992.tb04398.x)
14. Fama, E. F. and K. R. French, 1993. Common risk factors in the returns on stocks and bonds. *Journal of
    Financial Economics*, volume 33, issue 1. [publisher](https://doi.org/10.1016/0304-405X%2893%2990023-5)
15. Fama, E. F. and K. R. French, 2015. A five-factor asset pricing model. *Journal of Financial Economics*,
    volume 116, issue 1. [publisher](https://doi.org/10.1016/j.jfineco.2014.10.010)
16. Frazzini, A. and L. H. Pedersen, 2014. Betting against beta. *Journal of Financial Economics*, volume 111,
    issue 1. [publisher](https://doi.org/10.1016/j.jfineco.2013.10.005)
17. Friedman, J. H., 2001. Greedy function approximation: a gradient boosting machine. *Annals of Statistics*,
    volume 29, issue 5. [publisher](https://doi.org/10.1214/aos/1013203451)
18. Grinold, R. C. and R. N. Kahn, 2000. *Active Portfolio Management*, 2nd edition. McGraw-Hill.
19. Grundy, B. D. and J. S. Martin, 2001. Understanding the nature of the risks and the source of the rewards to
    momentum investing. *Review of Financial Studies*, volume 14, issue 1.
    [publisher](https://doi.org/10.1093/rfs/14.1.29)
20. Gu, S., B. Kelly and D. Xiu, 2020. Empirical asset pricing via machine learning. *Review of Financial Studies*,
    volume 33, issue 5. [publisher](https://doi.org/10.1093/rfs/hhaa009)
21. Hamilton, J. D., 1989. A new approach to the economic analysis of nonstationary time series and the business
    cycle. *Econometrica*, volume 57, issue 2. [publisher](https://doi.org/10.2307/1912559)
22. Harvey, C. R., Y. Liu and H. Zhu, 2016. … and the cross-section of expected returns. *Review of Financial
    Studies*, volume 29, issue 1. [publisher](https://doi.org/10.1093/rfs/hhv059)
23. Hoerl, A. E. and R. W. Kennard, 1970. Ridge regression: biased estimation for nonorthogonal problems.
    *Technometrics*, volume 12, issue 1. [publisher](https://doi.org/10.1080/00401706.1970.10488634)
24. Holm, S., 1979. A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*,
    volume 6, issue 2. [publisher](https://www.jstor.org/stable/4615733)
25. Jegadeesh, N., 1990. Evidence of predictable behavior of security returns. *Journal of Finance*, volume 45,
    issue 3. [publisher](https://doi.org/10.1111/j.1540-6261.1990.tb05110.x)
26. Jegadeesh, N. and S. Titman, 1993. Returns to buying winners and selling losers. *Journal of Finance*,
    volume 48, issue 1. [publisher](https://doi.org/10.1111/j.1540-6261.1993.tb04702.x)
27. Ke, G. et al., 2017. LightGBM: a highly efficient gradient boosting decision tree. *Advances in Neural
    Information Processing Systems*, volume 30.
    [publisher](https://proceedings.neurips.cc/paper_files/paper/2017/file/6449f44a102fde848669bdd9eb6b76fa-Paper.pdf)
28. Kingma, D. P. and J. Ba, 2015. Adam: a method for stochastic optimization. *ICLR 2015*.
29. Lazarus, E., D. J. Lewis, J. H. Stock and M. W. Watson, 2018. HAR inference: recommendations for practice.
    *Journal of Business & Economic Statistics*, volume 36, issue 4.
    [publisher](https://doi.org/10.1080/07350015.2018.1506926)
30. Ledoit, O. and M. Wolf, 2008. Robust performance hypothesis testing with the Sharpe ratio. *Journal of
    Empirical Finance*, volume 15, issue 5. [publisher](https://doi.org/10.1016/j.jempfin.2008.03.002)
31. Lo, A. W., 2002. The statistics of Sharpe ratios. *Financial Analysts Journal*, volume 58, issue 4.
    [publisher](https://doi.org/10.2469/faj.v58.n4.2453)
32. López de Prado, M., 2018. *Advances in Financial Machine Learning*. Wiley.
33. Müller, U. K., 2014. HAC corrections for strongly autocorrelated time series. *Journal of Business & Economic
    Statistics*, volume 32, issue 3. [publisher](https://doi.org/10.1080/07350015.2014.931238)
34. Newey, W. K. and K. D. West, 1987. A simple, positive semi-definite, heteroskedasticity and autocorrelation
    consistent covariance matrix. *Econometrica*, volume 55, issue 3. [publisher](https://doi.org/10.2307/1913610)
35. Novy-Marx, R., 2013. The other side of value: the gross profitability premium. *Journal of Financial
    Economics*, volume 108, issue 1. [publisher](https://doi.org/10.1016/j.jfineco.2013.01.003)
36. Novy-Marx, R. and M. Velikov, 2016. A taxonomy of anomalies and their trading costs. *Review of Financial
    Studies*, volume 29, issue 1. [publisher](https://doi.org/10.1093/rfs/hhv063)
37. Politis, D. N. and J. P. Romano, 1992. A circular block-resampling procedure for stationary data. In
    *Exploring the Limits of Bootstrap*, edited by R. LePage and L. Billard. Wiley.
38. Sharpe, W. F., 1966. Mutual fund performance. *Journal of Business*, volume 39, issue 1.
    [publisher](https://doi.org/10.1086/294846)
39. Sharpe, W. F., 1994. The Sharpe ratio. *Journal of Portfolio Management*, volume 21, issue 1.
    [publisher](https://doi.org/10.3905/jpm.1994.409501)
40. Sortino, F. A. and L. N. Price, 1994. Performance measurement in a downside risk framework. *Journal of
    Investing*, volume 3, issue 3. [publisher](https://doi.org/10.3905/joi.3.3.59)
41. Srivastava, N., G. Hinton, A. Krizhevsky, I. Sutskever and R. Salakhutdinov, 2014. Dropout: a simple way to
    prevent neural networks from overfitting. *Journal of Machine Learning Research*, volume 15.
    [publisher](https://www.jmlr.org/papers/volume15/srivastava14a/srivastava14a.pdf)
42. Tibshirani, R., 1996. Regression shrinkage and selection via the lasso. *Journal of the Royal Statistical
    Society B*, volume 58, issue 1. [publisher](https://doi.org/10.1111/j.2517-6161.1996.tb02080.x)
43. Welch, B. L., 1951. On the comparison of several mean values: an alternative approach. *Biometrika*,
    volume 38, issues 3 and 4. [publisher](https://doi.org/10.1093/biomet/38.3-4.330)
