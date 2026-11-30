# Factor Race: the Models

**Stock-picking models race each other on the S&P 500, month by month.** Each one sees the same 25 stock
characteristics, scores every stock, and buys the top 20%. An *arena* then checks, with a fixed set of statistical
tests, whether learning from data beats a simple equal-weight recipe, and beats simply holding the index fund, after trading costs.

> [!NOTE]
> This is research, not investment advice.

| | |
|---|---|
| **Universe** | the S&P 500 members on each date, including companies that later left the index |
| **Inputs** | 25 features per stock: value, quality, momentum, low risk, payout, growth, size, reversal, liquidity |
| **Portfolio** | USD 1,000,000 in the top 20% by score, equal weights, bought at the next day's open, 10 bp per trade |
| **Schedule** | fixed: a decision at every month-end trading day from 31 October 2016 to 30 September 2026; money invested from 1 November 2016 to 30 October 2026 (ten years); no model ever sees the future |
| **Racers** | `baseline`, `linear`, `forest`, `forest_gb`, `mlp`, `mlp_regime`, `blend` |
| **Main question** | does each model beat the S&P 500 fund (SPY) after costs? A second judged question: does each model beat the equal-weight `baseline`? (`blend` is shown beside them, not judged) |

**How to read this page.** Each model starts with a short *in plain words* summary and a *why it is here* note.
The formulas are folded away: click any **▸ Formulas** line to open them. Every formula matches the code in this
repository.

## Contents

| | Section | What you will find |
|--:|---|---|
| 1 | [The idea on one page](#1-the-idea-on-one-page) | the question, the monthly loop, the racers |
| 2 | [Notation](#2-notation) | the symbols used in the formulas |
| 3 | [The financial models](#3-the-financial-models) | data rules, the 25 features, the portfolios, the yardsticks, performance measures |
| 4 | [How every model is trained and tuned](#4-how-every-model-is-trained-and-tuned) | walk-forward training, time-ordered validation, choosing settings |
| 5 | [The models, one by one](#5-the-models-one-by-one) | `baseline`, `linear`, `forest`, `forest_gb`, `mlp`, `mlp_regime`, `blend` |
| 6 | [The arena: the statistical models](#6-the-arena-the-statistical-models) | the tests, market regimes, feature importance, simulations, Sharpe statistics |
| 7 | [Model parameters](#7-model-parameters) | every setting in two tables |
| 8 | [Where each model is in the code](#8-where-each-model-is-in-the-code) | file by file |
| 9 | [Glossary](#9-glossary) | plain definitions of the terms |
| 10 | [References](#10-references) | the papers behind each choice, with links |

---

## 1. The idea on one page

**Factor investing** ranks stocks by characteristics that research has linked to future returns: cheap stocks
(value), recent winners (momentum), profitable firms (quality), low-risk stocks and so on. The classic way to use
them is a fixed recipe, for example "average the ranks". The question of this study is:

> Do machine-learning models that **learn** how to combine the same 25 characteristics pick better S&P 500
> portfolios than simply holding the index fund (SPY), after trading costs, when no model may look into the future?
> A second question asks the same against the fixed equal-weight recipe.

```
 each month-end t (the "decision date")

   25 features per stock ──► each model scores every stock ──► top 20% by score ──► bought at the next day's open
   (ranked within the month)                                    (equal weights)       (10 basis points per trade)

 across all months

   every model's scores ──► the arena ──► performance, statistical tests, Fama-French alphas,
                                          market regimes, trading costs, what each model relied on
```

The models ("racers"):

| Racer | In one sentence | Learns | Retrains | Settings chosen again |
|---|---|---|---|---|
| `baseline` | the average of the 25 feature ranks, each counting 4%, never changed | nothing | never | never |
| `linear` | a weighted sum of the 25 ranks, weights learned by Lasso or Ridge regression | straight-line effects | every month | every 12 months |
| `forest` | 300 decision trees, each grown on a random half-size sample of the rows (drawn with replacement), answers averaged | curves and interactions | every 3 months | every 12 months |
| `forest_gb` | trees added one at a time, each fixing what the earlier ones got wrong | curves and interactions | every 3 months | every 12 months |
| `mlp` | a big neural network (two layers of 1,024 units), three copies from different random starts, averaged; each retraining continues from the last one's weights, and it may hold cash and a SPY short | smooth curves and interactions | every 3 months | every 12 months |
| `mlp_regime` | `mlp` plus the probability that the market is in a "stress" state as one more input (the same cash and SPY short as `mlp`) | the above, by market mood | every 3 months | every 12 months |
| `blend` | each month, the average of the ranks given by `linear`, `forest` and `mlp`; shown for comparison, not part of the main question | through its members | — | — |

`forest_gb` and `mlp_regime` are variants: they are not members of `blend`, but each is a model of the main question
like the others, and each is also compared with its base model (`forest` and `mlp`) as an exploratory check.

<p align="right"><a href="#contents">↑ Contents</a></p>

---

## 2. Notation

The symbols below are used in the formulas of sections 3 to 6. Skip this section if you are only reading the plain
words.

<details>
<summary><b>▸ Symbols</b></summary>

| Symbol | Meaning |
|---|---|
| $`i`$ | a stock |
| $`j = 1,\dots,25`$ | a feature |
| $`t`$ | a decision date: the last trading day of a month, after the close |
| $`N_t`$ | the number of S&P 500 members on date $`t`$ |
| $`x_{ijt}`$, $`X_{ijt}`$ | the raw feature value, and its percentile rank within month $`t`$ (between 0 and 1) |
| $`\delta_j \in \{+1, -1\}`$ | the baseline's direction for feature $`j`$: $`+1`$ = higher is better, $`-1`$ = lower is better |
| $`r_{i,t+1}`$ | stock $`i`$'s total return from $`t`$ to the next decision date |
| $`y_{it}`$ | the training label: the centred rank of $`r_{i,t+1}`$ |
| $`s_{it}`$ | a model's score (higher = more attractive) |
| $`R_m`$ | a strategy's return in calendar month $`m`$ |
| $`d_m = R^A_m - R^B_m`$ | the monthly difference between two strategies |
| bp | basis point, 0.01% |

</details>

<p align="right"><a href="#contents">↑ Contents</a></p>

---

## 3. The financial models

### 3.1 Universe, timing and the no-look-ahead rule

- **Universe.** On each decision date, the stocks that were S&P 500 members on that date, including companies that
  later left the index (point-in-time membership).
- **What may be known.** Prices up to that day's close; a company filing only from the day after it was filed.
- **Training.** At date $`t`$ a model trains only on months $`s \le t-1`$, whose next-month return is already known.
- **Trading.** Orders are filled at the **adjusted opening price of the next trading day**, never at a price the
  model used to decide. Adjusted prices include dividends, so every portfolio is measured by total return.

> **Why it matters.** Most impressive backtests that later fail had a leak: they used a number before it was public,
> or only the companies that survived. These rules close the usual leaks (Brown, Goetzmann, Ibbotson and Ross 1992).

### 3.2 The 25 features (the inputs)

TTM = trailing twelve months (the sum of the last four reported quarters). EV = enterprise value = market cap + total
debt − cash. $`\tau`$ = the US statutory corporate tax rate (35% before 2018, 21% from 2018, pro-rated for a
twelve-month period that straddles the change).

| # | Feature | Family | Formula at decision date $`t`$ | Dir. |
|--:|---|---|---|:-:|
| 1 | Market cap | Size | ln(price × shares outstanding) | − |
| 2 | 36-month beta | Low risk | slope of the stock's monthly excess return on SPY's, last 36 months (at least 24) | − |
| 3 | Volatility | Low risk | standard deviation of daily returns over 252 trading days × √252 | − |
| 4 | 12-month momentum | Momentum | $`P_{t-1}/P_{t-12} - 1`$ (skips the latest month) | + |
| 5 | 6-month momentum | Momentum | $`P_{t-1}/P_{t-6} - 1`$ | + |
| 6 | 1-month return | Short-term reversal | $`P_{t}/P_{t-1} - 1`$ | − |
| 7 | Book-to-market | Value | book equity ÷ market cap | + |
| 8 | Earnings yield | Value | net income (TTM) ÷ market cap | + |
| 9 | EBIT/EV | Value | operating income (TTM) ÷ EV | + |
| 10 | EBITDA/EV | Value | (operating income + depreciation and amortization) (TTM) ÷ EV | + |
| 11 | Sales/EV | Value | revenue (TTM) ÷ EV | + |
| 12 | Gross profit/EV | Value | gross profit (TTM) ÷ EV | + |
| 13 | Unlevered FCF/EV | Value | (operating cash flow + interest × (1 − τ) − capex) (TTM) ÷ EV | + |
| 14 | Sales-to-price | Value | revenue (TTM) ÷ market cap | + |
| 15 | Cash flow yield | Value | operating cash flow (TTM) ÷ market cap | + |
| 16 | Free cash flow yield | Value | (operating cash flow − capex) (TTM) ÷ market cap | + |
| 17 | Dividend yield | Payout yield | dividends per share paid over the last 365 days ÷ price | + |
| 18 | Net payout yield | Payout yield | (dividends + buybacks − share issuance) (TTM) ÷ market cap | + |
| 19 | Return on equity | Quality | net income (TTM) ÷ book equity (equity > 0) | + |
| 20 | Gross margin | Quality | gross profit ÷ revenue (TTM) | + |
| 21 | Debt-to-assets | Quality | total debt ÷ total assets | − |
| 22 | Revenue growth | Growth and investment | year-on-year growth of TTM revenue | − |
| 23 | Asset growth | Growth and investment | year-on-year growth of total assets | − |
| 24 | Share turnover | Liquidity | average daily volume over 63 trading days ÷ shares outstanding | − |
| 25 | ROIC | Quality | operating income (TTM) × (1 − τ) ÷ (debt + equity − cash) | + |

Notes on the table:

- **Dir.** is the **baseline's** convention only (+ = higher is better, − = lower is better). The machine-learning
  models learn their own directions from the data.
- **Financial firms** (SIC codes 6000–6411) get no EV ratios, gross margin or ROIC, because those numbers do not mean
  the same thing for banks and insurers; those features become neutral (0.5) for them.
- $`P_{t-k}`$ is the adjusted close $`k`$ month-ends before $`t`$.

<details>
<summary><b>▸ Formulas</b>: the 36-month beta</summary>

Beta is the ordinary least-squares slope

```math
\beta_{it} = \frac{\widehat{\mathrm{Cov}}\big(r_i - r_f,\; r_{\mathrm{SPY}} - r_f\big)}{\widehat{\mathrm{Var}}\big(r_{\mathrm{SPY}} - r_f\big)}
```

over the last 36 monthly returns, with $`r_f`$ the 13-week Treasury-bill rate (Sharpe 1964).

</details>

> **Why these families.** Each family has a published history of being linked to returns:
>
> | Family | Evidence |
> |---|---|
> | Size | Banz 1981 |
> | Low risk | Black, Jensen and Scholes 1972; Haugen and Baker 1996; Ang, Hodrick, Xing and Zhang 2006; Frazzini and Pedersen 2014 |
> | Momentum | Jegadeesh and Titman 1993 |
> | Short-term reversal | Jegadeesh 1990; Lehmann 1990 |
> | Value | Basu 1977; Fama and French 1992; Lakonishok, Shleifer and Vishny 1994 |
> | Payout yield | Boudoukh, Michaely, Richardson and Roberts 2007 |
> | Quality and profitability | Novy-Marx 2013; Fama and French 2015 |
> | Growth and investment | Cooper, Gulen and Schill 2008; Fama and French 2015 |
> | Liquidity | Datar, Naik and Radcliffe 1998 |

### 3.3 From raw numbers to model inputs, and the label

Every month, separately, each raw feature is clipped at its 1st and 99th percentiles (winsorized), turned into a
percentile rank among that month's members, and a missing value becomes the neutral 0.5:

```math
X_{ijt} = \frac{\mathrm{rank}_t\!\big(\mathrm{clip}(x_{ijt},\ q_{0.01},\ q_{0.99})\big)}{N_{jt}} \in (0, 1],
\qquad X_{ijt} = 0.5 \ \text{ if } x_{ijt} \text{ is missing}
```

($`N_{jt}`$ = the number of members with a value; ties share their average rank). Clipping before ranking does not
change the order; it only ties the most extreme 1% at each end. The models learn from the
**centred rank of the next-month return**:

```math
r_{i,t+1} = \frac{P^{\mathrm{adj}}_{i,t+1}}{P^{\mathrm{adj}}_{it}} - 1, \qquad
y_{it} = \frac{\mathrm{rank}_t(r_{i,t+1})}{N_t} - 0.5 \in [-0.5,\ 0.5]
```

With ranks $`1, \dots, N_t`$ the label runs from $`1/N_t - 0.5`$ to $`0.5`$, so its monthly mean is $`1/(2N_t)`$
rather than exactly 0 (about 0.001 for 500 stocks); the models' intercepts absorb it.

> **Why ranks.** Stock returns have extreme outliers and their overall level moves with the market. Ranks keep only
> what the strategy uses, *which stocks did better than which*, so one extreme month cannot dominate training, and
> every month counts equally. The raw return $`r_{i,t+1}`$ is kept for evaluation.

**Share counts and Yahoo's "splits".** The market value is the price times the shares on today's share basis: a share count filed before a split is multiplied by the split ratio. Yahoo also records some price adjustments as splits (a spin-off, for example). An event Yahoo records as a split is sorted on its own day from its ratio and the two closes around it, never from the filings. A plain ratio (2-for-1, 3-for-2 ...), a ratio near 1 (between about 0.82 and 1.22) or a close that jumps that day is a split: it must match its filings, or the build stops by name. Any other event (a spin-off such as Abbott's in 2013, or an odd real split) whose close is continuous, or whose closes cannot be compared, is a price adjustment: the share count, market value, value and EV ratios and share turnover are exact before the event, blank from the event until a share count filed after it and dated after it is visible, and exact again afterwards; it never stops the build and a WARN row names it with its ratio, what the filings show and the blank decision dates. Two cases are open limits: a spin-off recorded with a plain ratio or with a close that jumps that day is read as a split and stops the build by name if its filings do not follow it (counts differ by e^0.2 or more); and a spin-off with a ratio near 1 is read as a split, is neither blanked nor in the WARN row, and its market value is too high by the ratio (at most about 22%) until a newer share count is filed.

### 3.4 The baseline: the equal-weight composite ("4% start")

The baseline score is the equal-weight average of the 25 ranks, each turned so that "better" is high:

```math
s^{\mathrm{start}}_{it} = \frac{1}{25}\sum_{j=1}^{25} \tilde X_{ijt}, \qquad
\tilde X_{ijt} = \begin{cases} X_{ijt} & \text{if } \delta_j = +1 \\ 1 - X_{ijt} & \text{if } \delta_j = -1 \end{cases}
```

Each feature therefore decides exactly **4%** of the score (by family: value 40%, quality 16%, low risk, momentum,
payout yield and growth 8% each, size, reversal and liquidity 4% each).

- **Every model starts with it.** On the first decision dates every model trades this same portfolio, until its own
  first scheduled refit (`linear` after 1 month, the others after 3). So all models start from the same idea, and any
  later difference comes from what each model learned.
- **`baseline` keeps it throughout.** It is the yardstick of the second question: if learning the weights does not
  beat equal weights, the learning added nothing.

### 3.5 The model portfolio (the account)

- On each decision date the account holds the top 20% of the ranking (at least 20 names, ties broken by ticker), in
  equal amounts.
- It trades at the **next day's open** and pays **10 bp** on every dollar traded.
- A stock with no opening price that day cannot be bought; one that stopped trading is valued at its last close.
- The month's **turnover** is the dollars traded divided by the account's value (two-sided: replacing everything is
  200%).

<details>
<summary><b>▸ Formulas</b>: number of names, trade sizes, trading cost and turnover</summary>

The number of names held is

```math
n_t = \min\!\Big(N_t,\ \max\big(20,\ \mathrm{round}(0.2\,N_t)\big)\Big)
```

With $`V`$ the account's value at the next open and
$`H_i`$ the dollars currently held in stock $`i`$, the target is $`V^{\mathrm{net}}/n_t`$ in each chosen stock, and
the trading cost is proportional to the dollars traded:

```math
C = c \sum_i \Big\lvert\, T_i - H_i \Big\rvert, \qquad T_i = \frac{V^{\mathrm{net}}}{n_t}\,\mathbf{1}[i \text{ picked}], \qquad
V^{\mathrm{net}} = V - C, \qquad c = 10 \text{ bp}
```

Because the cost depends on the trade and the trade on the cost, this is solved by four fixed-point iterations (each
one shrinks the error by a factor of about $`c`$). The month's **turnover** is
$`\tau_t = \sum_i \lvert T_i - H_i \rvert / V`$.

</details>

> **Why long-only, equal-weight, next-open.** It is the simplest portfolio a real investor could run with no
> optimizer, so differences between models come from their scores, not from portfolio construction. Every model is
> long-only and fully invested in this way, with one exception: the two networks, `mlp` and `mlp_regime`, alone may
> hold part of the account in cash and sell SPY short as a hedge (5.5). They are never net short at a monthly
> rebalance and never leveraged. Every other racer stays long-only.

### 3.6 The long-short research portfolio (the academic test)

Next to the account, every model also gets a **research book**: long the top quintile, short the bottom quintile,
equal weights, entered at the next open after $`t`$ and closed at the next open after the following decision date.

<details>
<summary><b>▸ Formulas</b>: the long-short return and its cost</summary>

```math
R^{\mathrm{LS}}_{t+1} = \frac{1}{n}\sum_{i \in \mathrm{top}} \Big(\frac{O_{i}^{\,\mathrm{exit}}}{O_{i}^{\,\mathrm{entry}}} - 1\Big)
 - \frac{1}{n}\sum_{i \in \mathrm{bottom}} \Big(\frac{O_{i}^{\,\mathrm{exit}}}{O_{i}^{\,\mathrm{entry}}} - 1\Big),
\qquad n = \max\big(1,\ \mathrm{round}(0.2\,N_t)\big)
```

with $`O`$ the adjusted open. The cost is $`c\,\big(\lVert w^{L}_t - w^{L}_{t-1}\rVert_1 + \lVert w^{S}_t - w^{S}_{t-1}\rVert_1\big)`$
and the net return is gross minus cost.

</details>

> **Why both.** The quintile spread is the standard academic way to ask "does this score sort future returns?" (Fama
> and French 1992): it removes the market's up and down moves. The account answers the practical question. A model
> can win one and lose the other.

### 3.7 Yardsticks

| Yardstick | What it is | Why it is there |
|---|---|---|
| `baseline` | the equal-weight composite (3.4) | did learning the weights help? the yardstick of the second question |
| `value`, `size`, `momentum`, `quality` | one feature each: book-to-market (+), market cap (−), 12-month momentum (+), ROE (+) | the textbook single-factor sorts |
| `classic4` | the average of those four ranks | a second simple sort, shown for comparison |
| `equal_weight` | every index member in equal amounts, rebalanced monthly | the index without any stock picking |
| `spy` | buy and hold SPY (the S&P 500 fund) | what a passive investor gets; the yardstick of the main question |
| `rsp` | buy and hold RSP (the equal-weight S&P 500 fund) | the market's own equal-weight index |
| `rsp_replica` | equal-weight members, rebalanced quarterly, no costs | measures missing data (3.10) |
| `baseline_present` | like `baseline`, but averaging only the features a stock actually reports (exploratory) | does the neutral 0.5 for missing data matter? |

Except the two buy-and-hold funds, every yardstick is traded with the same account model as the racers (the replica
quarterly and without costs, the others monthly at 10 bp). The two funds are bought like every account: the capital
is cash on the first decision date and buys at the next trading day's open.

### 3.8 Performance measures

Every curve ends on the race's last day, 30 October 2026, so a month still running is never counted as a whole
month. For the account ($`E_d`$ = account value on day $`d`$, $`r_d`$ = daily return, $`Y`$ = years):

| Measure | Formula | What it tells you |
|---|---|---|
| Annual return (CAGR) | $`(E_T/E_0)^{1/Y} - 1`$, $`Y`$ = calendar days / 365.25 | the steady yearly growth rate |
| Volatility | $`\sqrt{252}\,\mathrm{sd}(r_d)`$ | how bumpy the ride is |
| Sharpe ratio | $`\sqrt{252}\;\overline{(r_d - r_{f,d})}\,/\,\mathrm{sd}(r_d - r_{f,d})`$ | return per unit of risk, above cash (Sharpe 1966, 1994) |
| Sortino ratio | $`\sqrt{252}\;\overline{(r_d - r_{f,d})}\,/\,\mathrm{DD}`$, $`\mathrm{DD} = \sqrt{\mathrm{mean}_d \min(r_d - r_{f,d},\ 0)^2}`$ | return per unit of *downside* risk: only losing days count (Sortino and Price 1994) |
| Risk-free rate | $`r_{f,d} = (1 + y_d/100)^{1/252} - 1`$, $`y_d`$ = 13-week T-bill yield in % | the return on cash |
| Maximum drawdown | $`\min_d \big(E_d / \max_{u \le d} E_u - 1\big)`$ | the worst peak-to-trough loss |
| Calmar ratio | $`\mathrm{CAGR} / \lvert \mathrm{max\ drawdown}\rvert`$ | growth per unit of worst loss |
| Turnover | mean of $`\tau_t`$ after the first trade; annual one-way = $`6 \times`$ that mean | how much trading the strategy needs |
| Information ratio vs SPY | $`\sqrt{12}\,\bar a / \mathrm{sd}(a)`$, $`a_m = R_m - R^{\mathrm{SPY}}_m`$ | consistency of beating the index (Grinold and Kahn 2000) |
| Beta vs SPY | $`\mathrm{Cov}(R, R^{\mathrm{SPY}}) / \mathrm{Var}(R^{\mathrm{SPY}})`$, monthly | market exposure |
| Months beating SPY | share of months with $`R_m > R^{\mathrm{SPY}}_m`$ | how often it wins |
| Worst month, 2020 and 2022 returns | from the monthly series | behaviour in the COVID-19 crash and the 2022 bear market |

<details>
<summary><b>▸ Formulas</b>: the same measures for the research book</summary>

For the research book (monthly net returns $`R_1,\dots,R_M`$): annual return $`\big(\prod_m (1 + R_m)\big)^{12/M} - 1`$,
volatility $`\sqrt{12}\,\mathrm{sd}(R)`$, Sharpe $`\sqrt{12}\,\bar R / \mathrm{sd}(R)`$ and Sortino
$`\sqrt{12}\,\bar R / \sqrt{\mathrm{mean}_m \min(R_m, 0)^2}`$ with **no** risk-free rate (a long-short book is
self-financing), maximum drawdown, and turnover = mean of (traded long + traded short) / 2.

In the Sortino ratio's downside deviation every period counts, the gaining ones as zero, so it is the average squared
shortfall below the target.

</details>

Statistics on the Sharpe ratio itself (its uncertainty, a test between two strategies, and a correction for having
tried several models) are in [6.9](#69-sharpe-ratio-statistics).

### 3.9 The Fama-French model: is it new, or known factors in disguise?

Each model's research book is regressed on the five Fama-French factors plus momentum, in the same month:

```math
R^{\mathrm{LS}}_m = \alpha + \beta_{1}\,(\mathrm{Mkt}-\mathrm{RF})_m + \beta_{2}\,\mathrm{SMB}_m + \beta_{3}\,\mathrm{HML}_m
 + \beta_{4}\,\mathrm{RMW}_m + \beta_{5}\,\mathrm{CMA}_m + \beta_{6}\,\mathrm{Mom}_m + \varepsilon_m
```

Mkt−RF is the market's excess return, SMB small minus big, HML high minus low book-to-market, RMW robust minus weak
profitability, CMA conservative minus aggressive investment, and Mom winners minus losers (Fama and French 1993,
2015; Carhart 1997). **Alpha** ($`\alpha`$, per month) is the part of the return that these known factors do not
explain. A model that only rediscovered value and momentum would show large betas and an alpha near zero. The
t-statistic is the EWC t of 6.2, with at least 12 months required.

A **replication check** also regresses each classic book on the published factor it should track (value on HML,
size on SMB, momentum on Mom, quality on RMW), with a Newey-West t-statistic (3 lags; Newey and West 1987).

<details>
<summary><b>▸ Formulas</b>: the Newey-West variance</summary>

```math
\widehat{\mathrm{Var}}(\hat b) = (X^\top X)^{-1}\Big[\hat\Gamma_0 + \sum_{L=1}^{3}\Big(1 - \frac{L}{4}\Big)\big(\hat\Gamma_L + \hat\Gamma_L^\top\big)\Big](X^\top X)^{-1},
\qquad \hat\Gamma_L = \sum_t (x_t e_t)(x_{t-L}\,e_{t-L})^\top
```

</details>

It passes when the slope is positive with $`t > 2`$; a correlation below 0.3 is flagged. If the study's own value
sort did not move with HML, something upstream would be wrong. Some gap is expected (S&P 500 members only,
equal-weight quintiles versus Fama-French's value-weighted 2×3 sorts).

### 3.10 Survivorship gap

Price histories are missing for some companies that left the index, which flatters the past. The size of that gap is
estimated by comparing an equal-weight portfolio rebuilt from the study's own data (`rsp_replica`, rebalanced on the
first decision and then each March, June, September and December, like the index) with the real equal-weight fund
RSP, adding back RSP's annual fee $`f`$.

<details>
<summary><b>▸ Formulas</b>: the yearly gap and its tracking error</summary>

```math
g = 252 \cdot \mathrm{mean}_d\Big(r^{\mathrm{replica}}_d - \big[(1 + r^{\mathrm{RSP}}_d)(1 + f_d/252) - 1\big]\Big),
\qquad \mathrm{TE} = \sqrt{252}\;\mathrm{sd}_d(\cdot)
```

$`g`$ is the yearly gap and TE its tracking error.

</details>

### 3.11 Trading costs: sensitivity and break-even

Every account is also run at 0, 10 and 50 bp per trade. The **break-even cost** of a model is given against two yardsticks, `spy` (the main question) and the baseline (the second). Against the baseline it is

```math
c^{*}_{\mathrm{bp}} = 10^{4} \cdot \frac{\overline{\Delta g}}{\overline{\Delta \tau}}
```

where $`\Delta g_m`$ is the model's monthly return at zero cost minus the baseline's, and $`\Delta \tau_m`$ the
difference in monthly turnover. Since the net advantage is about $`\Delta g - c\,\Delta\tau`$, $`c^{*}`$ is the cost
per trade at which the model's edge is used up ("n/a" when either average is zero or negative; a note column says which case it is: always ahead because the model
trades less than the baseline, behind before costs, or ahead only above a cost level, which the note gives; a value above 1,000 bp, the most one trade can cost here, is also "n/a", with a note saying ahead at every cost an account can pay or no cost level puts it ahead). Both averages run
over the months $`m`$ where the model and the baseline trade their own model.

**Against SPY** the same formulas are used over the model's own-model months, with SPY's monthly return in place of the baseline's: $`\Delta g_m`$ is the model's monthly return at zero cost minus SPY's. SPY is bought once and held, so it pays no cost and has no turnover; $`\Delta \tau_m`$ is then the model's own turnover, and in the compounded version only the model's account is rerun at each cost while SPY's growth stays fixed. The simple version ignores
compounding, so a second, **compounded break-even** is printed beside it: the cost at which the model's growth over
those months falls to the yardstick's (against the baseline, both accounts rerun at that cost), interpolated between the reruns at 0, 10
and 50 bp:

```math
g(c) = \sum_{m} \ln\frac{1 + r^{\mathrm{model}}_{m}(c)}{1 + r^{\mathrm{yardstick}}_{m}(c)}, \qquad
c^{*}_{\mathrm{comp}} = c_0 + (c_1 - c_0)\,\frac{g(c_0)}{g(c_0) - g(c_1)}
```

where $`r_m(c)`$ is the account's return in month $`m`$ when every trade costs $`c`$ (SPY's return does not depend on $`c`$), and $`c_0 < c_1`$ are the
neighbouring costs with $`g(c_0) > 0 \ge g(c_1)`$ ("n/a" when $`g(0) \le 0`$; "> 50" when $`g(50) > 0`$). Both are
report-only (Grundy and Martin 2001; Novy-Marx and Velikov 2016).

<p align="right"><a href="#contents">↑ Contents</a></p>

---

## 4. How every model is trained and tuned

Every model follows the same interface: `tune` chooses its settings, `fit` trains it, `predict` scores the stocks. A
model never sees anything except the training window it is given.

### 4.1 The walk-forward schedule

Each month $`t`$, a model either keeps its current fit, **refits** (retrains with its current settings on all months
up to $`t-1`$), or **re-tunes** (chooses its settings again, then refits). Re-tunes happen every 12 months, refits
every month (`linear`) or every 3 months (the others). The training window grows by one month each month.

### 4.2 Time-ordered validation folds

Settings are scored only on months *later* than the months they were trained on:

```
fold 1  ====================.############
fold 2  ================================.############
fold 3  ============================================.############
                                                                ^
                              last validation month = t - 1  --+

        =  training months      .  one-month gap (embargo)      #  12 validation months
```

Up to three expanding folds, each validated on 12 months, with a one-month gap so that no label overlaps the
validation period; a fold needs at least 36 training months, so a re-tune with less history uses fewer folds (the
race's first re-tune, on 2016-10-31, has 2). With $`L = t-1`$ the last training month, fold $`k = 3, 2, 1`$
validates on months $`L - 12k + 1, \dots, L - 12(k-1)`$ and trains on months $`\le L - 12k - 1`$.

> **Why not ordinary cross-validation.** Shuffled folds would train on 2019 and test on 2018, which leaks the future.
> Time-ordered folds (Gu, Kelly and Xiu 2020) and the gap (López de Prado 2018) imitate how the model is really used.

### 4.3 The score: monthly rank IC

A candidate is judged by its **rank information coefficient**, the Spearman correlation (Spearman 1904) between its
scores and the realized returns, computed month by month and then averaged:

```math
\mathrm{IC}_m = \mathrm{corr}\Big(\mathrm{rank}(s_{\cdot m}),\ \mathrm{rank}(r_{\cdot, m+1})\Big),
\qquad \overline{\mathrm{IC}} = \frac{1}{M}\sum_{m=1}^{M}\mathrm{IC}_m,
\qquad \mathrm{SE} = \frac{\mathrm{sd}(\mathrm{IC}_1, \dots, \mathrm{IC}_M)}{\sqrt{M}}
```

over the validation months of the folds, $`M = 36`$ with three folds (months with fewer than 20 stocks are skipped).

> **Why rank IC.** The portfolio only uses the *order* of the scores, and the rank IC measures exactly that order.
> Grinold's "fundamental law" links it to performance: information ratio ≈ IC × √(number of independent bets)
> (Grinold and Kahn 2000). Averaging month by month treats each month as one cross-section, in the spirit of Fama
> and MacBeth (1973).

### 4.4 Recency weights

Each candidate can weight the past equally or with a **36-month half-life**:

```math
w_s = \frac{0.5^{(s_{\max} - s)/h}}{\mathrm{mean}\big(0.5^{(s_{\max} - s')/h}\big)}, \qquad h \in \{36 \text{ months},\ \infty\}
```

(normalized to mean 1 over the training rows). A row from three years ago then counts half as much as last month.
Markets change; the tuning decides whether that matters.

### 4.5 Random search, with last year's winner

`forest`, `forest_gb`, `mlp` and `mlp_regime` do not try every combination of settings. At each re-tune they draw a
fixed number of combinations at random (seeded, so the same date always draws the same ones) and add **last
re-tune's winner**, so a change of settings reflects the data and not which candidates happened to be drawn
(Bergstra and Bengio 2012). `linear` tries all its 80 candidates.

### 4.6 Choosing a candidate

- **`linear`** takes the candidate with the best mean rank IC. The winning score is optimistic, because it is the
  best of 80 tries.
- **The other models** use the **one-standard-error rule** (Breiman, Friedman, Olshen and Stone 1984; Hastie,
  Tibshirani and Friedman 2009, §7.10): among candidates within one standard error of the best, take the *simplest*:

  ```math
  c^{*} = \underset{c\ :\ \overline{\mathrm{IC}}_c\ \ge\ \overline{\mathrm{IC}}_{\mathrm{best}} - \mathrm{SE}_{\mathrm{best}}}{\arg\min}\ \mathrm{complexity}(c)
  ```

  Each model defines "simpler" (section 5). The best validation score among many tries is biased upwards (a winner's
  curse); when two candidates are statistically tied, the simpler one is less likely to be fitting noise.
- **A model that gives every stock the same score is never chosen.** It would buy stocks in alphabetical order. If
  every candidate does this, the model holds the baseline composite until its next re-tune.

<p align="right"><a href="#contents">↑ Contents</a></p>

---

## 5. The models, one by one

### 5.1 `baseline`

No training: the score is $`s^{\mathrm{start}}`$ of 3.4, every month.

### 5.2 `linear`: Lasso or Ridge regression

**In plain words.** The score is a weighted sum of the 25 ranks. The model learns the weights from the past, and a
**penalty** stops them from growing large on noise. Ridge shrinks every weight but keeps all 25; Lasso can set
weights to exactly zero, so it keeps some features and drops others.

<details>
<summary><b>▸ Formulas</b>: standardization, the Ridge and Lasso objectives, the solvers</summary>

**Standardization.** Inside each training window the columns are centred and scaled with the recency weights
$`\omega_i = w_i / \sum_k w_k`$:

```math
z_{ij} = \frac{X_{ij} - \mu_j}{\sigma_j}, \qquad \mu_j = \sum_i \omega_i X_{ij}, \qquad \sigma_j^2 = \sum_i \omega_i (X_{ij} - \mu_j)^2
```

so the weights $`b_j`$ are comparable across features. A column that is constant in the window gets weight 0.

**The two objectives** (with $`a`$ the intercept):

```math
\text{Ridge:}\ \ \min_{a,b}\ \tfrac12 \sum_i \omega_i\,(y_i - a - z_i^\top b)^2 + \tfrac{\alpha}{2}\lVert b\rVert_2^2
\qquad\qquad
\text{Lasso:}\ \ \min_{a,b}\ \tfrac12 \sum_i \omega_i\,(y_i - a - z_i^\top b)^2 + \alpha\lVert b\rVert_1
```

(Hoerl and Kennard 1970; Tibshirani 1996). Because $`\sum_i \omega_i = 1`$, the loss is a weighted *mean*: with
equal weights this Ridge $`\alpha`$ equals scikit-learn's Ridge penalty divided by the number of rows, while the
Lasso $`\alpha`$ is on scikit-learn's Lasso scale. Both solvers work on the $`25 \times 25`$ Gram matrix
$`G = Z^\top \Omega Z`$ and the vector $`c = Z^\top \Omega\,(y - \bar y)`$, so after one pass over the rows every
further step costs only $`O(25^2)`$, however many stock-months there are.

- **Ridge** has a closed form. With the eigendecomposition $`G = V \Lambda V^\top`$, all 20 penalties come from one
  decomposition:

  ```math
  \hat b^{\mathrm{ridge}}(\alpha) = (G + \alpha I)^{-1} c = V\,(\Lambda + \alpha I)^{-1}\,V^\top c
  ```

- **Lasso** is solved by cyclic coordinate descent with soft-thresholding (Friedman, Hastie and Tibshirani 2010):

  ```math
  \rho_j = c_j - \sum_{k \neq j} G_{jk}\, b_k, \qquad
  b_j \leftarrow \frac{S(\rho_j,\ \alpha)}{G_{jj}}, \qquad
  S(\rho, \alpha) = \mathrm{sign}(\rho)\,\max\big(\lvert\rho\rvert - \alpha,\ 0\big)
  ```

  A sweep updates the 25 weights in turn; the path stops when a whole sweep changes no weight by $`10^{-7}`$ or more,
  and each penalty starts from the previous penalty's solution (warm start). The smallest penalty at which every
  weight is zero is $`\alpha_{\max} = \max_j \lvert c_j \rvert`$.

**Back to the score.** Raw weights are $`\beta_j = b_j / \sigma_j`$ and the intercept $`a = \bar y - \sum_j \mu_j \beta_j`$,
so $`s_i = a + \sum_j \beta_j X_{ij}`$.

</details>

**Tuning.** 2 methods × 2 recency weightings × 20 penalties = **80 candidates**. Ridge penalties are 20 values from
$`10^{-3}`$ to $`10^{2}`$ (log-spaced). Lasso penalties are fractions of $`\alpha_{\max}`$, from about 0.71 down to
0.001 (log-spaced); the fraction, not the number, is kept, because $`\alpha_{\max}`$ changes with every window. A
candidate that kept no feature in some fold is never chosen. Every month the chosen method is refitted on the grown
window. Whichever method is chosen, the other is also fitted at its own best penalty, so the two sets of weights can
be read side by side.

> **Why it is here.** It is the closest machine-learning relative of a classic factor model: learned weights on the
> same factors. Lasso answers "which factors matter?"; Ridge copes with the ten value ratios that move together (Lasso
> tends to keep one of a correlated group and drop the rest, so its choices among them can flip on small differences:
> Zou and Hastie 2005). It captures only straight-line, added-up effects. Its importance measure is
> $`\lvert b_j \rvert`$ (standardized weight); a weight is an association in past data, not a cause.

### 5.3 `forest`: random forest

**In plain words.** A decision tree asks yes/no questions about one feature at a time ("is momentum in the top 30%?")
and gives a stock the average outcome of the past stock-months that answered the same way. One tree is noisy, so the
forest grows 300 of them on different random samples and averages them. Unlike `linear`, a tree can let one feature
matter only after another has answered, for example momentum mattering more among profitable firms.

<details>
<summary><b>▸ Formulas</b>: the tree's split rule and why averaging helps</summary>

**The tree.** Each split $`X_j \le \theta`$ is chosen to reduce the weighted squared error the most:

```math
\Delta = \sum_{i \in P} w_i (y_i - \bar y_P)^2 - \sum_{i \in L} w_i (y_i - \bar y_L)^2 - \sum_{i \in R} w_i (y_i - \bar y_R)^2
```

($`P`$ the parent node, $`L`$ and $`R`$ its children). A leaf predicts the weighted mean label of its rows.

**The forest** (Breiman 2001; bagging, Breiman 1996):

```math
\hat f(x) = \frac{1}{B}\sum_{b=1}^{B} T_b(x), \qquad
\mathrm{Var}\big(\hat f(x)\big) = \rho\,\sigma^2 + \frac{1 - \rho}{B}\,\sigma^2
```

Averaging $`B`$ trees, each with variance $`\sigma^2`$ and pairwise correlation $`\rho`$, shrinks the second term
towards zero (Hastie, Tibshirani and Friedman 2009, eq. 15.1). The forest lowers $`\rho`$ with two kinds of
randomness: each tree is grown on a bootstrap sample of half the rows, and each split looks at a random 8 or 12 of
the 25 features (`max_features` 0.33 or 0.5; Liaw and Wiener 2002).

</details>

**Hyperparameters.** Depth 3, 5 or 8; smallest leaf 100, 300 or 1,000 rows; `max_features` 0.33 or 0.5; equal weights or a
36-month half-life: 36 combinations. Each re-tune draws 8, adds last year's winner, scores each with 100 trees, and
applies the one-standard-error rule with "simpler" = shallower, then larger leaves, then fewer features per split,
then equal weights. The chosen forest is grown with 300 trees. Out-of-bag scores are never used for tuning, because
they would mix months.

**Interaction maps.** After each re-tune the forest also records whether one feature works better when another is
high (for example momentum among profitable firms), and compares that with the noise floor of a forest grown on
shuffled labels.

<details>
<summary><b>▸ Formulas</b>: partial dependence, the difference in differences, the null forest</summary>

At the first fit after each re-tune, the forest records two-feature **partial dependence**
(Friedman 2001) on a 7 × 7 grid of rank values $`u, v \in \{0.05, 0.20, \dots, 0.95\}`$ over 2,000 sampled training rows:

```math
\bar f_{ab}(u, v) = \frac{1}{n}\sum_{i=1}^{n} \hat f\big(x_i \text{ with } X_a = u,\ X_b = v\big)
```

and summarizes it with a **difference in differences**:

```math
\mathrm{DiD}_{ab} = \big[\bar f(u_{\mathrm{hi}}, v_{\mathrm{hi}}) - \bar f(u_{\mathrm{lo}}, v_{\mathrm{hi}})\big]
 - \big[\bar f(u_{\mathrm{hi}}, v_{\mathrm{lo}}) - \bar f(u_{\mathrm{lo}}, v_{\mathrm{lo}})\big]
```

$`\mathrm{DiD} > 0`$ means feature $`a`$ works better when feature $`b`$ is high. It is computed for momentum × ROE and
momentum × gross margin (full maps) and for all 15 pairs of the 6 most important features (corners only). Each DiD
comes with feature $`a`$'s main effect on the same map (mean over $`v`$ of $`\bar f(u_{\mathrm{hi}}, v) - \bar f(u_{\mathrm{lo}}, v)`$)
and the two features' correlation (a large correlation puts the map's corners off the data). A **null forest**, grown
with the same settings on the last 60 months with the labels shuffled within each month, gives the noise floor: the
largest $`\lvert \mathrm{DiD} \rvert`$ a forest of this shape shows when there is nothing to find. The test has
limited power, so "no sign" is not evidence of "no interaction".

</details>

> **Why it is here.** Trees capture curves, thresholds and interactions without being told where to look, and the
> forest's averaging keeps them stable in noisy data; Gu, Kelly and Xiu (2020) found tree ensembles among the methods
> that help in US stocks. Its built-in importance (impurity decrease) is in-sample and shown for comparison only.

### 5.4 `forest_gb`: gradient-boosted trees

**In plain words.** Instead of averaging independent trees, boosting adds small trees **one after another**, each
fitted to what the trees before it still get wrong, and each scaled down by a learning rate so no single tree
dominates.

<details>
<summary><b>▸ Formulas</b>: the boosting update and the split gain</summary>

**The model** (Friedman 2001), for squared error:

```math
F_0 = \bar y_w, \qquad F_m(x) = F_{m-1}(x) + \nu\, h_m(x), \qquad
h_m(x) = \frac{\sum_{i \in \ell_m(x)} w_i\,\big(y_i - F_{m-1}(x_i)\big)}{\sum_{i \in \ell_m(x)} w_i + \lambda}
```

where $`\ell_m(x)`$ is the leaf of tree $`m`$ that contains $`x`$, $`\nu`$ the learning rate and $`\lambda`$ an L2
penalty that shrinks small leaves. Each tree is grown leaf by leaf up to $`J`$ leaves; with $`G`$ and $`H`$ the sums
of weighted residuals and weights in a node, a split's gain is proportional to

```math
\frac{G_L^2}{H_L + \lambda} + \frac{G_R^2}{H_R + \lambda} - \frac{(G_L + G_R)^2}{H_L + H_R + \lambda}
```

Each feature is first binned into at most 255 bins, which makes the split search fast (the histogram method of
LightGBM, Ke et al. 2017). This is the study's version of XGBoost (Chen and Guestrin 2016).

</details>

**Hyperparameters.** Learning rate 0.03 or 0.1; 100 or 300 rounds; 15 or 31 leaves; smallest leaf 100 or 400 rows; L2
penalty 0 or 1; equal weights or a 36-month half-life: 64 combinations, 8 drawn plus last year's winner.
"Simpler" = slower learning rate, then fewer rounds, fewer leaves, larger leaves, more L2, equal weights. Automatic
early stopping is **off**: it would hold out a random 10% of rows and mix up time. Its importance is an in-sample
permutation importance on 5,000 rows, for display only.

> **Why it is here.** A forest reduces *variance* by averaging; boosting reduces *bias* by correcting step by step.
> Racing both shows whether the second tree philosophy adds anything. Its comparison with `forest` is exploratory; it is
> not part of `blend`.

### 5.5 `mlp`: a big neural network that keeps learning, with cash and a SPY hedge

**In plain words.** A neural network takes a stock's 25 ranks, passes them through two layers of simple units, and
returns one score. It can bend effects into smooth curves and let features work together. That freedom is also its
risk with noisy data, so it is held back in four ways: dropout, early stopping, averaging over seeds and a
validation score that only looks at later months. The network always has the same size, about 1.08 million weights.
At every retraining it starts from the weights of the last one. It can also keep part of the account in cash and
sell SPY short. Both are described below, with their limits.

<details>
<summary><b>▸ Formulas</b>: the network and its training (Adam)</summary>

**The network:**

```math
h^{(0)} = x \in [0,1]^{25}, \qquad
h^{(\ell)} = \mathrm{Dropout}_p\!\Big(\mathrm{SiLU}\big(W_\ell\,h^{(\ell-1)} + b_\ell\big)\Big), \qquad
\hat s(x) = w^\top h^{(L)} + b_0, \qquad
\mathrm{SiLU}(u) = \frac{u}{1 + e^{-u}}
```

Hidden layers: (1024, 1024), 1,077,249 weights with 25 inputs (1,078,273 with the 26 inputs of `mlp_regime`). SiLU is a smooth version of the ReLU unit (Hendrycks and Gimpel 2016;
Elfwing, Uchibe and Doya 2018). Dropout sets each hidden unit to zero with probability $`p`$ during training and
rescales the rest by $`1/(1-p)`$, so the network cannot rely on any single unit (Srivastava et al. 2014); it is off
when scoring.

**Training.** Weighted mean squared error on mini-batches $`B`$ of 1,024 rows,
$`\mathcal L(\theta) = \frac{1}{\lvert B \rvert}\sum_{i \in B} w_i\,\big(\hat s_\theta(x_i) - y_i\big)^2`$,
minimized with Adam (Kingma and Ba 2015; $`\beta_1 = 0.9`$, $`\beta_2 = 0.999`$, $`\epsilon = 10^{-8}`$, no weight
decay):

```math
m_k = \beta_1 m_{k-1} + (1 - \beta_1)\,g_k, \qquad
v_k = \beta_2 v_{k-1} + (1 - \beta_2)\,g_k^2, \qquad
\theta_k = \theta_{k-1} - \eta\,\frac{m_k / (1 - \beta_1^k)}{\sqrt{v_k / (1 - \beta_2^k)} + \epsilon}
```

with learning rate $`\eta`$ = 0.001 or 0.0003 and $`g_k`$ the gradient of $`\mathcal L`$.

</details>

**One fit, in two stages.**

1. *Find the training length.* Train on the window minus its last 12 months; after every epoch compute the rank IC
   on those 12 later months; keep the best epoch $`E^{*}`$ (an improvement must exceed $`10^{-4}`$) and stop after 6
   epochs without improvement, at most 40 (early stopping, Prechelt 1998).
2. *Train for real.* Train on the whole window for

   ```math
   E_2 = \max\Big(F,\ \mathrm{round}\big(E^{*} \cdot n_1 / n\big)\Big)
   ```

   epochs ($`n_1`$ = rows in stage 1, $`n`$ = all rows), which keeps stage 1's number of optimizer steps, from three
   seeds. The floor $`F`$ is 3 epochs for a network that starts from random weights (the first fit of a race) and 1
   epoch for a warm one. The score is the **average of the three networks** (Hansen and Salamon 1990).

**Warm start: learning carried from one retraining to the next.** Four chains of weights are kept: the three networks
of step 2 (seeds 0, 1, 2) and the early-stopping network of step 1 (its own chain, because the three networks have
already trained on most of the months, 9 of 12, that step 1 checks). At every fit after the first, each chain continues from its last
weights. Only the weights carry: Adam starts afresh at every fit, and no data or score is stored. The yearly tuning
does not use the chains: every candidate is trained from fresh weights, because a warm network has already seen the
validation months of every fold. When a re-tune keeps the 4% composite for a year, the chains pause and continue
afterwards. What it can carry is what earlier windows taught the network, adjusted with the months that became known
since. It cannot carry any month after the decision, anything from the simulations (which train nothing), or a memory of
a market regime. A warm network makes more passes over old months, which raises the risk of fitting noise; early
stopping is the guard, not a cure. The settings chosen on fresh networks may not be the best for warm ones.

**Tuning.** 2 dropout rates (0.1, 0.3) × 2 learning rates × 2 recency weightings = 8 combinations (the size is fixed);
6 are drawn plus last year's winner; each is trained by stage 1 from fresh weights on every fold and scored on the
fold's validation months. "Simpler" = more dropout, then equal weights.

**The baseline floor.** After choosing a network, the re-tune compares it with the baseline composite on the same 36
validation months:

```math
\Delta = \frac{1}{M}\sum_m \big(\mathrm{IC}^{\mathrm{start}}_m - \mathrm{IC}^{\mathrm{net}}_m\big), \qquad
\mathrm{SE}_{\mathrm{paired}} = \frac{\mathrm{sd}\big(\mathrm{IC}^{\mathrm{start}} - \mathrm{IC}^{\mathrm{net}}\big)}{\sqrt{M}}
```

If $`\Delta > \mathrm{SE}_{\mathrm{paired}}`$ the model holds the baseline composite until the next re-tune (12 months
later), and the chosen network is scored again then.

**Cash and a SPY hedge.** Each month $`t`$ the model asks the market-mood model (5.6) for $`p_t`$, the filtered
probability that the market is in its stressed state, fitted on SPY's returns up to month $`t`$. It sets the market
exposure to $`1 - p_t`$ with two moves of the same size:

```math
s_t = \sqrt{1 - p_t}, \qquad h_t = 1 - s_t, \qquad \text{net market exposure} = s_t\,(1 - h_t) = 1 - p_t
```

where $`s_t`$ is the share of the account in the stock picks (the rest is cash, earning the 3-month Treasury-bill
rate known at the decision) and $`h_t`$ is the SPY short as a share of the stock holdings:

| $`p`$ | cash | SPY short (of the stocks) | SPY short (of the account) | net exposure |
|---|---|---|---|---|
| 0.1 | 5.1% | 5.1% | 4.9% | 90% |
| 0.5 | 29.3% | 29.3% | 20.7% | 50% |
| 0.9 | 68.4% | 68.4% | 21.6% | 10% |

At every monthly rebalance the account is never net short, never leveraged, and the short is at most 25% of the
account. Trades in both legs pay the same cost per trade; the borrowed SPY costs 0.25% a year; the short's proceeds earn
nothing. In the first months, while the model still trades the 4% composite, and in the months of a hold, the account
is fully invested. A month in which the mood model reports that its own fit looks broken, or gives no number, counts as
"don't know": $`p_t = 0.5`$. The model's account is the hedged account; the same picks fully invested are reported
beside it.

**What the hedge cannot do.** It costs return when the market rises (cash earns less, and a SPY short loses when SPY
rises). The mood model reads volatility, not direction, so it can miss a short storm and it calls sharp rebounds
"stressed". The size, the warm start and the hedge were chosen after the practice markets on real prices had been
run and read, and the mood model's record on real SPY returns was known when the rule was chosen: it is not out of
sample the way the stock picks are, and the tests of the two networks judge the network and its hedge together.

**Seed agreement.** Each month the model records how far apart the three networks' scores are.

<details>
<summary><b>▸ Formulas</b>: the seed-dispersion measure</summary>

```math
D_t = \frac{\mathrm{mean}_i\ \mathrm{sd}_{\mathrm{seeds}}\big(\hat s^{(1)}_{it}, \hat s^{(2)}_{it}, \hat s^{(3)}_{it}\big)}{\mathrm{sd}_i\big(\bar s_{it}\big)}
```

</details>

Low means the three networks agree, not that they are right. Its own importance measure is the input gradient,
$`I_j = \mathrm{mean}_{\mathrm{nets}}\ \mathrm{mean}_i \lvert \partial \hat s(x_i) / \partial x_{ij} \rvert`$,
on a sample of the latest training year.

> **Why it is here.** Gu, Kelly and Xiu (2020) found shallow neural networks among the best predictors of US stock
> returns. With only 25 inputs and very noisy labels, the question is whether that flexibility still helps once it is
> held back this much.

### 5.6 `mlp_regime`: the network with a market-mood input

**In plain words.** The same network and rules as `mlp`, with a 26th input: the probability that the stock market is
currently in a high-volatility "stress" state. The idea is that which factors work may depend on the market's mood
(for example, momentum often suffers in sharp rebounds). The probability comes from a **hidden Markov model** (HMM)
fitted on SPY's monthly returns (Hamilton 1989). The same cash and SPY hedge as `mlp` is steered by this same
probability, so the two racers differ mainly in their picks. A month in which the mood model's fit looks broken
counts as "don't know" for the hedge (probability 0.5); the extra input of the network itself is unchanged.

<details>
<summary><b>▸ Formulas</b>: the hidden Markov model, its filtered probability, Baum-Welch fitting</summary>

**The HMM.** The market is in one of two hidden states, and each state has its own return distribution:

```math
S_t \in \{\mathrm{calm},\ \mathrm{stress}\}, \qquad
P(S_t = k \mid S_{t-1} = j) = A_{jk}, \qquad
r_t \mid S_t = k \ \sim\ \mathcal N(\mu_k,\ \sigma_k^2)
```

The **filtered** probability uses only returns up to month $`t`$ (the forward algorithm):

```math
\alpha_t(k) = P(S_t = k \mid r_1, \dots, r_t) =
\frac{\phi(r_t;\,\mu_k,\sigma_k)\sum_j \alpha_{t-1}(j)\,A_{jk}}{\sum_{k'} \phi(r_t;\,\mu_{k'},\sigma_{k'})\sum_j \alpha_{t-1}(j)\,A_{jk'}}
```

with $`\phi`$ the normal density. The input is $`\alpha_t(\mathrm{stress})`$. The *smoothed* probabilities, which
also use later months, are never used, because they would leak the future.

**Fitting** is by Baum-Welch, the expectation-maximization algorithm for HMMs (Baum, Petrie, Soules and Weiss 1970;
Rabiner 1989). A backward pass gives $`\beta_t`$; then $`\gamma_t(k) \propto \alpha_t(k)\,\beta_t(k)`$ and
$`\xi_t(j,k) \propto \alpha_t(j)\,A_{jk}\,\phi(r_{t+1};\mu_k,\sigma_k)\,\beta_{t+1}(k)`$, and the parameters are updated:

```math
\pi = \gamma_1, \qquad
A_{jk} = \frac{\sum_t \xi_t(j,k)}{\sum_t \sum_{k'} \xi_t(j,k')}, \qquad
\mu_k = \frac{\sum_t \gamma_t(k)\,r_t}{\sum_t \gamma_t(k)}, \qquad
\sigma_k^2 = \frac{\sum_t \gamma_t(k)\,(r_t - \mu_k)^2}{\sum_t \gamma_t(k)}
```

It starts from $`A_{jj} = 0.95`$, means at the 75th and 25th percentiles of the returns and spreads of 0.7 and 1.5
times their standard deviation, and stops when the log-likelihood improves by less than $`10^{-8}`$ (at most 200
rounds). The state with the larger $`\sigma`$ is called "stress".

</details>

**No look-ahead.** The HMM only ever sees SPY returns up to the decision date. Inside a tuning fold it is fitted on
months up to the fold's last training month, so validation months never shape it; for each refit and each monthly
decision it is fitted up to the decision month. One consequence: at a refit, the stress inputs of the older
*training* months are filtered with parameters estimated on data up to the decision month, for the oldest months
years later than them (the probabilities are filtered, never smoothed; the labels are untouched). The input of the
decision month itself uses only returns known at that close.

**The "stuck" check.** Every HMM fit is described and flagged when it looks degenerate. The check describes the fit
only; it never changes an input or a prediction.

<details>
<summary><b>▸ What gets flagged</b></summary>

- a state almost never left ($`A_{kk} > 0.999`$);
- a state lasting under 2 months on average ($`1/(1 - A_{kk}) < 2`$);
- a state holding under 5% of the months;
- a "stress" state with the higher average return or barely higher spread
  ($`\sigma_{\mathrm{stress}} < 1.15\,\sigma_{\mathrm{calm}}`$);
- a state whose average move exceeds its spread;
- stress in at least 80% of the months;
- a nearly constant probability (standard deviation under 0.05);
- a non-finite fit.

A refit's HMM is also compared with the previous refit's: if they put fewer than 90% of the shared months on the
same side of 0.5, the "stress" label has changed its meaning.

</details>

> **Why it is here.** It tests the regime-switching idea directly. Its extra input is unproven, but the model is one of
> the five models of the main question and is judged like the others. A filter that only uses past months can
> recognize a short storm late, or miss it.

### 5.7 `blend`

Each month, the scores of `linear`, `forest` and `mlp` are turned into percentile ranks among the stocks all three
scored (a stock one of them could not score is left out), and averaged:

```math
s^{\mathrm{blend}}_{it} = \frac{1}{3}\sum_{m\, \in\, \{\mathrm{linear},\ \mathrm{forest},\ \mathrm{mlp}\}}
\frac{\mathrm{rank}_t\big(s^{m}_{it}\big)}{N^{\cap}_t}
```

Ranks put the three models on one scale (their raw scores have different units).

> **Why it is here.** Models that make different mistakes partly cancel each other's errors when averaged. Whether
> the blend helps is shown beside the main question; it is not judged.

### 5.8 Summary of the models

| Model | Can capture | Held back by | Importance measure |
|---|---|---|---|
| `baseline` | fixed equal weights | nothing to learn | the 4% weights |
| `linear` | straight-line effects | L1 or L2 penalty | absolute standardized weights |
| `forest` | thresholds, curves, interactions | averaging, shallow trees, large leaves, half-samples | impurity decrease (in sample) |
| `forest_gb` | thresholds, curves, interactions | learning rate, few leaves, L2, few rounds | permutation (in sample) |
| `mlp` | smooth curves, interactions | dropout, early stopping, 3-seed average, baseline floor (a big network of about 1.08 million weights, continued from one retraining to the next; it may hold cash and a SPY short) | input gradients |
| `mlp_regime` | the above, conditional on market mood | the same, plus an HMM fitted on the past only | input gradients |

All models are also compared on the same **out-of-sample permutation importance** (6.6).

<p align="right"><a href="#contents">↑ Contents</a></p>

---

## 6. The arena: the statistical models

The arena trades every model's scores and every yardstick on **identical data, dates and trading rules**, then
computes:

- the performance measures of 3.8 for every account and research book;
- the paired comparisons and tests below (6.1 to 6.4);
- the Fama-French alphas and the replication check (3.9);
- the market-regime analysis (6.5);
- the cost sensitivity and break-even costs (3.11);
- the survivorship gap (3.10);
- what each model relied on (6.6);
- the share of financial firms in each model's picks (6.7);
- Monte Carlo simulations (6.8);
- Sharpe-ratio statistics and Sortino ratios (6.9).

### 6.1 Comparing two strategies: the paired monthly difference and the EWC t-test

Every comparison uses the monthly difference $`d_m = R^A_m - R^B_m`$, restricted to the months in which **both**
sides trade their own model (from the month after the later of their first own fits). Before that both portfolios
are the same baseline composite, so those months would only add zeros.

Monthly return differences are autocorrelated and their volatility changes over time, so the usual t-test is too
optimistic. The arena uses the **equal-weighted cosine (EWC)** long-run variance (Müller 2014; Lazarus, Lewis, Stock
and Watson 2018).

<details>
<summary><b>▸ Formulas</b>: the EWC t-statistic</summary>

```math
\Lambda_j = \sqrt{\frac{2}{T}}\ \sum_{t=1}^{T}\cos\!\Big(\frac{\pi j\,(t - \tfrac12)}{T}\Big)\,(d_t - \bar d), \qquad
\hat\Omega = \frac{1}{\nu}\sum_{j=1}^{\nu}\Lambda_j^2, \qquad
t_{\mathrm{EWC}} = \frac{\bar d}{\sqrt{\hat\Omega / T}} \ \sim\ t_{\nu}, \qquad
\nu = \max\big(2,\ \lfloor 0.4\,T^{2/3} \rfloor\big)
```

With about 116 months the test has 9 degrees of freedom.

</details>

The one-sided p-value for "A beats B" is $`P(t_\nu > t_{\mathrm{EWC}})`$;
the two-sided one is shown beside it for reference. At least 12 months are needed, and a result can be called
significant only with $`\nu \ge 4`$, i.e. at least 32 months. This is a minimum-evidence rule: with $`\nu`$ = 2 or 3
the p-value from $`t_\nu`$ is still valid, but the variance estimate rests on two or three numbers, and a short
sample cannot tell a lasting edge from a passing tilt (a 17-month practice comparison gave $`t_{\mathrm{EWC}} = 46`$
where the ordinary t was 4.6). A shorter test keeps its numbers, with a note; if its adjusted p is below 0.05 it
reads "too few months to call significant (fewer than 32)". For a regression (the Fama-French
alpha) the same cosine weights are applied to $`x_t e_t`$ inside the usual sandwich formula. On series of this length
the EWC test keeps its stated 5% error rate more closely than a Newey-West t-test (Lazarus, Lewis, Stock and Watson
2018).

### 6.2 How big an effect is still possible: bound and minimum detectable effect

A p-value above 0.05 means "not shown", not "no difference". So each test also reports

```math
\mathrm{se} = \Big\lvert \frac{\bar d}{t_{\mathrm{EWC}}} \Big\rvert, \qquad
\text{at least} = \bar d - t_{\nu,\,0.95}\ \mathrm{se}, \qquad
\text{up to} = \bar d + t_{\nu,\,0.95}\ \mathrm{se}, \qquad
\mathrm{MDE} = \big(q + t_{\nu,\,0.80}\big)\ \mathrm{se}
```

where $`q`$ is the critical value of the row's own 5% test: $`t_{\nu,\,0.95}`$ for a one-sided row and
$`t_{\nu,\,0.975}`$ for a two-sided one. Each end is a one-sided 95% bound (together a two-sided 90% interval): the effect is **at least** the first, and an effect **up to** the second remains possible; the arena's opening lines call the upper end the "bound". When the upper end is below zero, the row adds that even the most favourable reading of these months is a shortfall. The **minimum detectable effect** is the
smallest true monthly advantage the test would find 80% of the time. If the MDE is larger than any realistic edge, a
"not shown" result says little.

### 6.3 Many tests at once: families and the Holm adjustment

The arena runs dozens of tests; by chance some would look significant (Harvey, Liu and Zhu 2016). The judged tests
are grouped into **two question families and three secondary ones**, and the p-values are adjusted within each family by
Holm's method (Holm 1979):

```math
p_{(1)} \le p_{(2)} \le \dots \le p_{(m)}, \qquad
\tilde p_{(k)} = \min\Big(1,\ \max_{i \le k}\ (m - i + 1)\,p_{(i)}\Big)
```

This keeps the chance of any false alarm within a family at 5% or less, whatever the dependence between the tests.

| Family | Tests | Side | Role |
|---|---|---|---|
| `vs_spy` | every model (not `blend`) against `spy`, in the account after costs, on the model's own months | one-sided | main question |
| `vs_baseline` | every model (not `blend`) against `baseline`, in the account after costs, on the model's own months | one-sided | second question |
| `regime_confirmatory_spy` | is the advantage of `linear`, `forest` and `mlp` over `spy` the same across the regime windows? | regime test | secondary |
| `regime_confirmatory` | is the advantage of `linear`, `forest` and `mlp` over `baseline` the same across the regime windows? | regime test | secondary |
| `ff_alpha` | every model's Fama-French alpha (research book); the blend's alpha is shown only | two-sided | secondary |

Every other comparison is **exploratory**: the blend's, every comparison with `classic4`, the research-book and
two-sided versions of the main pairs, and the variants against their base models. It gets its numbers and a raw
p-value, no Holm adjustment and no verdict.

### 6.4 The two questions and the exploratory checks

- **The main question: does each model beat `spy`, after costs?** Each model gets one test against `spy`, in the
  account after costs, one-sided ("does it beat"): the monthly differences, the EWC t-test (6.1), and only the months
  after the model left the 4% start (its own-model months; SPY has no start, so only the model's counts). The
  p-values are Holm-adjusted within the family `vs_spy`. **A model's answer to the main question is the verdict of
  this one test.** The two-sided p-value is printed beside it for reference.
- **The second question: does each model beat `baseline`, after costs?** The same test with the same rules, on the
  months where both the model and the baseline trade their own model. It is judged on its own: Holm within its own
  family `vs_baseline`, its own verdicts. It is not part of the answer to the main question, and no rule combines the
  two answers.

`blend` gets the same two comparisons, printed beside the others with raw one-sided p-values, in no family and with no
verdict: it is part of neither question.

**When the questions were set, said plainly.** The tests were first fixed before any run on the real data
set, as two tests per model (against `baseline` and against `spy`, where a model answered yes only if both were
significant). Practice runs on real prices (made-up prices only for companies no longer listed) with made-up company
reports were then run. **After those practice runs had been run and read**, SPY was made the main
yardstick and the baseline became a second judged question. That choice was made knowing the practice results. No run
on the real company reports had been made. Like any question written in 2026 it was written by people who know how the
race years went, and the reports say so.

**Exploratory** checks get raw p-values only and no verdict: each variant against its base model, each model against
`baseline_present`, `blend` against `baseline` with financial firms removed from both, every comparison with
`classic4`, and the research-book and two-sided versions of the main pairs.

> [!IMPORTANT]
> A result is called **significant** only when its adjusted p-value is below 0.05 and, for an EWC test, it rests on
> at least 32 months ($`\nu \ge 4`$). A shorter test that clears 5% reads "too few months to call significant
> (fewer than 32)". Otherwise a result reads "not shown at 5% (an effect up to the bound remains possible)", never
> "no edge" or "no difference".

### 6.5 Market regimes: is the advantage steady or concentrated?

Each model's monthly advantage over a yardstick is split three ways:

- **Windows:** the COVID-19 crash and recovery (2020-02 to 2020-12), the 2022 rate-hike bear market (2022-01 to
  2022-10), and all other months. These windows are chosen after the fact.
- **Calendar years** (a partial first or last year with fewer than 6 months is merged into its neighbour).
- **Stress**, known on the decision date: the month after $`t`$ is "stress" if SPY's closing price (not adjusted for
  dividends) was at least 10% below its 252-day high at $`t`$, or the VIX closed at 30 or more; otherwise "calm".

For each regime: the months, the mean advantage and its Newey-West t (descriptive). Whether the means are **equal
across regimes** (those with at least 6 months) is tested with Welch's F, which allows different variances (Welch
1951). Its p-value comes from **circular shifts** of the monthly series, which keep its autocorrelation and volatility
clustering but break any link with the regimes.

<details>
<summary><b>▸ Formulas</b>: Welch's F and the circular-shift p-value</summary>

```math
w_k = \frac{n_k}{s_k^2}, \qquad
\bar d_w = \frac{\sum_k w_k\,\bar d_k}{\sum_k w_k}, \qquad
F = \frac{\frac{1}{K-1}\sum_k w_k\,(\bar d_k - \bar d_w)^2}{1 + \frac{2(K-2)}{K^2 - 1}\sum_k \frac{(1 - w_k / \sum_{k'} w_{k'})^2}{n_k - 1}}
```

For the p-value, the series is rotated by every $`s = 0, \dots, T-1`$ months with the regime labels held fixed:

```math
p = \frac{1}{T}\ \#\Big\{\, s \in \{0, \dots, T-1\} : F\big(\mathrm{roll}(d, s)\big) \ge F(d) \,\Big\}
```

Such a p-value can never be below $`1/T`$, so a Holm family of $`m`$ regime tests can only reach 0.05 if
$`m/T < 0.05`$; a family that could never reach significance is marked "not available" with the reason, and the arena runs on.

</details>

An advantage is flagged **concentrated** when the best calendar year holds more than half of a positive total, or
when leaving out one year turns the average to zero or below.

Regime pairs: every model against `spy`, `baseline` and `classic4`, `forest` and `mlp` also against `linear`, and each
variant against its base model.

Only the confirmatory test (`linear`, `forest` and `mlp`, by windows) is judged, as a secondary check, once against
each yardstick: against `spy` (family `regime_confirmatory_spy`) and against `baseline` (family `regime_confirmatory`),
each with its own floor ($`1/T`$) and its own Holm adjustment; every other regime pair is exploratory. The windows were chosen after the fact, and the report says so.

### 6.6 What the models relied on

**Out-of-sample permutation importance:** each model fitted at a re-tune is scored on the 12 following months, and one
feature (or one whole family, shuffled jointly) is shuffled among the stocks within each month:

```math
I_{g,m} = \mathrm{IC}_m(X) - \mathrm{IC}_m\big(X \text{ with the columns of } g \text{ shuffled within month } m\big)
```

(Breiman 2001; three shuffles averaged). The arena reports, per model, the mean importance of each family and feature with a **90% interval**, marking those
"not distinguishable from zero". For each importance the interval is the arena's own interval for an average: the mean
plus or minus the t quantile times the EWC standard error (6.1) of the monthly importances. It then measures how much
the models agree: the Spearman correlation between two models' importance vectors, with a circular block bootstrap
(12-month blocks, 2,000 draws: Efron 1979; Künsch 1989; Politis and Romano 1992) over the common months, whose bounds
are widened by the factor $`1/\sqrt{1 - L/T}`$ ($`L`$ = the block length, $`T`$ = the months) and cut to $`[-1, 1]`$,
and the overlap of their top-5 features. No interval is given from 12 months or fewer, or from one scored month: the
row says so. On pure noise, a 90% band for an importance holds the true value about 90% of the time at 13 months and
at 116 months, and the band for the agreement holds zero in at least 90% of cases for unrelated models. Shapley values
(Shapley 1953; Štrumbelj and Kononenko 2014; Lundberg and Lee 2017) are also computed for each model.

> **Why families first.** Shuffling one of the ten value ratios leaves nine near-copies to carry the signal, so
> per-feature importance splits a family's credit unevenly between a model that uses one ratio and a model that
> spreads across all ten. Shuffling the family as a block does not. Read every importance as "what the model used",
> not "what works in markets".

### 6.7 Financial firms

Banks and insurers lack 7 of the 25 features (3.2), so the equal-weight recipe rarely picks them. The arena reports
each model's share of financial firms in its picks against their share of the universe, and an exploratory test of
`blend` against `baseline` with financial firms removed from both.

### 6.8 Simulations

Two families of Monte Carlo simulations (1,000 each) show how much luck is in the results:

- **Trading simulations** re-trade each model's scores with noise that needs no hindsight: the fill day is the 1st,
  2nd or 3rd trading day after each decision (drawn at random), the cost per trade is drawn once per simulation
  between 5 and 15 bp, and each index member is unavailable in a month with probability 10%.
- **History simulations** rebuild other possible decades from this one by resampling each model's monthly returns in
  12-month blocks (a circular block bootstrap).

In each simulation every model gets the **same random draws**, so "A beat B in 63% of simulations" is a fair, paired
comparison. The summary gives the mean, its standard error ($`\mathrm{sd}/\sqrt{N}`$), the 5th, 50th and 95th
percentiles, the share of simulations that lose money and the share beating SPY and the baseline. Every simulated
account also records its Sharpe and Sortino ratios.

In the history simulations each model also gets a block-bootstrap p-value of its monthly edge, from the same draws,
against SPY (`p_boot_vs_spy`, Holm-adjusted over the models in `p_boot_holm_spy`) and against the baseline
(`p_boot_vs_base`, `p_boot_holm`). These are a cross-check: the verdicts are those of 6.4.

The history simulations need at least one finished month. The blend is outside both questions, so its bootstrap
p-values are shown raw, outside the Holm adjustment of the simulations.

### 6.9 Sharpe-ratio statistics

A Sharpe ratio measured over about ten years is itself an estimate with sampling error. Is a model's Sharpe ratio
really higher than the baseline's, or just lucky? And how much should it be discounted because several models were
tried? These statistics are report-only and exploratory: they form no Holm family and are never called significant.

Without the T-bill rate (`^IRX`) the ratios are computed on raw returns and the report says so. A model that never
left the 4% start is not counted as a trial of the deflated ratio.

| Statistic | The question it answers |
|---|---|
| Standard error and 90% interval (delta method) | how precise is one Sharpe ratio? |
| Difference test (Ledoit and Wolf 2008) | is model A's Sharpe ratio really higher than model B's? |
| Probabilistic Sharpe ratio, PSR(0) | how likely is the true Sharpe ratio to be above zero? |
| Deflated Sharpe ratio | is the best model's Sharpe ratio more than the luck of trying several models? |

> **Why these.** The leaderboard ranks the Sharpe ratios but says nothing about how sure the ranking is. The interval
> and the difference test answer "is it real?", in the same robust framework as every other test of the arena, and
> the deflated ratio answers "is it more than the luck of trying several models?" (Harvey, Liu and Zhu 2016 make the
> same point for factor research).

<details>
<summary><b>▸ Formulas</b>: the series and the uncertainty of one Sharpe ratio</summary>

**The series.** Monthly returns: each account in excess of the T-bill rate of the same month,
$`x_m = R_m - r_{f,m}`$ with $`r_{f,m} = \prod_{d \in m}(1 + r_{f,d}) - 1`$, and each research book's net return (no
risk-free rate). With $`\mu = \mathrm{mean}(x)`$, $`g = \mathrm{mean}(x^2)`$ and $`\sigma^2 = g - \mu^2`$,
the monthly Sharpe ratio is $`\widehat{SR} = \mu / \sigma`$, shown annualized as $`\sqrt{12}\,\widehat{SR}`$ (Lo 2002).

**Its uncertainty (delta method).** $`\widehat{SR}`$ is a smooth function of the two averages $`(\mu, g)`$, so its
standard error follows from their joint long-run covariance $`\Psi`$, estimated with the same EWC weights as every
other test (6.1), now applied to the two series $`(x_t,\ x_t^2)`$:

```math
\nabla = \Big(\frac{g}{\sigma^3},\ -\frac{\mu}{2\,\sigma^3}\Big), \qquad
\mathrm{se}(\widehat{SR}) = \sqrt{\frac{\nabla^\top \Psi\, \nabla}{T}}, \qquad
\Psi = \frac{1}{\nu}\sum_{j=1}^{\nu}\Lambda_j\Lambda_j^\top,\quad
\Lambda_j = \sqrt{\frac{2}{T}}\sum_{t=1}^{T}\cos\!\Big(\frac{\pi j\,(t - \tfrac12)}{T}\Big)\begin{pmatrix} x_t - \mu \\ x_t^2 - g\end{pmatrix}
```

The 90% interval is $`\widehat{SR} \pm t_{\nu,\,0.95}\,\mathrm{se}`$. For independent normal months the standard error
reduces to Lo's (2002) $`\sqrt{(1 + SR^2/2)/T}`$; the EWC version also allows for months that are correlated over time.

</details>

<details>
<summary><b>▸ Formulas</b>: comparing the Sharpe ratios of two strategies</summary>

**Two strategies (Ledoit and Wolf 2008).** On the months where both trade their own model, the difference
$`\Delta = \widehat{SR}_A - \widehat{SR}_B`$ is a function of four averages $`(\mu_A, \mu_B, g_A, g_B)`$:

```math
\nabla = \Big(\frac{g_A}{\sigma_A^3},\ -\frac{g_B}{\sigma_B^3},\ -\frac{\mu_A}{2\,\sigma_A^3},\ \frac{\mu_B}{2\,\sigma_B^3}\Big),
\qquad
t = \frac{\Delta}{\sqrt{\nabla^\top \Psi\, \nabla / T}} \ \sim\ t_{\nu}
```

with $`\Psi`$ the EWC long-run covariance of $`(x_{A,t},\ x_{B,t},\ x_{A,t}^2,\ x_{B,t}^2)`$. Because both Sharpe ratios
come from the same months, their common market moves cancel in the test. Each model is compared with `baseline`, in
the account and in the research book; the arena reports $`\Delta`$ (annualized), its 90% interval, $`t`$ and the
two-sided p-value.

</details>

<details>
<summary><b>▸ Formulas</b>: the probabilistic and deflated Sharpe ratios</summary>

**Probabilistic Sharpe ratio (Bailey and López de Prado 2012).** The probability that the true Sharpe ratio is above a
benchmark $`SR^{*}`$, allowing for skewness $`\gamma_3`$ and kurtosis $`\gamma_4`$ (fat tails make a high Sharpe ratio
less certain):

```math
\mathrm{PSR}(SR^{*}) = \Phi\!\left(\frac{(\widehat{SR} - SR^{*})\,\sqrt{T - 1}}{\sqrt{1 - \gamma_3\,\widehat{SR} + \frac{\gamma_4 - 1}{4}\,\widehat{SR}^2}}\right)
```

with monthly (not annualized) Sharpe ratios. The arena reports $`\mathrm{PSR}(0)`$, the probability of a positive true
Sharpe ratio.

**Deflated Sharpe ratio (Bailey and López de Prado 2014).** When the best of $`N`$ models is singled out, some of its
Sharpe ratio is luck. The Sharpe ratio the best of $`N`$ skill-less models would be expected to show is

```math
SR_0 = \sqrt{V}\,\Big[(1 - \gamma)\,\Phi^{-1}\Big(1 - \frac{1}{N}\Big) + \gamma\,\Phi^{-1}\Big(1 - \frac{1}{N e}\Big)\Big]
```

with $`V`$ the variance of the $`N`$ models' Sharpe ratios and $`\gamma \approx 0.5772`$ Euler's constant. The deflated
Sharpe ratio is $`\mathrm{DSR} = \mathrm{PSR}(SR_0)`$: the probability that the model's true Sharpe ratio beats what
luck alone would produce. Here the $`N`$ trials are the book's model racers (every model and `blend`, not the
yardsticks).

</details>

<details>
<summary><b>▸ Read with care</b>: the limits of these statistics</summary>

- *Approximate.* In simulations of 116 months the 90% interval covers the true Sharpe ratio about 90% of the time and
  the difference test rejects a true "no difference" about 5% of the time, for independent, autocorrelated, fat-tailed
  and skewed months. With strong volatility clustering and a high Sharpe ratio the interval is too narrow (about 85%
  coverage).
- *Annualizing.* Multiplying by $`\sqrt{12}`$ assumes independent months. With first-order autocorrelation $`\rho_1`$
  of 0.1, 0.2 or 0.3 it overstates the annual figures by about 10%, 20% or 33% (Lo 2002), so the table also shows each
  series' $`\rho_1`$ (`ac1`). The t-statistics and p-values do not depend on it.
- *Sortino, daily or monthly.* The downside deviation does not scale with the square root of time, so the monthly
  Sortino ratio of these statistics (`sortino_monthly`) is not comparable with the account's daily one on the
  leaderboard and is usually well above it.
- *Short samples.* The EWC weights need enough months: the difference test uses four moment series and is reported
  only from four cosine terms on ($`\nu \ge 4`$, about 32 months); below that, and for any series under 12 months, the
  numbers are shown as not available.
- *PSR* assumes independent months; with autocorrelated months it is too high, so the interval comes first. It is one
  minus a one-sided p-value, not a probability in the everyday sense.
- *DSR* counts only the models in the race: settings tried and dropped earlier are also trials and are not counted.
  It is meant for the best model, $`SR_0`$ from a few models is noisy, and on the account the no-skill benchmark is
  cash, so the market's premium counts; skill against the baseline is the difference test.
- *Power is low:* a high p-value does not mean the two Sharpe ratios are equal.

</details>

<p align="right"><a href="#contents">↑ Contents</a></p>

---

## 7. Model parameters

| Parameter | Value |
|---|---|
| Decisions | monthly, at each month-end trading day, from 2016-10-31 to 2026-09-30; money invested from 2016-11-01 to 2026-10-30 |
| Starting capital | USD 1,000,000 |
| Portfolio | top 20% by score, at least 20 names, equal weights, next-day open |
| Trading cost | 10 bp one way; sensitivity at 0, 10 and 50 bp |
| Validation folds | up to 3 folds × 12 months, 1-month gap, at least 36 training months |
| Importance intervals | 90%, 12-month blocks, 2,000 bootstrap draws |
| Simulations | 1,000 per family; fill day 1–3; cost 5–15 bp; 10% unavailable; 12-month blocks |
| Sharpe statistics | monthly series; 90% intervals; EWC with $`\nu = \lfloor 0.4\,T^{2/3}\rfloor`$ (9 for about 116 months); at least 12 months |

| Model | Refit | Re-tune | Search space | Tried per re-tune |
|---|---|---|---|---|
| `linear` | 1 month | 12 months | {Lasso, Ridge} × 20 penalties × {equal, 36-month half-life} | all 80 |
| `forest` | 3 months | 12 months | depth {3, 5, 8} × leaf {100, 300, 1000} × features {0.33, 0.5} × half-life | 8 of 36 + last winner |
| `forest_gb` | 3 months | 12 months | rate {0.03, 0.1} × rounds {100, 300} × leaves {15, 31} × leaf {100, 400} × L2 {0, 1} × half-life | 8 of 64 + last winner |
| `mlp`, `mlp_regime` | 3 months | 12 months | hidden (1024, 1024) × dropout {0.1, 0.3} × rate {0.001, 0.0003} × half-life | 6 of 8 + last winner |

<p align="right"><a href="#contents">↑ Contents</a></p>

---

## 8. Where each model is in the code

| File | Model | Main pieces |
|---|---|---|
| `models/baseline_composite.py` | `baseline` (5.1) | `BaselineComposite` |
| `models/linear_lasso_ridge.py` | `linear` (5.2) | `LinearRacer`, the selection rules `RULES` and `pick` |
| `models/linear_solvers.py` | Ridge and Lasso solvers (5.2) | `ridge_fit`, `ridge_path`, `lasso_path`, `lasso_alpha_max` |
| `models/random_forest.py` | `forest` and its interaction maps (5.3) | `ForestRacer`, `interaction_tables`, `null_interactions` |
| `models/boosted_trees.py` | `forest_gb` (5.4) | `BoostedRacer` |
| `models/mlp_net.py` | `mlp` (5.5) | `Net`, `train_net` (with the weights to start from), `stage2_epochs`, `start_floor`, `seed_dispersion`, `MLPRacer` |
| `models/hedge.py` | the cash and SPY hedge of `mlp` and `mlp_regime` (5.5) | `even_split`, `both_equal_p`, `rule_values`, `mood_now`, `exposure_row` |
| `models/regime.py` | the hidden Markov model (5.6) | `fit_hmm`, `filtered_stress_prob`, `fit_stress`, `hmm_diagnostics` |
| `models/mlp_regime.py` | `mlp_regime` (5.6) | `MLPRegimeRacer` |
| `arena.py` | `blend` and the arena's statistics (5.7, 6) | `make_blend`, `survivorship_gap`, `ff_alphas`, `diff_row`, `ewc_bound`, `too_short`, `adjust`, `regime_pairs`, `importance_comparison`, `break_even_rows`, `compounded_break_even`, `monthly_rf`, `arena_sharpe`, `run_arena` |

The shared formulas these files use (the account and its Sharpe and Sortino ratios, the time-ordered folds and
the rank IC, the statistical tests, the regime tests, the importance measures, the Sharpe-ratio statistics and the
simulations) belong to the study's shared library, which is not part of this repository; sections 3 to 6 write
every one of them out.

<p align="right"><a href="#contents">↑ Contents</a></p>

---

## 9. Glossary

| Term | Meaning |
|---|---|
| Factor | a stock characteristic that has been linked to future returns |
| Feature | one of the 25 numbers the models see for each stock each month |
| Percentile rank | position within the month's stocks, from 0 (lowest) to 1 (highest) |
| Decision date | the last trading day of a month, after the close |
| Refit / re-tune | retrain a model / choose its settings again |
| Walk-forward | train on the past, predict the next month, step forward, repeat |
| Fold, embargo | a block of past months held back to score settings; a gap month between training and scoring |
| Rank IC | the rank correlation, within one month, between the stocks' scores and their next-month returns |
| One-standard-error rule | among settings within one standard error of the best score, take the simplest |
| Seed | the starting point of a model's random numbers |
| Warm start | starting a retraining from the weights of the last one and going on learning with the months that have become known since |
| Hedge | selling SPY short against part of the stock holdings so that the account moves less with the market |
| Net short | holding less in stocks than has been sold short |
| Yardstick | a simple strategy the models are compared with |
| Alpha | the part of a return that known factors do not explain |
| p-value | how surprising the result would be if there were no real difference |
| Holm adjustment | a correction that keeps false alarms in check when many tests are run |
| EWC test | a t-test built for monthly series that are correlated over time |
| Block bootstrap | resampling a series in blocks (here 12 months) so patterns within a year stay together |
| Sharpe ratio | average return above cash divided by its volatility, per year |
| Sortino ratio | like the Sharpe ratio, but only the losing periods count as risk |
| Probabilistic Sharpe ratio | the probability that a strategy's true Sharpe ratio is above a benchmark (here 0) |
| Deflated Sharpe ratio | the same probability against the Sharpe ratio the best of several skill-less models would show by luck |
| Delta method | the standard error of a function of averages, from its slope and the averages' covariance |
| Survivorship bias | studying only companies that still exist, which makes the past look better |
| Look-ahead bias | using information that was not yet public on the decision date |

<p align="right"><a href="#contents">↑ Contents</a></p>

---

## 10. References

The references are grouped by topic; click a topic to open its list. The links mean:

- **publisher**: the official version, often behind a paywall;
- **free**: the full published text, free to read;
- **free draft**: a free working paper, preprint or author's version, which can differ slightly from the published
  text;
- **find in a library**: searches WorldCat for the book.

Links checked on 23 November 2026.

<details>
<summary><b>Factors and asset pricing</b></summary>

- Ang, A., R. J. Hodrick, Y. Xing and X. Zhang (2006). The cross-section of volatility and expected returns. *Journal of Finance* 61(1). — low volatility. [publisher](https://doi.org/10.1111/j.1540-6261.2006.00836.x) · [free draft](https://www.nber.org/system/files/working_papers/w10852/w10852.pdf)
- Banz, R. W. (1981). The relationship between return and market value of common stocks. *Journal of Financial Economics* 9(1). — size. [publisher](https://doi.org/10.1016/0304-405X%2881%2990018-0)
- Basu, S. (1977). Investment performance of common stocks in relation to their price-earnings ratios. *Journal of Finance* 32(3). — value (earnings yield). [publisher](https://doi.org/10.1111/j.1540-6261.1977.tb01979.x)
- Black, F., M. C. Jensen and M. Scholes (1972). The capital asset pricing model: some empirical tests. In M. C. Jensen (ed.), *Studies in the Theory of Capital Markets*. Praeger. — low beta. [free on SSRN](https://papers.ssrn.com/abstract=908569)
- Boudoukh, J., R. Michaely, M. Richardson and M. R. Roberts (2007). On the importance of measuring payout yield. *Journal of Finance* 62(2). — net payout yield. [publisher](https://doi.org/10.1111/j.1540-6261.2007.01226.x) · [free](https://web.archive.org/web/20181222191140/http://finance.wharton.upenn.edu/~mrrobert/resources/Publications/PayoutPredJF2007.pdf)
- Carhart, M. M. (1997). On persistence in mutual fund performance. *Journal of Finance* 52(1). — the momentum factor in the alpha regression. [publisher](https://doi.org/10.1111/j.1540-6261.1997.tb03808.x)
- Cooper, M. J., H. Gulen and M. J. Schill (2008). Asset growth and the cross-section of stock returns. *Journal of Finance* 63(4). — asset growth. [publisher](https://doi.org/10.1111/j.1540-6261.2008.01370.x) · [free draft](https://papers.ssrn.com/abstract=760967)
- Datar, V. T., N. Y. Naik and R. Radcliffe (1998). Liquidity and stock returns: an alternative test. *Journal of Financial Markets* 1(2). — share turnover. [publisher](https://doi.org/10.1016/S1386-4181%2897%2900004-9)
- Fama, E. F. and K. R. French (1992). The cross-section of expected stock returns. *Journal of Finance* 47(2). — size, book-to-market, quintile sorts. [publisher](https://doi.org/10.1111/j.1540-6261.1992.tb04398.x)
- Fama, E. F. and K. R. French (1993). Common risk factors in the returns on stocks and bonds. *Journal of Financial Economics* 33(1). — SMB and HML. [publisher](https://doi.org/10.1016/0304-405X%2893%2990023-5)
- Fama, E. F. and K. R. French (2015). A five-factor asset pricing model. *Journal of Financial Economics* 116(1). — RMW, CMA and the alpha regression. [publisher](https://doi.org/10.1016/j.jfineco.2014.10.010) · [free draft](https://papers.ssrn.com/abstract=2287202)
- Fama, E. F. and J. D. MacBeth (1973). Risk, return, and equilibrium: empirical tests. *Journal of Political Economy* 81(3). — month-by-month cross-sections. [publisher](https://doi.org/10.1086/260061)
- Frazzini, A. and L. H. Pedersen (2014). Betting against beta. *Journal of Financial Economics* 111(1). — low beta. [publisher](https://doi.org/10.1016/j.jfineco.2013.10.005) · [free](https://research-api.cbs.dk/ws/portalfiles/portal/60082899/lasse_heje_pedersen_et_al_betting_against_beta_publishersversion.pdf)
- Gu, S., B. Kelly and D. Xiu (2020). Empirical asset pricing via machine learning. *Review of Financial Studies* 33(5). — the model families and walk-forward evaluation. [publisher](https://doi.org/10.1093/rfs/hhaa009) · [free](https://dachxiu.chicagobooth.edu/download/ML.pdf)
- Haugen, R. A. and N. L. Baker (1996). Commonality in the determinants of expected stock returns. *Journal of Financial Economics* 41(3). — many characteristics at once; low risk. [publisher](https://doi.org/10.1016/0304-405X%2895%2900868-F)
- Jegadeesh, N. (1990). Evidence of predictable behavior of security returns. *Journal of Finance* 45(3). — short-term reversal; why momentum skips the last month. [publisher](https://doi.org/10.1111/j.1540-6261.1990.tb05110.x)
- Jegadeesh, N. and S. Titman (1993). Returns to buying winners and selling losers. *Journal of Finance* 48(1). — momentum. [publisher](https://doi.org/10.1111/j.1540-6261.1993.tb04702.x)
- Lakonishok, J., A. Shleifer and R. W. Vishny (1994). Contrarian investment, extrapolation, and risk. *Journal of Finance* 49(5). — value ratios and growth. [publisher](https://doi.org/10.1111/j.1540-6261.1994.tb04772.x) · [free](https://dash.harvard.edu/server/api/core/bitstreams/7312037d-dcb8-6bd4-e053-0100007fdf3b/content)
- Lehmann, B. N. (1990). Fads, martingales, and market efficiency. *Quarterly Journal of Economics* 105(1). — short-term reversal. [publisher](https://doi.org/10.2307/2937816) · [free draft](https://www.nber.org/system/files/working_papers/w2533/w2533.pdf)
- Novy-Marx, R. (2013). The other side of value: the gross profitability premium. *Journal of Financial Economics* 108(1). — gross profitability. [publisher](https://doi.org/10.1016/j.jfineco.2013.01.003) · [free draft](https://mysimon.rochester.edu/novy-marx/research/OSoV.pdf)
- Sharpe, W. F. (1964). Capital asset prices: a theory of market equilibrium under conditions of risk. *Journal of Finance* 19(3). — beta. [publisher](https://doi.org/10.1111/j.1540-6261.1964.tb02865.x)

</details>

<details>
<summary><b>Portfolio evaluation, costs and testing many strategies</b></summary>

- Brown, S. J., W. Goetzmann, R. G. Ibbotson and S. A. Ross (1992). Survivorship bias in performance studies. *Review of Financial Studies* 5(4). [publisher](https://doi.org/10.1093/rfs/5.4.553)
- Grinold, R. C. and R. N. Kahn (2000). *Active Portfolio Management*, 2nd ed. McGraw-Hill. — IC, the fundamental law and the information ratio. [find in a library](https://search.worldcat.org/search?q=bn:9780070248823)
- Grundy, B. D. and J. S. Martin (2001). Understanding the nature of the risks and the source of the rewards to momentum investing. *Review of Financial Studies* 14(1). — break-even costs. [publisher](https://doi.org/10.1093/rfs/14.1.29) · [free draft](https://rodneywhitecenter.wharton.upenn.edu/wp-content/uploads/2014/04/9813.pdf)
- Harvey, C. R., Y. Liu and H. Zhu (2016). … and the cross-section of expected returns. *Review of Financial Studies* 29(1). — multiple testing in finance. [publisher](https://doi.org/10.1093/rfs/hhv059) · [free](https://people.duke.edu/~charvey/Research/Published_Papers/P118_and_the_cross.PDF)
- López de Prado, M. (2018). *Advances in Financial Machine Learning*. Wiley. — the embargo between training and validation. [find in a library](https://search.worldcat.org/search?q=bn:9781119482086)
- Novy-Marx, R. and M. Velikov (2016). A taxonomy of anomalies and their trading costs. *Review of Financial Studies* 29(1). — break-even costs. [publisher](https://doi.org/10.1093/rfs/hhv063) · [free draft](https://mysimon.rochester.edu/novy-marx/research/ToAatTC.pdf)
- Sharpe, W. F. (1966). Mutual fund performance. *Journal of Business* 39(1); and (1994). The Sharpe ratio. *Journal of Portfolio Management* 21(1). 1966: [publisher](https://doi.org/10.1086/294846) · [free](https://web.stanford.edu/~wfsharpe/art/mfp.pdf); 1994: [publisher](https://doi.org/10.3905/jpm.1994.409501) · [free](https://web.stanford.edu/~wfsharpe/art/sr/sr.htm)
- Sortino, F. A. and L. N. Price (1994). Performance measurement in a downside risk framework. *Journal of Investing* 3(3). — the Sortino ratio. [publisher](https://doi.org/10.3905/joi.3.3.59)

</details>

<details>
<summary><b>Sharpe-ratio statistics</b></summary>

- Bailey, D. H. and M. López de Prado (2012). The Sharpe ratio efficient frontier. *Journal of Risk* 15(2). — the probabilistic Sharpe ratio. [publisher](https://doi.org/10.21314/JOR.2012.255) · [free draft](https://www.davidhbailey.com/dhbpapers/sharpe-frontier.pdf)
- Bailey, D. H. and M. López de Prado (2014). The deflated Sharpe ratio: correcting for selection bias, backtest overfitting and non-normality. *Journal of Portfolio Management* 40(5). [publisher](https://doi.org/10.3905/jpm.2014.40.5.094) · [free draft](https://www.davidhbailey.com/dhbpapers/deflated-sharpe.pdf)
- Ledoit, O. and M. Wolf (2008). Robust performance hypothesis testing with the Sharpe ratio. *Journal of Empirical Finance* 15(5). — the test between two Sharpe ratios. [publisher](https://doi.org/10.1016/j.jempfin.2008.03.002) · [free](https://www.econ.uzh.ch/dam/jcr:ffffffff-935a-b0d6-0000-00007214c2bc/jef_2008pdf.pdf)
- Lo, A. W. (2002). The statistics of Sharpe ratios. *Financial Analysts Journal* 58(4). — the standard error of a Sharpe ratio and its annualization. [publisher](https://doi.org/10.2469/faj.v58.n4.2453)

</details>

<details>
<summary><b>Machine learning</b></summary>

- Bergstra, J. and Y. Bengio (2012). Random search for hyper-parameter optimization. *Journal of Machine Learning Research* 13. [free](https://www.jmlr.org/papers/volume13/bergstra12a/bergstra12a.pdf)
- Breiman, L. (1996). Bagging predictors. *Machine Learning* 24(2). [publisher](https://doi.org/10.1007/BF00058655) · [free draft](https://www.stat.berkeley.edu/~breiman/bagging.pdf)
- Breiman, L. (2001). Random forests. *Machine Learning* 45(1). — the forest and permutation importance. [publisher](https://doi.org/10.1023/A:1010933404324) · [free draft](https://www.stat.berkeley.edu/~breiman/randomforest2001.pdf)
- Breiman, L., J. H. Friedman, R. A. Olshen and C. J. Stone (1984). *Classification and Regression Trees*. Wadsworth. — regression trees and the one-standard-error rule. [publisher](https://doi.org/10.1201/9781315139470)
- Chen, T. and C. Guestrin (2016). XGBoost: a scalable tree boosting system. *Proceedings of KDD 2016*. [publisher](https://doi.org/10.1145/2939672.2939785) · [free draft](https://arxiv.org/abs/1603.02754)
- Elfwing, S., E. Uchibe and K. Doya (2018). Sigmoid-weighted linear units for neural network function approximation in reinforcement learning. *Neural Networks* 107. — the SiLU unit. [publisher](https://doi.org/10.1016/j.neunet.2017.12.012) · [free draft](https://arxiv.org/abs/1702.03118)
- Friedman, J. H. (2001). Greedy function approximation: a gradient boosting machine. *Annals of Statistics* 29(5). — boosting and partial dependence. [publisher](https://doi.org/10.1214/aos/1013203451)
- Friedman, J., T. Hastie and R. Tibshirani (2010). Regularization paths for generalized linear models via coordinate descent. *Journal of Statistical Software* 33(1). — the Lasso path. [free](https://doi.org/10.18637/jss.v033.i01)
- Hansen, L. K. and P. Salamon (1990). Neural network ensembles. *IEEE Transactions on Pattern Analysis and Machine Intelligence* 12(10). — averaging over seeds. [publisher](https://doi.org/10.1109/34.58871) · [free scan](https://www2.imm.dtu.dk/pubdb/edoc/imm4833.pdf)
- Hastie, T., R. Tibshirani and J. Friedman (2009). *The Elements of Statistical Learning*, 2nd ed. Springer. [publisher](https://doi.org/10.1007/978-0-387-84858-7) · [free from the authors](https://hastie.su.domains/ElemStatLearn/download.html)
- Hendrycks, D. and K. Gimpel (2016). Gaussian error linear units (GELUs). arXiv:1606.08415. — defines $`x\,\sigma(x)`$ (SiLU). [free](https://arxiv.org/abs/1606.08415)
- Hoerl, A. E. and R. W. Kennard (1970). Ridge regression: biased estimation for nonorthogonal problems. *Technometrics* 12(1). [publisher](https://doi.org/10.1080/00401706.1970.10488634)
- Ke, G. et al. (2017). LightGBM: a highly efficient gradient boosting decision tree. *Advances in Neural Information Processing Systems* 30. — the histogram method. [free](https://proceedings.neurips.cc/paper_files/paper/2017/file/6449f44a102fde848669bdd9eb6b76fa-Paper.pdf)
- Kingma, D. P. and J. Ba (2015). Adam: a method for stochastic optimization. *ICLR 2015*. [free](https://arxiv.org/abs/1412.6980)
- Liaw, A. and M. Wiener (2002). Classification and regression by randomForest. *R News* 2(3). — the features-per-split setting. [free](https://cran.r-project.org/doc/Rnews/Rnews_2002-3.pdf)
- Prechelt, L. (1998). Early stopping — but when? In G. B. Orr and K.-R. Müller (eds.), *Neural Networks: Tricks of the Trade*. Springer. [publisher](https://doi.org/10.1007/3-540-49430-8_3) · [free draft](https://publikationen.bibliothek.kit.edu/7498/1832)
- Srivastava, N., G. Hinton, A. Krizhevsky, I. Sutskever and R. Salakhutdinov (2014). Dropout: a simple way to prevent neural networks from overfitting. *Journal of Machine Learning Research* 15. [free](https://www.jmlr.org/papers/volume15/srivastava14a/srivastava14a.pdf)
- Tibshirani, R. (1996). Regression shrinkage and selection via the lasso. *Journal of the Royal Statistical Society B* 58(1). [publisher](https://doi.org/10.1111/j.2517-6161.1996.tb02080.x)
- Zou, H. and T. Hastie (2005). Regularization and variable selection via the elastic net. *Journal of the Royal Statistical Society B* 67(2). — Lasso with correlated features. [publisher](https://doi.org/10.1111/j.1467-9868.2005.00503.x) · [free](https://hastie.su.domains/Papers/B67.2%20%282005%29%20301-320%20Zou%20%26%20Hastie.pdf)

</details>

<details>
<summary><b>Market regimes</b></summary>

- Baum, L. E., T. Petrie, G. Soules and N. Weiss (1970). A maximization technique occurring in the statistical analysis of probabilistic functions of Markov chains. *Annals of Mathematical Statistics* 41(1). [publisher](https://doi.org/10.1214/aoms/1177697196)
- Hamilton, J. D. (1989). A new approach to the economic analysis of nonstationary time series and the business cycle. *Econometrica* 57(2). [publisher](https://doi.org/10.2307/1912559)
- Rabiner, L. R. (1989). A tutorial on hidden Markov models and selected applications in speech recognition. *Proceedings of the IEEE* 77(2). — the forward algorithm and Baum-Welch. [publisher](https://doi.org/10.1109/5.18626)

</details>

<details>
<summary><b>Statistics</b></summary>

- Efron, B. (1979). Bootstrap methods: another look at the jackknife. *Annals of Statistics* 7(1). [publisher](https://doi.org/10.1214/aos/1176344552)
- Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics* 6(2). [publisher](https://www.jstor.org/stable/4615733)
- Künsch, H. R. (1989). The jackknife and the bootstrap for general stationary observations. *Annals of Statistics* 17(3). [publisher](https://doi.org/10.1214/aos/1176347265)
- Lazarus, E., D. J. Lewis, J. H. Stock and M. W. Watson (2018). HAR inference: recommendations for practice. *Journal of Business & Economic Statistics* 36(4). — the EWC test and its degrees of freedom. [publisher](https://doi.org/10.1080/07350015.2018.1506926) · [free draft](https://discovery.ucl.ac.uk/10160486/1/har_JBES_v8.pdf)
- Müller, U. K. (2014). HAC corrections for strongly autocorrelated time series. *Journal of Business & Economic Statistics* 32(3). [publisher](https://doi.org/10.1080/07350015.2014.931238) · [free](https://www.princeton.edu/~umueller/HACtest.pdf)
- Newey, W. K. and K. D. West (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. *Econometrica* 55(3). [publisher](https://doi.org/10.2307/1913610) · [free draft](https://www.nber.org/system/files/working_papers/t0055/t0055.pdf)
- Politis, D. N. and J. P. Romano (1992). A circular block-resampling procedure for stationary data. In R. LePage and L. Billard (eds.), *Exploring the Limits of Bootstrap*. Wiley. [find in a library](https://search.worldcat.org/search?q=bn:9780471536314)
- Spearman, C. (1904). The proof and measurement of association between two things. *American Journal of Psychology* 15(1). [publisher](https://doi.org/10.2307/1412159) · [free (2010 reprint)](https://academic.oup.com/ije/article/39/5/1137/803271)
- Welch, B. L. (1951). On the comparison of several mean values: an alternative approach. *Biometrika* 38(3/4). [publisher](https://doi.org/10.1093/biomet/38.3-4.330)

</details>

<details>
<summary><b>Explaining models</b></summary>

- Lundberg, S. M. and S.-I. Lee (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems* 30. [free](https://proceedings.neurips.cc/paper_files/paper/2017/file/8a20a8621978632d76c43dfd28b67767-Paper.pdf)
- Shapley, L. S. (1953). A value for n-person games. In H. W. Kuhn and A. W. Tucker (eds.), *Contributions to the Theory of Games II*. Princeton University Press. [publisher](https://doi.org/10.1515/9781400881970-018) · [free draft](https://www.rand.org/pubs/papers/P295.html)
- Štrumbelj, E. and I. Kononenko (2014). Explaining prediction models and individual predictions with feature contributions. *Knowledge and Information Systems* 41(3). — sampled Shapley values. [publisher](https://doi.org/10.1007/s10115-013-0679-x)

</details>

<p align="right"><a href="#contents">↑ Contents</a></p>
