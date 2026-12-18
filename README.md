# Promotion Effectiveness & Marketing Mix Model

**A marketing mix model (MMM) with adstock and saturation effects that separates baseline sales from promotional
uplift, measures ROI for TV, digital, in-store promotion and price discounts, and reallocates the budget with a
constrained optimiser. Because the data is simulated with known true effects, the model is checked against the
truth.**

`Python` `statsmodels (OLS, HAC errors)` `SciPy (differential evolution, SLSQP)` `Excel (openpyxl)` `PowerPoint (python-pptx)`

> **About the data:** the weekly sales and spend data is **simulated** by `src/mmm/simulate.py` (seed 42) from
> known "true" parameters in `src/mmm/config.py`. This is deliberate: with real data you never know the true ROI,
> so you cannot tell whether a model is right. Here the fitted model can be checked against the answer.
> It does not describe any real company.

## Business questions

1. How much of weekly sales is **baseline** (would happen anyway) and how much is **uplift** from media and promotions?
2. What is the **ROI** of each lever: TV, digital, in-store promotion, price discounts?
3. If the budget stays the same, **how should it be split** across channels? What happens if it goes up or down?
4. What are the **trade-offs** between growing sales volume and short-term profit?

## Outputs

| Output | File |
|---|---|
| Stakeholder deck (9 slides: findings, ROI, reallocation, trade-offs, caveats) | [`outputs/deck/mmm_budget_tradeoffs.pptx`](outputs/deck/mmm_budget_tradeoffs.pptx) |
| Excel results (model summary, coefficients, recovery check, ROI, scenarios, frontier, curves, decomposition) | [`outputs/excel/mmm_results.xlsx`](outputs/excel/mmm_results.xlsx) |
| Charts | [`outputs/charts/`](outputs/charts/) |
| Result tables as CSV | [`outputs/`](outputs/) |
| Model input data and the hidden ground truth | [`data/`](data/) |

## Approach

### 1. Simulated data (156 weeks, 2023 to 2025, HKD thousands)

`sales = baseline + sum of channel effects + noise`, with

- **Baseline:** intercept + trend + annual seasonality + Chinese New Year and Christmas lifts.
- **Channel effect:** `beta x hill(adstock(spend, decay), K, S)`.
- **Spend patterns** follow how retailers buy media: TV in 3 to 5 week flights, digital as campaign bursts on top of
  a low always-on level (with some dark weeks), in-store promotion and price discounts around trading events.

| Channel | True decay | True half-saturation K | True shape S | True max weekly effect |
|---|---|---|---|---|
| TV | 0.60 | 260 | 1.6 | 380 |
| Digital (search + social) | 0.30 | 90 | 1.2 | 360 |
| In-store promotion | 0.10 | 60 | 1.0 | 260 |
| Price discount (markdown) | 0.20 | 160 | 1.4 | 260 |

### 2. Transforms

- **Geometric adstock** (carry-over): `a_t = spend_t + decay x a_(t-1)`. One HKD of spend eventually delivers
  `1 / (1 - decay)` units of pressure, spread over the following weeks.
- **Hill saturation** (diminishing returns): `hill(a) = a^S / (a^S + K^S)`. `K` is the pressure that gives half the
  maximum effect; `S > 1` gives an S-curve (slow start), `S <= 1` a concave curve.

### 3. Regression

```
sales_t = b0 + b1 trend + 2 Fourier pairs (seasonality) + b_cny CNY + b_xmas Xmas
          + sum_c beta_c hill(adstock(spend_c, decay_c), K_c, S_c) + e_t
```

The 12 transform parameters are non-linear; everything else is linear. For each candidate set of transform
parameters the linear part is solved exactly by least squares, so a global optimiser (SciPy differential evolution)
only searches the 12 transform parameters. The final model is refitted with **statsmodels OLS** using Newey-West (HAC)
standard errors. Half-saturation points are constrained to 0.5x to 3x the channel's mean adstocked spend (see
"What went wrong first" below).

### 4. Validation

- **Holdout:** fitted on the first 130 weeks, tested on the last 26.
- **Recovery check:** fitted parameters, contributions and ROIs compared with the true values.
- **Robustness:** the whole simulate-and-fit loop repeated on 5 independent datasets (`scripts/recovery_study.py`).

### 5. Budget optimisation

Each channel's **steady-state response** to a constant weekly spend `x` is `beta x hill(x / (1 - decay), K, S)`.
SciPy **SLSQP** maximises total predicted uplift subject to `sum(spend) = budget` and per-channel guardrails
(for example +/-30% of current spend, because a stakeholder will not accept cutting a channel to zero on one model).
The recommended mixes are then evaluated on the **true** response curves to check they really help.

## Results

### Model fit

| Metric | Value |
|---|---|
| Train R-squared (first 130 weeks) | 0.969 |
| Holdout MAPE (last 26 weeks) | **0.9%** (holdout R-squared 0.98) |
| Full-period R-squared / MAPE | 0.975 / 1.0% |
| Durbin-Watson | 2.10 (no residual autocorrelation) |

![Actual vs fitted](outputs/charts/actual_vs_fitted.png)

### Baseline vs uplift

**84% of sales is baseline; the four levers drive 16.1%.**

![Baseline vs uplift](outputs/charts/baseline_vs_uplift.png)

### Channel ROI (last 52 weeks)

| Channel | ROI (model) | ROI (true) | Profit ROI (model) | Marginal ROI (model) |
|---|---|---|---|---|
| TV | 1.45 | 1.63 | -56% | 1.98 |
| Digital (search + social) | 3.47 | 2.57 | +4% | 1.63 |
| In-store promotion | 2.28 | 2.18 | -32% | 1.70 |
| Price discount (markdown) | 0.95 | 0.94 | -71% | 1.24 |

ROI = incremental sales / spend. Profit ROI = ROI x 30% gross margin - 1. Marginal ROI = sales from the next HKD 1
at today's spend level, which is what matters for reallocation: digital has the highest *average* ROI but, at current
spend, TV has the highest *marginal* ROI.

![Channel ROI](outputs/charts/channel_roi.png)

### Did the model recover the truth?

| Channel | Decay (est / true) | Contribution error | ROI, full period (est / true) |
|---|---|---|---|
| TV | 0.62 / 0.60 | -10.5% | 1.44 / 1.61 |
| Digital | 0.23 / 0.30 | **+31.4%** | 3.23 / 2.46 |
| In-store promotion | 0.11 / 0.10 | +2.1% | 2.30 / 2.25 |
| Price discount | 0.26 / 0.20 | +0.2% | 0.96 / 0.96 |
| Baseline | | -1.5% | |

Adstock decay is recovered within 0.07 for every channel and the ranking of channels by ROI is right. Digital is
overstated by about 30% in this dataset because part of its always-on effect is hard to separate from the baseline.
Across 5 independent datasets the mean absolute ROI error is 8% (price discount), 8% (in-store), 12% (TV) and
15% (digital), with a worst case of +45% for digital:

![Recovery study](outputs/charts/recovery_study.png)

### Budget reallocation and trade-offs

Current spend is about HKD 260k per week (HKD 13.5m per year).

| Scenario | Annual spend (HKD k) | Annual uplift (HKD k) | Uplift vs current (model) | Uplift vs current (true) |
|---|---|---|---|---|
| Current mix | 13,540 | 30,474 | 0.0% | 0.0% |
| Reallocate, +/-30% guardrails | 13,540 | 30,944 | **+1.5%** | +1.9% |
| Reallocate, wide guardrails (0.25x to 2.5x) | 13,540 | 31,148 | +2.2% | +3.4% |
| Budget -20%, optimised | 10,832 | 26,408 | -13.3% | -13.7% |
| Budget +20%, optimised | 16,248 | 34,745 | +14.0% | +15.4% |
| Profit-maximising budget | 1,273 | 7,754 | -74.6% | -83.4% |

With +/-30% guardrails the optimiser moves about HKD 22k per week **out of price discounts (-30%) into TV (+21%)**,
with small increases for digital and in-store. Checked against the true response curves, the recommended mix really
does lift sales (+1.9%), slightly more than the model predicted.

![Budget reallocation](outputs/charts/budget_reallocation.png)

![Response curves](outputs/charts/response_curves.png)

**The trade-off for stakeholders:** at a 30% gross margin a channel needs an ROI above 3.33 to pay for itself in
the short term. None does on the true numbers, so the "profit-maximising" budget is tiny and gives up three quarters
of the uplift. That ignores long-term brand effects, store traffic and basket halo, and supplier funding of
promotions, so the deck recommends reallocating rather than cutting, and testing before any big budget change.

![Efficient frontier](outputs/charts/efficient_frontier.png)

## What went wrong first (and why it matters)

The first version simulated digital as always-on spend with a gentle upward drift. The model then credited digital
with a ROI of 13.9 against a true 2.7: a channel that never switches off and drifts upward looks exactly like the
baseline trend, so the regression cannot tell them apart. Two fixes, both standard in practice:

1. **Data with variation:** real plans have campaign bursts and dark weeks; the simulation now includes them.
2. **Constrain the half-saturation point** to the observed range of spend. If `K` is far below every observed spend
   level, the channel is "fully saturated" all the time and becomes a second intercept.

Real MMMs face the same problem, which is why practitioners use priors (Bayesian MMM), geo experiments or
holdout tests to calibrate the model.

## How to run

```bash
git clone https://github.com/Pustak-007/promotion-marketing-mix-model.git
cd promotion-marketing-mix-model
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/recovery_study.py   # optional, about 2 minutes: 5-seed robustness check
python scripts/run_all.py          # about 1 minute: fit, ROI, optimisation, Excel, charts, deck
pytest -q                          # 12 tests
```

## Project structure

```
promotion-marketing-mix-model/
├── src/mmm/
│   ├── config.py          true parameters, search bounds, settings
│   ├── simulate.py        weekly sales and spend with known channel effects
│   ├── transforms.py      geometric adstock, Hill saturation, derivatives
│   ├── model.py           variable-projection fit (differential evolution + OLS, HAC errors)
│   ├── analysis.py        ROI, marginal ROI, recovery check, response curves, SLSQP optimiser, frontier
│   ├── recovery.py        multi-seed robustness study
│   ├── charts.py          PNG charts
│   └── report.py          Excel workbook and PowerPoint deck
├── scripts/
│   ├── run_all.py
│   └── recovery_study.py
├── data/                  model input (weekly_sales_media.csv) and hidden truth (ground_truth_effects.csv)
├── outputs/               charts, Excel, deck, CSV tables
├── tests/                 pytest: transforms, fit quality, recovery, optimiser constraints
└── requirements.txt
```

## Limitations

- **Simulated data.** Real data has confounding (for example promotions timed for peak weeks), missing variables
  (competitor activity, weather, distribution changes) and fewer clean spend patterns.
- **Short-term effects only.** No long-term brand building or cross-category halo.
- **Steady-state optimisation.** The optimiser assumes an even weekly spend; real plans are flighted, and with an
  S-shaped TV curve, bursts can do better than an even spread.
- **Uncertainty.** HAC standard errors are conditional on the fitted transforms. A Bayesian MMM (for example PyMC-Marketing)
  would give full credible intervals for ROI.
- **Price discount effects** are modelled as spend on markdowns; there is no pantry loading (post-promotion dip)
  or cannibalisation of other products.

## License

MIT
