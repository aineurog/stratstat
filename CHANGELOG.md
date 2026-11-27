# Changelog

All notable changes to StratStat are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Planned

- `compute_strategies` batch computation across many strategies.
- `resample_returns` for irregular bars.
- `positions_from_ledger` for reconstructing positions from a trade log.
- Buy and hold benchmark, per asset trade breakdowns, and calendar based
  densifying.

## [0.2.0] - 2026-11-27

### Added

- Machine readable units on every result. `MetricResult.meta["units"]` now
  states the scale of the value, or a dict of units keyed by `output_index`
  when one result mixes scales. The vocabulary is closed: `fraction`,
  `fraction_squared`, `percent`, `ratio`, `probability`, `statistic`, `count`,
  `currency`, `periods`, and `years`. Units are declared on the
  `@register_metric` decorator with `units=` or, when the unit depends on call
  arguments, `dynamic_units=True`. Validation runs at registration, on every
  direct call, and when a `MetricResult` is constructed.
- Three descriptive metrics: `raw_kurtosis` (Fisher=False, normal = 3),
  `standard_deviation` (sample, `ddof=1`), and `rolling_summary`, a fixed
  window summary of rolling return, volatility, Sharpe, and drawdown
  statistics plus volatility-of-volatility, return/Sharpe consistency, and
  equity trend strength.
- `outperforming_periods` and `tie_periods` benchmark metrics, symmetric to
  `underperforming_periods`. Each returns a count and percentage, so the three
  partition the finite comparison periods.
- `consecutive_trade_wins_losses` trade metric returning max and current
  winning and losing streaks.
- `var` and `cvar` accept a `confidences` sequence and return a dict keyed
  `var_95`, `var_99`, `cvar_95`, and so on.

### Changed

- `long_exposure_pct`, `short_exposure_pct`, and `long_short_trade_pct` now
  report percentages on a 0–100 scale instead of 0–1 fractions, so every
  `_pct` name and label follows one rule.
- `outlier_iqr` now returns the IQR lower and upper bounds alongside the count
  and percentage (`output_index` is `count`, `pct`, `lower_bound`,
  `upper_bound`).
- `underperforming_periods` now reports its percentage on a 0–100 scale
  instead of a 0–1 fraction, matching the `pct` label.

## [0.1.0] - 2026-10-22

### Added

- 176 registered metrics across eight modules, each with a formula citation in
  its `meta["ref"]` field:
  - `core.returns.descriptive` (27 metrics): CAGR, volatility, skewness,
    kurtosis, percentiles, Hurst exponent, stability, and more.
  - `core.returns.risk` (24 metrics): max drawdown, drawdown duration, VaR,
    CVaR, tail ratio, EVT tail fits, pain index, and more.
  - `core.returns.risk_adjusted` (23 metrics): Sharpe, Sortino, Calmar, Omega,
    Kappa 3, gain to pain, and more.
  - `core.returns.inference` (14 metrics): PSR, DSR, Lo's Sharpe standard error,
    analytic and bootstrap Sharpe intervals, minimum track record length, and more.
  - `core.benchmark` (20 metrics): alpha, beta, tracking error, information
    ratio, up/down capture, Treynor ratio, and more.
  - `core.exposure` (24 metrics): gross/net exposure, concentration, turnover,
    leverage, long/short beta, active share, and more.
  - `core.trades` (37 metrics): win rate, profit factor, expectancy, streaks,
    SQN, MFE/MAE, Kelly criterion, and more.
  - `core.compare` (7 metrics): correlation matrix, diversification ratio,
    Sharpe difference test, White's Reality Check, PBO, risk contributions.
- QuantStats parity metrics: exposure time, average up/down period, period
  profit factor, period payoff ratio, period Kelly criterion, autocorrelation
  penalty, smart Sharpe/Sortino, adjusted Sortino, RAR, probabilistic Sortino
  ratios, and non-parametric Monte Carlo distribution/probabilities, closing
  the coverage gap with QuantStats under an honest citation policy.
- Decorator based metric registry: `@register_metric`, `compute()`,
  `compute_all()`, `list_metrics()`, `get_metric()`.
- Typed input containers: `ReturnsInput`, `ExposureInput`, `TradeInput`,
  `BenchmarkInput`, `CompareInput`, accepting numpy, pandas, and polars inputs.
- Standardized result types: `MetricResult` and `MetricSet` with dict, frame,
  JSON, CSV, markdown, and clipboard serialization.
- Session wide convention overrides via `set_default()` / `get_default()` for
  metrics with competing definitions.
- Generic `rolling()` and `by_regime()` wrappers that apply to any registered
  returns tier metric.
- Optional Plotly reporting layer: tear sheet, dashboard, and self contained
  HTML report generator, plus HTML, image, markdown, LaTeX, and JSON export.
- Optional numba acceleration for drawdown walks, block and stationary
  bootstrap, and the probability of backtest overfitting, each with a pure
  numpy fallback that matches within floating point tolerance.
- MIT license.

### Changed

- polars is now an optional extra (`stratstat[polars]`) instead of a hard
  dependency. The core install requires only numpy and pandas.
- Package version is now read from `stratstat.__version__` (single source of
  truth) instead of being duplicated in `pyproject.toml`.
- Project scaffold: package structure, registry skeleton, CI pipeline.
