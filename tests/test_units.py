"""Contract tests for machine readable metric units.

Covers the closed vocabulary, the validation rules, registry wide coverage,
and the metrics whose units depend on call arguments.
"""

from __future__ import annotations

import numpy as np
import pytest

from stratstat import compute, compute_all, list_metrics
from stratstat.inputs import ExposureInput, ReturnsInput, TradeInput
from stratstat.units import UNIT_DESCRIPTIONS, UNITS, pnl_units, validate_units

EXPECTED_UNITS = {
    "fraction",
    "fraction_squared",
    "percent",
    "ratio",
    "probability",
    "statistic",
    "count",
    "currency",
    "periods",
    "years",
}


# ---------------------------------------------------------------------------
# Vocabulary and validation
# ---------------------------------------------------------------------------


class TestVocabulary:
    def test_exact_vocabulary(self):
        assert UNITS == EXPECTED_UNITS

    def test_every_unit_described(self):
        assert set(UNIT_DESCRIPTIONS) == UNITS

    @pytest.mark.parametrize("unit", sorted(EXPECTED_UNITS))
    def test_valid_string_accepted(self, unit):
        validate_units(unit)

    def test_unknown_string_rejected(self):
        with pytest.raises(ValueError, match="Unknown unit"):
            validate_units("money")

    def test_bad_type_rejected(self):
        with pytest.raises(TypeError, match="units must be a string or dict"):
            validate_units(3.0)

    def test_dict_key_must_be_string(self):
        with pytest.raises(TypeError, match="Unit keys must be strings"):
            validate_units({1: "fraction"})

    def test_dict_unit_must_be_known(self):
        with pytest.raises(ValueError, match="Unknown unit"):
            validate_units({"a": "money"})

    def test_string_cover_all_labelled_outputs(self):
        validate_units("fraction", output_index=["a", "b"])

    def test_dict_must_cover_output_index(self):
        validate_units({"a": "fraction", "b": "ratio"}, output_index=["a", "b"])
        with pytest.raises(ValueError, match="keys must match output_index"):
            validate_units({"a": "fraction"}, output_index=["a", "b"])

    def test_dict_valued_result_requires_dict(self):
        with pytest.raises(ValueError, match="dict valued result"):
            validate_units("fraction", value={"x": 1.0})

    def test_dict_valued_result_keys_must_match(self):
        validate_units({"x": "fraction"}, value={"x": 1.0})
        with pytest.raises(ValueError, match="result dict keys"):
            validate_units({"y": "fraction"}, value={"x": 1.0})

    def test_pnl_units(self):
        assert pnl_units("currency") == "currency"
        assert pnl_units("fraction") == "fraction"


# ---------------------------------------------------------------------------
# Registry wide coverage
# ---------------------------------------------------------------------------


class TestRegistryCoverage:
    def test_every_metric_declares_its_unit(self):
        missing = [
            m["name"]
            for m in list_metrics()
            if m["units"] is None and not m["dynamic_units"]
        ]
        assert missing == []

    def test_units_and_dynamic_units_are_exclusive(self):
        both = [
            m["name"]
            for m in list_metrics()
            if m["units"] is not None and m["dynamic_units"]
        ]
        assert both == []

    def test_every_static_unit_is_in_vocabulary(self):
        for meta in list_metrics():
            if meta["units"] is not None:
                validate_units(meta["units"])

    def test_list_metrics_exposes_units(self):
        meta = {m["name"]: m for m in list_metrics()}
        assert meta["sharpe_ratio"]["units"] == "ratio"
        assert meta["long_exposure_pct"]["units"] == "percent"
        assert meta["avg_win"]["units"] is None
        assert meta["avg_win"]["dynamic_units"] is True


# ---------------------------------------------------------------------------
# Runtime coverage across every tier
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def full_dataset():
    rng = np.random.default_rng(7)
    n = 252

    pnl = rng.normal(0.002, 0.02, 20)
    side = ["long" if i % 2 == 0 else "short" for i in range(20)]
    trades = {
        "pnl": pnl.tolist(),
        "side": side,
        "duration": rng.integers(1, 10, 20).tolist(),
        "fill_price": [100.0] * 20,
        "decision_price": [100.01] * 20,
        "max_price": [105.0] * 20,
        "min_price": [95.0] * 20,
        "position_size": [0.5] * 20,
    }

    return {
        "returns": rng.normal(0.0004, 0.01, n),
        "benchmark": rng.normal(0.0003, 0.009, n),
        "exposure": rng.uniform(-0.2, 0.4, (n, 3)),
        "compare": rng.normal(0.0004, 0.01, (n, 3)),
        "trades": trades,
    }


def _unit_map(result):
    """Return {label or None: unit} for any result shape."""
    units = result.meta["units"]
    if isinstance(units, dict):
        return dict(units)
    index = result.meta.get("output_index")
    if index is not None:
        return dict.fromkeys(index, units)
    if isinstance(result.value, dict):
        return dict.fromkeys(result.value, units)
    return {None: units}


class TestRuntimeCoverage:
    def test_every_computed_result_carries_valid_units(self, full_dataset):
        results = compute_all(**full_dataset)
        assert len(results.results) > 0
        for result in results:
            assert "units" in result.meta, result.name
            validate_units(
                result.meta["units"],
                output_index=result.meta.get("output_index"),
                value=result.value,
            )

    def test_percent_units_follow_the_pct_name_rule(self, full_dataset):
        results = compute_all(**full_dataset)
        for result in results:
            for label, unit in _unit_map(result).items():
                labelled_pct = label is not None and (
                    label.endswith("_pct") or label == "pct"
                )
                is_pct = result.name.endswith("_pct") or labelled_pct
                assert (unit == "percent") == is_pct, (
                    f"{result.name} output {label!r} has unit {unit!r}"
                )

    def test_to_frame_exposes_units(self, full_dataset):
        frame = compute_all(**full_dataset).to_frame()
        assert "units" in frame.columns


# ---------------------------------------------------------------------------
# Dynamic units
# ---------------------------------------------------------------------------


def _trade_input(pnl_unit):
    trades = {
        "pnl": [0.02, -0.01, 0.03, -0.02],
        "side": ["long", "short", "long", "short"],
        "duration": [2, 3, 4, 5],
    }
    return TradeInput(trades=trades, pnl_unit=pnl_unit)


class TestDynamicTradeUnits:
    def test_pnl_metrics_default_to_fraction(self):
        inp = _trade_input("fraction")
        for name in ("avg_win", "avg_loss", "expectancy", "best_trade", "worst_trade"):
            assert compute(inp, name).meta["units"] == "fraction", name

    def test_pnl_metrics_follow_currency_declaration(self):
        inp = _trade_input("currency")
        for name in ("avg_win", "avg_loss", "expectancy", "best_trade", "worst_trade"):
            assert compute(inp, name).meta["units"] == "currency", name

    def test_pnl_distribution_keeps_skewness_dimensionless(self):
        result = compute(_trade_input("currency"), "pnl_distribution")
        units = result.meta["units"]
        assert units["mean"] == "currency"
        assert units["median"] == "currency"
        assert units["std"] == "currency"
        assert units["skewness"] == "ratio"
        assert units["p5"] == "currency"
        assert units["p95"] == "currency"

    def test_long_short_breakdowns_follow_pnl_unit(self):
        inp = _trade_input("currency")
        for name in ("long_short_total_pnl", "long_short_avg_pnl", "long_short_best_worst"):
            units = compute(inp, name).meta["units"]
            assert set(units.values()) == {"currency"}, name


class TestDynamicDurationUnits:
    def test_drawdown_duration_defaults_to_periods(self):
        inp = ReturnsInput(np.array([0.01, -0.05, -0.02, 0.01, 0.02]), periods_per_year=252)
        result = compute(inp, "longest_drawdown_duration")
        assert result.meta["units"] == "periods"

    def test_drawdown_duration_in_years(self):
        inp = ReturnsInput(np.array([0.01, -0.05, -0.02, 0.01, 0.02]), periods_per_year=252)
        result = compute(inp, "longest_drawdown_duration", units="years")
        assert result.meta["units"] == "years"


class TestDynamicResamplingUnits:
    def _returns(self):
        rng = np.random.default_rng(0)
        return ReturnsInput(rng.normal(0.0004, 0.01, 120), periods_per_year=252)

    def test_block_bootstrap_inherits_target_unit(self):
        r = compute(
            self._returns(),
            "block_bootstrap_ci",
            target_metric="sharpe_ratio",
            n_reps=30,
            random_seed=1,
        )
        assert r.meta["units"] == {"lower": "ratio", "upper": "ratio"}

        r = compute(
            self._returns(),
            "block_bootstrap_ci",
            target_metric="cagr",
            n_reps=30,
            random_seed=1,
        )
        assert r.meta["units"] == {"lower": "fraction", "upper": "fraction"}

    def test_block_bootstrap_rejects_multi_output_target(self):
        with pytest.raises(ValueError, match="scalar target metric"):
            compute(
                self._returns(),
                "block_bootstrap_ci",
                target_metric="percentiles",
                n_reps=10,
                random_seed=1,
            )

    @pytest.mark.parametrize(
        ("target", "expected"),
        [
            ("equity", "fraction"),
            ("sharpe", "ratio"),
            ("max_drawdown", "fraction"),
            ("cagr", "fraction"),
        ],
    )
    def test_monte_carlo_units_match_target(self, target, expected):
        result = compute(self._returns(), "monte_carlo_distribution", target=target, sims=30)
        assert set(result.meta["units"].values()) == {expected}

    def test_var_confidence_dict_uses_fraction(self):
        result = compute(self._returns(), "var", confidences=[0.95, 0.99])
        assert set(result.meta["units"].values()) == {"fraction"}
        assert set(result.meta["units"]) == set(result.value)


# ---------------------------------------------------------------------------
# Percent normalisation
# ---------------------------------------------------------------------------


class TestPercentNormalisation:
    def test_long_exposure_pct_is_zero_to_hundred(self):
        inp = ExposureInput(positions=np.array([[0.3, 0.2], [0.1, 0.4]]))
        result = compute(inp, "long_exposure_pct")
        assert result.value == pytest.approx(50.0)
        assert result.meta["units"] == "percent"

    def test_short_exposure_pct_is_zero_to_hundred(self):
        inp = ExposureInput(positions=np.array([[-0.3, -0.2], [-0.1, -0.4]]))
        result = compute(inp, "short_exposure_pct")
        assert result.value == pytest.approx(50.0)
        assert result.meta["units"] == "percent"

    def test_long_short_trade_pct_is_zero_to_hundred(self):
        inp = TradeInput(
            trades={
                "pnl": [0.01, -0.01],
                "side": ["long", "short"],
            }
        )
        result = compute(inp, "long_short_trade_pct")
        np.testing.assert_allclose(result.value, [50.0, 50.0])
        assert set(result.meta["units"].values()) == {"percent"}
