"""Machine readable units for metric results.

Every metric result declares its unit in ``MetricResult.meta["units"]``.  The
vocabulary is closed so a consumer can format, compare, or validate values
without guessing from the metric name.

``meta["units"]`` is a single unit string when every part of the result shares
that unit: scalars, per strategy arrays, two dimensional matrices, and labelled
arrays whose labels are dynamic (such as strategy names).  When the outputs of
one result carry different units the value is a dict keyed by the output labels
(``output_index``) or, for dict valued results, by the value's own keys.
"""

from __future__ import annotations

from typing import Any

#: The closed set of unit names.  Every value in ``meta["units"]`` comes from
#: this set.
UNITS: frozenset[str] = frozenset(
    {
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
)

UNIT_DESCRIPTIONS: dict[str, str] = {
    "fraction": (
        "A decimal rate, proportion, weight, return, correlation, or "
        "volatility. 0.12 reads as 12 percent."
    ),
    "fraction_squared": "A squared decimal fraction, used by variance and semivariance.",
    "percent": "Percentage points on a 0 to 100 scale. 12.0 reads as 12 percent.",
    "ratio": "A dimensionless score or quotient. Sharpe, Sortino, profit factor, beta.",
    "probability": "A likelihood in the closed interval 0 to 1.",
    "statistic": "A dimensionless hypothesis test statistic.",
    "count": "A number of items or events.",
    "currency": "A money amount, used when trade PnL is declared in currency.",
    "periods": "Elapsed input periods, possibly fractional.",
    "years": "Elapsed years.",
}


def validate_units(
    units: Any,
    *,
    output_index: Any = None,
    value: Any = None,
) -> None:
    """Validate a ``meta["units"]`` payload.

    Args:
        units: A unit string, applying to every element of the result, or a
            dict of output label to unit string when the elements differ.
        output_index: The result's ``meta["output_index"]``, when present.  A
            dict of units must cover exactly these labels.
        value: The result value.  When it is a dict, the units must be a dict
            covering exactly its keys.

    Raises:
        TypeError: If *units* is neither a string nor a dict, or a dict key is
            not a string.
        ValueError: If a unit name is not in the closed vocabulary, or a dict
            of units does not cover the output labels or value keys exactly.
    """
    if isinstance(units, str):
        if units not in UNITS:
            raise ValueError(f"Unknown unit {units!r}. Expected one of {sorted(UNITS)}.")
    elif isinstance(units, dict):
        for key, unit in units.items():
            if not isinstance(key, str):
                raise TypeError(f"Unit keys must be strings, got {type(key).__name__}.")
            if unit not in UNITS:
                raise ValueError(
                    f"Unknown unit {unit!r} for output {key!r}. "
                    f"Expected one of {sorted(UNITS)}."
                )
    else:
        raise TypeError(
            f"units must be a string or dict, got {type(units).__name__}."
        )

    if (
        output_index is not None
        and isinstance(units, dict)
        and set(units) != set(output_index)
    ):
        raise ValueError(
            "units keys must match output_index exactly. "
            f"units={sorted(units)}, output_index={sorted(output_index)}."
        )

    if isinstance(value, dict):
        if not isinstance(units, dict):
            raise ValueError("units must be a dict for a dict valued result.")
        if set(units) != set(value):
            raise ValueError(
                "units keys must match the result dict keys exactly. "
                f"units={sorted(units)}, value={sorted(value)}."
            )


def pnl_units(pnl_unit: str) -> str:
    """Return the unit for a PnL scaled metric declared by *pnl_unit*."""
    return "currency" if pnl_unit == "currency" else "fraction"
