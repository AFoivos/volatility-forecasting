"""
Leakage-safe στόχοι μελλοντικής κίνησης τιμής.

Το module συνδέει πληροφορία διαθέσιμη στο forecast origin με
μελλοντικές signed και absolute κινήσεις τιμής.

Διαθέσιμη πληροφορία στο timestamp t
------------------------------------

- trailing returns μέχρι και το t,
- volatility forecasts που εκδόθηκαν στο t,
- intraday factors που εκτιμήθηκαν πριν από το t.

Μελλοντικοί evaluation targets
------------------------------

- cumulative return μετά το t,
- απόλυτο cumulative return,
- μέγιστη ανοδική και καθοδική cumulative διαδρομή,
- timestamp ολοκλήρωσης του στόχου.

Οι μελλοντικές στήλες είναι labels αξιολόγησης και δεν επιτρέπεται να
καταναλωθούν ως live features.

Το module δεν φορτώνει market data, δεν υπολογίζει raw returns, δεν
εκτιμά HAR/GARCH ή intraday seasonality και δεν επιλέγει signal.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd


def _validate_horizons(
    horizons: Sequence[int],
) -> tuple[int, ...]:
    """Ελέγχει και κανονικοποιεί τους observation horizons."""

    if isinstance(horizons, (str, bytes)):
        raise TypeError(
            "Το horizons πρέπει να είναι ακολουθία θετικών ακεραίων."
        )

    normalized_horizons = tuple(horizons)

    if not normalized_horizons:
        raise ValueError(
            "Απαιτείται τουλάχιστον ένα future-return horizon."
        )

    for horizon in normalized_horizons:
        if isinstance(horizon, bool) or not isinstance(horizon, int):
            raise TypeError(
                "Κάθε future-return horizon πρέπει να είναι ακέραιος."
            )

        if horizon <= 0:
            raise ValueError(
                "Κάθε future-return horizon πρέπει να είναι θετικός."
            )

    if len(set(normalized_horizons)) != len(normalized_horizons):
        raise ValueError(
            "Τα future-return horizons δεν επιτρέπεται να επαναλαμβάνονται."
        )

    return tuple(sorted(normalized_horizons))


def build_price_move_targets(
    frame: pd.DataFrame,
    *,
    horizons: Sequence[int] = (1, 4),
    timestamp_column: str = "timestamp",
    return_column: str = "log_return",
) -> pd.DataFrame:
    """
    Κατασκευάζει trailing context και strictly-future price targets.

    Παράμετροι
    ----------
    frame : pandas.DataFrame
        Prepared market frame με timezone-aware timestamp και ήδη
        υπολογισμένο fixed-frequency return. Missing returns είναι
        αναμενόμενα στο πρώτο row και μετά από temporal gaps.

    horizons : Sequence[int]
        Θετικοί και μοναδικοί αριθμοί valid return observations.

    timestamp_column : str
        Η normalized timestamp column.

    return_column : str
        Η αριθμητική return column. Η σύνθεση πολλών περιόδων μέσω
        αθροίσματος είναι ακριβής όταν περιέχει log returns.

    Επιστρέφει
    ----------
    pandas.DataFrame
        Μία γραμμή ανά valid observation. Για κάθε horizon h:

        past_return_h
            Άθροισμα των τελευταίων h valid returns μέχρι και το t.

        future_return_h
            Άθροισμα των strictly-future returns t+1 έως t+h.

        future_absolute_return_h
            Απόλυτη τιμή του future cumulative return.

        future_max_up_move_h
            Μεγαλύτερη θετική cumulative διαδρομή στον ορίζοντα.

        future_max_down_move_h
            Θετικό μέγεθος της μεγαλύτερης αρνητικής διαδρομής.

        future_direction_h
            1 για θετικό, -1 για αρνητικό και 0 για μηδενικό return.

        future_end_timestamp_h
            Timestamp της h-οστής μελλοντικής valid observation.

    Εξαιρέσεις
    ----------
    TypeError
        Αν οι είσοδοι έχουν λανθασμένο τύπο.

    ValueError
        Αν λείπουν στήλες, το χρονικό συμβόλαιο παραβιάζεται, υπάρχουν
        μη πεπερασμένα returns ή τα horizons δεν είναι έγκυρα.

    Σημειώσεις
    ----------
    Missing returns αφαιρούνται μόνο από το valid-observation sequence.
    Δεν γίνεται interpolation και δεν υπολογίζεται return πάνω από gap.

    Το current return r_t επιτρέπεται στο past_return_h, επειδή είναι
    γνωστό στο forecast origin. Κανένας future target δεν περιέχει r_t.
    """

    # -------------------------------------------------------------
    # Στάδιο 1: Έλεγχος container και ρυθμίσεων
    # -------------------------------------------------------------
    if not isinstance(frame, pd.DataFrame):
        raise TypeError(
            "Το frame πρέπει να είναι pandas DataFrame."
        )

    if frame.empty:
        raise ValueError(
            "Το frame δεν μπορεί να είναι κενό."
        )

    for column_name, parameter_name in (
        (timestamp_column, "timestamp_column"),
        (return_column, "return_column"),
    ):
        if not isinstance(column_name, str):
            raise TypeError(
                f"Το {parameter_name} πρέπει να είναι συμβολοσειρά."
            )

        if not column_name.strip():
            raise ValueError(
                f"Το {parameter_name} δεν μπορεί να είναι κενό."
            )

    validated_horizons = _validate_horizons(horizons)

    required_columns = {
        timestamp_column,
        return_column,
    }
    missing_columns = required_columns - set(frame.columns)

    if missing_columns:
        raise ValueError(
            "Λείπουν στήλες που απαιτούνται για price-move targets: "
            f"{sorted(missing_columns)}"
        )

    # -------------------------------------------------------------
    # Στάδιο 2: Έλεγχος χρονικής αναπαράστασης
    # -------------------------------------------------------------
    timestamp_series = frame[timestamp_column]

    if not isinstance(timestamp_series.dtype, pd.DatetimeTZDtype):
        raise TypeError(
            f"Η στήλη {timestamp_column!r} πρέπει να έχει "
            "timezone-aware pandas datetime dtype."
        )

    if timestamp_series.isna().any():
        raise ValueError(
            f"Η στήλη {timestamp_column!r} δεν επιτρέπεται να έχει NaT."
        )

    if not timestamp_series.is_unique:
        raise ValueError(
            f"Η στήλη {timestamp_column!r} πρέπει να είναι μοναδική."
        )

    if not timestamp_series.is_monotonic_increasing:
        raise ValueError(
            f"Η στήλη {timestamp_column!r} πρέπει να είναι χρονολογική."
        )

    # -------------------------------------------------------------
    # Στάδιο 3: Έλεγχος return representation
    # -------------------------------------------------------------
    return_series = frame[return_column]

    if not pd.api.types.is_numeric_dtype(return_series):
        raise TypeError(
            f"Η στήλη {return_column!r} πρέπει να είναι αριθμητική."
        )

    valid_return_values = (
        return_series
        .dropna()
        .to_numpy(dtype=float, copy=False)
    )

    if not np.isfinite(valid_return_values).all():
        raise ValueError(
            f"Η στήλη {return_column!r} περιέχει μη πεπερασμένες τιμές."
        )

    # -------------------------------------------------------------
    # Στάδιο 4: Κατασκευή valid-observation sequence
    # -------------------------------------------------------------
    valid_frame = (
        frame.loc[
            return_series.notna(),
            [
                timestamp_column,
                return_column,
            ],
        ]
        .copy()
        .reset_index(drop=True)
    )

    if len(valid_frame) <= max(validated_horizons):
        raise ValueError(
            "Δεν υπάρχουν αρκετές valid observations για το "
            f"μεγαλύτερο horizon {max(validated_horizons)}."
        )

    result = valid_frame[[timestamp_column]].copy()
    valid_returns = valid_frame[return_column]
    valid_timestamps = valid_frame[timestamp_column]

    # -------------------------------------------------------------
    # Στάδιο 5: Trailing και future targets ανά horizon
    # -------------------------------------------------------------
    #
    # shift(-1) αντιστοιχεί στο r_(t+1), shift(-2) στο r_(t+2)
    # κ.ο.κ. Έτσι το current r_t αποκλείεται ρητά από τα targets.
    #
    for horizon in validated_horizons:
        result[f"past_return_{horizon}"] = (
            valid_returns
            .rolling(
                window=horizon,
                min_periods=horizon,
            )
            .sum()
        )

        future_return_path = pd.concat(
            [
                valid_returns.shift(-step)
                for step in range(1, horizon + 1)
            ],
            axis=1,
        )

        complete_future_mask = future_return_path.notna().all(axis=1)
        cumulative_future_path = future_return_path.cumsum(axis=1)

        future_return = future_return_path.sum(
            axis=1,
            min_count=horizon,
        )

        future_max_up = (
            cumulative_future_path
            .max(axis=1)
            .clip(lower=0.0)
            .where(complete_future_mask)
        )

        future_max_down = (
            -cumulative_future_path
            .min(axis=1)
            .clip(upper=0.0)
        ).where(complete_future_mask)

        result[f"future_return_{horizon}"] = future_return
        result[f"future_absolute_return_{horizon}"] = future_return.abs()
        result[f"future_max_up_move_{horizon}"] = future_max_up
        result[f"future_max_down_move_{horizon}"] = future_max_down
        result[f"future_direction_{horizon}"] = (
            np.sign(future_return)
            .where(complete_future_mask)
        )
        result[f"future_end_timestamp_{horizon}"] = (
            valid_timestamps.shift(-horizon)
        )

    return result


def classify_expanding_forecast_state(
    forecast: pd.Series,
    *,
    lower_quantile: float = 0.20,
    upper_quantile: float = 0.80,
    min_history: int = 240,
) -> pd.DataFrame:
    """
    Ταξινομεί forecasts με thresholds από προηγούμενες observations.

    Παράμετροι
    ----------
    forecast : pandas.Series
        Θετική και πεπερασμένη Series με μοναδικό, χρονολογικό και
        timezone-aware DatetimeIndex.

    lower_quantile : float
        Quantile που διαχωρίζει την κατάσταση low.

    upper_quantile : float
        Quantile που διαχωρίζει την κατάσταση high.

    min_history : int
        Ελάχιστος αριθμός προηγούμενων forecasts πριν επιτραπεί η
        ταξινόμηση του current forecast.

    Επιστρέφει
    ----------
    pandas.DataFrame
        Forecast, expanding thresholds και state low/normal/high.
        Το αρχικό warm-up παραμένει missing.

    Σημειώσεις
    ----------
    Πριν από τα expanding quantiles εφαρμόζεται forecast.shift(1).
    Επομένως το threshold στο t δεν χρησιμοποιεί το forecast_t.
    """

    # -------------------------------------------------------------
    # Στάδιο 1: Έλεγχος Series και index
    # -------------------------------------------------------------
    if not isinstance(forecast, pd.Series):
        raise TypeError(
            "Το forecast πρέπει να είναι pandas Series."
        )

    if forecast.empty:
        raise ValueError(
            "Το forecast δεν μπορεί να είναι κενό."
        )

    if not isinstance(forecast.index, pd.DatetimeIndex):
        raise TypeError(
            "Το forecast πρέπει να έχει pandas DatetimeIndex."
        )

    if forecast.index.tz is None:
        raise ValueError(
            "Το forecast index πρέπει να είναι timezone-aware."
        )

    if not forecast.index.is_unique:
        raise ValueError(
            "Το forecast index πρέπει να είναι μοναδικό."
        )

    if not forecast.index.is_monotonic_increasing:
        raise ValueError(
            "Το forecast index πρέπει να είναι χρονολογικό."
        )

    if not pd.api.types.is_numeric_dtype(forecast):
        raise TypeError(
            "Το forecast πρέπει να περιέχει αριθμητικές τιμές."
        )

    forecast_values = forecast.to_numpy(dtype=float, copy=False)

    if not np.isfinite(forecast_values).all():
        raise ValueError(
            "Το forecast πρέπει να περιέχει μόνο πεπερασμένες τιμές."
        )

    if (forecast_values <= 0.0).any():
        raise ValueError(
            "Όλα τα volatility forecasts πρέπει να είναι θετικά."
        )

    # -------------------------------------------------------------
    # Στάδιο 2: Έλεγχος quantile configuration
    # -------------------------------------------------------------
    for value, parameter_name in (
        (lower_quantile, "lower_quantile"),
        (upper_quantile, "upper_quantile"),
    ):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(
                f"Το {parameter_name} πρέπει να είναι αριθμός."
            )

        if not np.isfinite(float(value)):
            raise ValueError(
                f"Το {parameter_name} πρέπει να είναι πεπερασμένο."
            )

    if not 0.0 < float(lower_quantile) < float(upper_quantile) < 1.0:
        raise ValueError(
            "Τα quantiles πρέπει να ικανοποιούν "
            "0 < lower_quantile < upper_quantile < 1."
        )

    if isinstance(min_history, bool) or not isinstance(min_history, int):
        raise TypeError(
            "Το min_history πρέπει να είναι ακέραιος."
        )

    if min_history < 2:
        raise ValueError(
            "Το min_history πρέπει να είναι τουλάχιστον 2."
        )

    # -------------------------------------------------------------
    # Στάδιο 3: Expanding thresholds μόνο από παλαιότερα forecasts
    # -------------------------------------------------------------
    historical_forecast = forecast.shift(1)

    lower_threshold = (
        historical_forecast
        .expanding(min_periods=min_history)
        .quantile(float(lower_quantile))
    )

    upper_threshold = (
        historical_forecast
        .expanding(min_periods=min_history)
        .quantile(float(upper_quantile))
    )

    # -------------------------------------------------------------
    # Στάδιο 4: Ρητή low / normal / high ταξινόμηση
    # -------------------------------------------------------------
    state = pd.Series(
        pd.NA,
        index=forecast.index,
        dtype="string",
        name="state",
    )

    thresholds_available = (
        lower_threshold.notna()
        & upper_threshold.notna()
    )

    state.loc[
        thresholds_available
        & (forecast <= lower_threshold)
    ] = "low"

    state.loc[
        thresholds_available
        & (forecast >= upper_threshold)
    ] = "high"

    state.loc[
        thresholds_available
        & state.isna()
    ] = "normal"

    return pd.DataFrame(
        {
            "forecast": forecast.copy(),
            "lower_threshold": lower_threshold,
            "upper_threshold": upper_threshold,
            "state": state,
        },
        index=forecast.index,
    )


def classify_expanding_direction_target(
    frame: pd.DataFrame,
    *,
    timestamp_column: str,
    future_return_column: str,
    future_end_timestamp_column: str,
    magnitude_quantile: float = 0.70,
    min_history: int = 240,
) -> pd.DataFrame:
    """
    Ταξινομεί future returns ως buy, sell ή hold point-in-time.

    Παράμετροι
    ----------
    frame : pandas.DataFrame
        Χρονολογικό frame με forecast-origin timestamp, strictly-future
        return και timestamp ολοκλήρωσης του future target.

    timestamp_column : str
        Το timestamp στο οποίο λαμβάνεται η ερευνητική απόφαση.

    future_return_column : str
        Η signed strictly-future cumulative return.

    future_end_timestamp_column : str
        Το timestamp στο οποίο είχε ολοκληρωθεί το αντίστοιχο target.

    magnitude_quantile : float
        Quantile του ιστορικού absolute future return που διαχωρίζει
        μία μεγάλη directional κίνηση από το hold state.

    min_history : int
        Ελάχιστο πλήθος ήδη ολοκληρωμένων targets πριν επιτραπεί label.

    Επιστρέφει
    ----------
    pandas.DataFrame
        Frame με τις στήλες:

        ``future_return``
            Αντίγραφο του input future return.

        ``magnitude_threshold``
            Expanding threshold από targets που είχαν ολοκληρωθεί μέχρι
            το current timestamp.

        ``direction_label``
            ``buy``, ``sell`` ή ``hold``. Το warm-up και το incomplete
            tail παραμένουν missing.

    Σημειώσεις
    ----------
    Για origin t χρησιμοποιούνται μόνο historical outcomes με:

        future_end_timestamp <= t

    Δεν αρκεί ένα απλό ``shift(1)`` όταν οι targets επικαλύπτονται,
    επειδή το αμέσως προηγούμενο target μπορεί να μην έχει ολοκληρωθεί.
    """

    # -------------------------------------------------------------
    # Στάδιο 1: Έλεγχος container και identifiers
    # -------------------------------------------------------------
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Το frame πρέπει να είναι pandas DataFrame.")

    if frame.empty:
        raise ValueError("Το frame δεν μπορεί να είναι κενό.")

    configured_columns = (
        timestamp_column,
        future_return_column,
        future_end_timestamp_column,
    )

    for column_name in configured_columns:
        if not isinstance(column_name, str):
            raise TypeError("Τα column identifiers πρέπει να είναι strings.")

        if not column_name.strip():
            raise ValueError("Τα column identifiers δεν μπορούν να είναι κενά.")

    missing_columns = set(configured_columns) - set(frame.columns)

    if missing_columns:
        raise ValueError(
            "Λείπουν columns για expanding direction target: "
            f"{sorted(missing_columns)}."
        )

    timestamp = frame[timestamp_column]
    future_end = frame[future_end_timestamp_column]
    future_return = frame[future_return_column]

    if not isinstance(timestamp.dtype, pd.DatetimeTZDtype):
        raise TypeError(
            f"Η στήλη {timestamp_column!r} πρέπει να είναι timezone-aware."
        )

    if not isinstance(future_end.dtype, pd.DatetimeTZDtype):
        raise TypeError(
            f"Η στήλη {future_end_timestamp_column!r} πρέπει να είναι "
            "timezone-aware."
        )

    if timestamp.isna().any():
        raise ValueError("Το forecast-origin timestamp δεν επιτρέπεται να έχει NaT.")

    if not timestamp.is_unique or not timestamp.is_monotonic_increasing:
        raise ValueError(
            "Το forecast-origin timestamp πρέπει να είναι μοναδικό και χρονολογικό."
        )

    if not pd.api.types.is_numeric_dtype(future_return):
        raise TypeError("Η future return column πρέπει να είναι αριθμητική.")

    valid_future_values = (
        future_return.dropna().to_numpy(dtype=float, copy=False)
    )

    if not np.isfinite(valid_future_values).all():
        raise ValueError(
            "Η future return column περιέχει μη πεπερασμένες τιμές."
        )

    complete_target_mask = future_return.notna() & future_end.notna()

    if not complete_target_mask.any():
        raise ValueError("Δεν υπάρχει κανένα ολοκληρωμένο future target.")

    if (
        future_end.loc[complete_target_mask]
        <= timestamp.loc[complete_target_mask]
    ).any():
        raise ValueError(
            "Κάθε complete future target πρέπει να ολοκληρώνεται αυστηρά "
            "μετά από το forecast origin."
        )

    # -------------------------------------------------------------
    # Στάδιο 2: Έλεγχος threshold configuration
    # -------------------------------------------------------------
    if (
        isinstance(magnitude_quantile, bool)
        or not isinstance(magnitude_quantile, (int, float))
    ):
        raise TypeError("Το magnitude_quantile πρέπει να είναι αριθμός.")

    if not np.isfinite(float(magnitude_quantile)):
        raise ValueError("Το magnitude_quantile πρέπει να είναι πεπερασμένο.")

    if not 0.0 < float(magnitude_quantile) < 1.0:
        raise ValueError("Το magnitude_quantile πρέπει να ανήκει στο (0, 1).")

    if isinstance(min_history, bool) or not isinstance(min_history, int):
        raise TypeError("Το min_history πρέπει να είναι ακέραιος.")

    if min_history < 2:
        raise ValueError("Το min_history πρέπει να είναι τουλάχιστον 2.")

    # -------------------------------------------------------------
    # Στάδιο 3: Expanding thresholds κατά target-completion time
    # -------------------------------------------------------------
    completed_targets = (
        frame.loc[
            complete_target_mask,
            [
                future_end_timestamp_column,
                future_return_column,
            ],
        ]
        .sort_values(
            future_end_timestamp_column,
            kind="mergesort",
        )
        .reset_index(drop=True)
    )

    completed_absolute_return = completed_targets[
        future_return_column
    ].abs()
    expanding_threshold = (
        completed_absolute_return
        .expanding(min_periods=min_history)
        .quantile(float(magnitude_quantile))
        .to_numpy(dtype=float)
    )

    completed_end_nanoseconds = completed_targets[
        future_end_timestamp_column
    ].astype("int64").to_numpy()
    origin_nanoseconds = timestamp.astype("int64").to_numpy()

    completed_counts = np.searchsorted(
        completed_end_nanoseconds,
        origin_nanoseconds,
        side="right",
    )

    threshold_values = np.full(len(frame), np.nan, dtype=float)
    available_threshold_mask = completed_counts >= min_history
    threshold_positions = completed_counts[available_threshold_mask] - 1
    threshold_values[available_threshold_mask] = expanding_threshold[
        threshold_positions
    ]

    magnitude_threshold = pd.Series(
        threshold_values,
        index=frame.index,
        name="magnitude_threshold",
    )

    # -------------------------------------------------------------
    # Στάδιο 4: BUY / SELL / HOLD research labels
    # -------------------------------------------------------------
    direction_label = pd.Series(
        pd.NA,
        index=frame.index,
        dtype="string",
        name="direction_label",
    )

    label_available = future_return.notna() & magnitude_threshold.notna()

    direction_label.loc[
        label_available
        & (future_return > magnitude_threshold)
    ] = "buy"
    direction_label.loc[
        label_available
        & (future_return < -magnitude_threshold)
    ] = "sell"
    direction_label.loc[
        label_available
        & direction_label.isna()
    ] = "hold"

    return pd.DataFrame(
        {
            "future_return": future_return.copy(),
            "magnitude_threshold": magnitude_threshold,
            "direction_label": direction_label,
        },
        index=frame.index,
    )


__all__ = [
    "build_price_move_targets",
    "classify_expanding_direction_target",
    "classify_expanding_forecast_state",
]
