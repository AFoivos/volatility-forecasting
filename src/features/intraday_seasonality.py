"""
Εργαλεία προσαρμογής intraday εποχικότητας μεταβλητότητας.

Το module αυτό περιέχει τη reusable implementation για estimation
και αφαίρεση deterministic intraday volatility seasonality από
financial return Series.

Κίνητρο
----------
Σε intraday market data η volatility συχνά δεν είναι σταθερή μέσα
στην ημέρα.

Για παράδειγμα, σε 30-minute EURUSD observations μπορεί συστηματικά:

- κάποια time-of-day slots να έχουν χαμηλότερη volatility,
- άλλα slots να έχουν υψηλότερη volatility.

Αν ένα downstream conditional-volatility model, όπως GARCH, εφαρμοστεί
απευθείας πάνω στα raw returns, μπορεί να ερμηνεύσει μέρος αυτής της
deterministic time-of-day structure ως stochastic volatility
persistence.

Το module διαχωρίζει τα δύο components:

    raw return volatility
        ↓
    deterministic intraday component
        +
    remaining stochastic component


Τρέχουσα ευθύνη
----------------------
Το module αναλαμβάνει:

1. τον ορισμό intraday slots από normalized timestamps,
2. την estimation της volatility κάθε slot πάνω σε training data,
3. τη δημιουργία normalized seasonality factors,
4. την εφαρμογή fixed training-estimated factors σε returns,
5. τη δημιουργία seasonality-adjusted return feature.

Δεν αναλαμβάνει:

- return calculation από prices,
- data loading,
- structural validation ολόκληρου του market dataset,
- gap detection,
- gap classification,
- fixed-frequency transition-policy construction,
- train/test split selection,
- GARCH fitting,
- volatility forecasting,
- target construction,
- model evaluation,
- strategy logic,
- backtesting.

Αυτές οι responsibilities παραμένουν σε διαφορετικά layers.


Αρχιτεκτονική
------------

    raw market data
        ↓
    DataPipeline
        ↓
    prepared DataFrame
        ↓
    FeaturePipeline
        ↓
    ReturnCalculator
        ↓
    return feature
        ↓
    IntradayVolatilitySeasonalityCalculator
        │
        ├── training observations only
        │       ↓
        │   fit intraday volatility profile
        │       ↓
        │   fixed seasonality factors
        │
        └── full requested DataFrame
                ↓
            apply fixed factors
                ↓
        seasonality-adjusted returns
                ↓
            downstream model
                ↓
              GARCH


Μαθηματικός ορισμός
-----------------------
Έστω return observation:

    r_t

και intraday slot:

    s(t)

Για κάθε slot s εκτιμούμε από το training sample:

    sigma_s
    =
    Std(
        r_t
        |
        s(t) = s
    )

Επίσης εκτιμούμε την overall training volatility:

    sigma_train
    =
    Std(r_t)

Ο seasonality factor του slot είναι:

                  sigma_s
    factor_s = -------------
                sigma_train

Interpretation:

    factor_s > 1
        το slot είναι ιστορικά πιο volatile από το συνολικό
        training sample.

    factor_s < 1
        το slot είναι ιστορικά πιο ήρεμο.

    factor_s ≈ 1
        το slot έχει volatility κοντά στο overall training level.

Το adjusted return είναι:

                         r_t
    r_adjusted,t = ----------------
                    factor_{s(t)}

Άρα για observations του ίδιου training slot:

    Std(r_adjusted | slot=s)
    =
    Std(r | slot=s) / factor_s

και επειδή:

    factor_s
    =
    sigma_s / sigma_train

παίρνουμε:

    Std(r_adjusted | slot=s)
    =
    sigma_train

στο training sample, μέχρι numerical precision.


Πολιτική αποφυγής leakage
--------------
Το seasonality profile είναι fitted transformation.

Αυτό σημαίνει ότι το profile ΠΡΕΠΕΙ να εκτιμάται χωρίς
out-of-sample information.

Για αυτό το public API δέχεται explicit:

    fit_before

με exclusive semantics:

    timestamp < fit_before
        -> χρησιμοποιείται για profile estimation

    timestamp >= fit_before
        -> δεν χρησιμοποιείται για profile estimation

Οι fitted factors μπορούν στη συνέχεια να εφαρμοστούν τόσο:

- στο training period,
- όσο και στο test period.

Αυτό είναι leakage-safe fixed-profile preprocessing.


Πολιτική παρατηρήσεων
------------------
Η input return column μπορεί να περιέχει NaN.

Αυτό είναι αναμενόμενο στο project επειδή:

- η πρώτη return observation είναι NaN,
- invalid fixed-frequency transitions μπορεί να έχουν γίνει NaN.

Τα NaN:

- δεν χρησιμοποιούνται για profile estimation,
- παραμένουν NaN στο adjusted output,
- δεν αφαιρούν DataFrame rows.

Δεν γίνεται interpolation ή synthetic replacement.


Time-slot policy
----------------
Το intraday slot υπολογίζεται από το clock time του timestamp.

Για slot_minutes=30:

    00:00 -> slot 0
    00:30 -> slot 1
    01:00 -> slot 2
    ...
    23:30 -> slot 47

Γενικά:

    minutes_since_midnight
    =
    60 * hour + minute

και:

    slot
    =
    minutes_since_midnight // slot_minutes

Το module δεν αλλάζει timezone.

Χρησιμοποιεί το timezone representation που έχει ήδη παραχθεί
upstream από το data layer. Στο current project τα timestamps
κανονικοποιούνται συνήθως σε UTC.


Design decision
---------------
Το calculator παραμένει stateless.

Δεν αποθηκεύουμε fitted profile μέσα στο calculator object.

Αντίθετα:

    calculator
        ↓
    fit_profile(...)
        ↓
    IntradaySeasonalityProfile
        ↓
    apply_profile(...)

Έτσι το learned state είναι explicit data object και δεν κρύβεται
μέσα σε mutable calculator state.

Αυτό ταιριάζει με τη γενική αρχιτεκτονική του feature layer:

    FeaturePipeline
        -> orchestration

    Feature calculator
        -> calculation semantics

    fitted profile
        -> explicit learned preprocessing state
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class IntradaySeasonalityProfile:
    """
    Προσαρμοσμένο profile intraday εποχικότητας μεταβλητότητας.

    Παράμετροι
    ----------
    factors : pd.Series
        Seasonality factor ανά intraday slot.

        Το index περιέχει integer slot identifiers και οι values:

            factor_s
            =
            slot_volatility_s
            /
            overall_training_volatility

    slot_volatility : pd.Series
        Training sample standard deviation ανά intraday slot.

    overall_volatility : float
        Sample standard deviation όλων των valid training returns.

    slot_minutes : int
        Μέγεθος κάθε intraday slot σε minutes.

        Για 30-minute data:

            slot_minutes = 30

        και μία πλήρης ημέρα έχει:

            1440 / 30 = 48

        theoretical slots.

    fit_before : pd.Timestamp | None
        Exclusive fitting boundary που χρησιμοποιήθηκε για την
        estimation.

        ``None`` σημαίνει ότι το profile fitted πάνω σε όλο το
        DataFrame που δόθηκε στη fit_profile().

    Σημειώσεις
    -----
    Το object αποτελεί explicit fitted preprocessing state.

    Δεν περιέχει market DataFrame και δεν περιέχει downstream
    model state.
    """

    factors: pd.Series
    slot_volatility: pd.Series
    overall_volatility: float
    slot_minutes: int
    fit_before: pd.Timestamp | None


@dataclass(frozen=True)
class IntradayVolatilitySeasonalityCalculator:
    """
    Calculator για intraday volatility-seasonality adjustment.

    Σημειώσεις
    -----
    Η class είναι intentionally stateless.

    Ο calculator δεν αποθηκεύει fitted profile internally.

    Η canonical χρήση είναι:

        calculator = IntradayVolatilitySeasonalityCalculator()

        profile = calculator.fit_profile(
            df,
            return_column="log_return",
            timestamp_column="timestamp",
            slot_minutes=30,
            fit_before=test_start,
        )

        adjusted = calculator.apply_profile(
            df,
            profile=profile,
            return_column="log_return",
            timestamp_column="timestamp",
            output_column="adjusted_log_return",
        )

    Για pipeline orchestration υπάρχει επίσης convenience method:

        add_adjusted_returns(...)

    που εκτελεί fit και transform με explicit fitting boundary.
    """

    def fit_profile(
        self,
        df: pd.DataFrame,
        *,
        return_column: str = "log_return",
        timestamp_column: str = "timestamp",
        slot_minutes: int = 30,
        fit_before: str | pd.Timestamp | None = None,
    ) -> IntradaySeasonalityProfile:
        """
        Estimates intraday volatility seasonality από training data.

        Παράμετροι
        ----------
        df : pd.DataFrame
            Feature-enriched market DataFrame που περιέχει:

            - normalized timestamp column,
            - numerical return column.

        return_column : str
            Return column που χρησιμοποιείται για την estimation.

            Default:
            ``"log_return"``

        timestamp_column : str
            Timestamp column από την οποία προκύπτει το
            intraday slot.

            Default:
            ``"timestamp"``

        slot_minutes : int
            Διάρκεια ενός deterministic intraday slot σε minutes.

            Για 30-minute data:

                slot_minutes = 30

            Default:
            30

        fit_before : str | pd.Timestamp | None
            Optional exclusive fitting boundary.

            Αν δοθεί:

                timestamp < fit_before

            χρησιμοποιείται για estimation.

            Observations στο ή μετά το boundary δεν συμμετέχουν
            στην fitting process.

            Αν είναι ``None``, χρησιμοποιούνται όλες οι available
            observations.

        Επιστρέφει
        -------
        IntradaySeasonalityProfile
            Explicit fitted profile που περιέχει:

            - slot volatilities,
            - normalized seasonality factors,
            - overall training volatility,
            - slot width,
            - fitting boundary.

        Εξαιρέσεις
        ------
        KeyError
            Αν λείπει η timestamp ή return column.

        TypeError
            Αν:

            - ``df`` δεν είναι pandas DataFrame,
            - column identifiers δεν είναι strings,
            - return column δεν είναι numeric,
            - timestamp column δεν έχει datetime dtype,
            - ``slot_minutes`` δεν είναι integer.

        ValueError
            Αν:

            - το DataFrame είναι empty,
            - ``slot_minutes <= 0``,
            - το slot width δεν διαιρεί ακριβώς τις 1440 minutes,
            - υπάρχουν non-finite non-missing returns,
            - δεν υπάρχουν αρκετές valid training returns,
            - κάποιο observed training slot δεν έχει αρκετές
              observations για sample standard deviation,
            - κάποιο fitted factor δεν είναι finite / positive,
            - το overall training volatility είναι zero,
            - το fit boundary δεν μπορεί να εφαρμοστεί στα timestamps.

        Σημειώσεις
        -----
        Το sample standard deviation χρησιμοποιεί:

            ddof = 1

        δηλαδή denominator:

            N - 1

        όπως και το existing VolatilityCalculator του project.

        Missing returns αγνοούνται μόνο για την estimation.

        Δεν αφαιρούνται rows από το caller-owned DataFrame.
        """

        # -------------------------------------------------------------
        # Στάδιο 1: Έλεγχος γενικού container εισόδου
        # -------------------------------------------------------------
        #
        # Το feature calculator δέχεται explicit DataFrame ώστε να
        # διατηρείται συμβατό με το υπόλοιπο feature layer.
        #
        if not isinstance(df, pd.DataFrame):
            raise TypeError(
                "df must be a pandas DataFrame."
            )

        if df.empty:
            raise ValueError(
                "df must not be empty."
            )

        self._validate_column_name(
            return_column,
            parameter_name="return_column",
        )

        self._validate_column_name(
            timestamp_column,
            parameter_name="timestamp_column",
        )

        # -------------------------------------------------------------
        # Στάδιο 2: Έλεγχος απαιτούμενων στηλών
        # -------------------------------------------------------------
        #
        if return_column not in df.columns:
            raise KeyError(
                f"Return column {return_column!r} does not exist "
                "in the DataFrame."
            )

        if timestamp_column not in df.columns:
            raise KeyError(
                f"Timestamp column {timestamp_column!r} does not exist "
                "in the DataFrame."
            )

        # -------------------------------------------------------------
        # Στάδιο 3: Έλεγχος αναπαράστασης returns
        # -------------------------------------------------------------
        #
        return_series = df[
            return_column
        ]

        if not pd.api.types.is_numeric_dtype(
            return_series
        ):
            raise TypeError(
                f"Return column {return_column!r} must contain "
                "numeric data."
            )

        # NaN είναι επιτρεπτό επειδή μπορεί να προέρχεται από
        # fixed-frequency transition masking.
        #
        # Ελέγχουμε όμως explicit ότι οι non-missing values
        # είναι finite.
        #
        non_missing_returns = (
            return_series
            .dropna()
            .to_numpy(
                dtype=float,
                copy=False,
            )
        )

        if not np.isfinite(
            non_missing_returns
        ).all():
            raise ValueError(
                f"Return column {return_column!r} contains "
                "non-finite values."
            )

        # -------------------------------------------------------------
        # Στάδιο 4: Έλεγχος αναπαράστασης timestamp
        # -------------------------------------------------------------
        #
        # Δεν εκτελούμε pd.to_datetime() εδώ.
        #
        # Timestamp normalization είναι responsibility του data layer.
        #
        timestamp_series = df[
            timestamp_column
        ]

        if not pd.api.types.is_datetime64_any_dtype(
            timestamp_series.dtype
        ):
            raise TypeError(
                f"Timestamp column {timestamp_column!r} must already "
                "have pandas datetime dtype."
            )

        # -------------------------------------------------------------
        # Στάδιο 5: Έλεγχος ρύθμισης intraday slot
        # -------------------------------------------------------------
        #
        validated_slot_minutes = (
            self._validate_slot_minutes(
                slot_minutes
            )
        )

        # -------------------------------------------------------------
        # Στάδιο 6: Προσδιορισμός αποκλειστικού fitting boundary
        # -------------------------------------------------------------
        #
        resolved_fit_before = (
            self._resolve_fit_before(
                fit_before
            )
        )

        if resolved_fit_before is None:

            training_mask = pd.Series(
                True,
                index=df.index,
                dtype=bool,
            )

        else:

            try:
                training_mask = (
                    timestamp_series
                    < resolved_fit_before
                )

            except TypeError as exc:
                raise ValueError(
                    "fit_before is not timezone-compatible with "
                    f"timestamp column {timestamp_column!r}."
                ) from exc

        # -------------------------------------------------------------
        # Στάδιο 7: Επιλογή training παρατηρήσεων
        # -------------------------------------------------------------
        #
        # Η fitting boundary εφαρμόζεται πριν από την estimation.
        #
        # Στη συνέχεια αφαιρούνται μόνο missing returns.
        #
        # Έτσι:
        #
        #     test observations
        #         -> δεν συμμετέχουν ποτέ
        #
        #     training NaN returns
        #         -> δεν χρησιμοποιούνται στον statistical estimate
        #
        training_frame = (
            df.loc[
                training_mask,
                [
                    timestamp_column,
                    return_column,
                ],
            ]
            .copy()
        )

        training_frame = (
            training_frame
            .dropna(
                subset=[
                    return_column,
                ]
            )
        )

        if len(training_frame) < 2:
            raise ValueError(
                "At least two valid training return observations "
                "are required to estimate volatility seasonality."
            )

        # -------------------------------------------------------------
        # Στάδιο 8: Μετατροπή ώρας ρολογιού σε ντετερμινιστικό slot
        # -------------------------------------------------------------
        #
        # Για timestamp 13:30:
        #
        #     minutes_since_midnight
        #     =
        #     13 * 60 + 30
        #     =
        #     810
        #
        # Για slot_minutes=30:
        #
        #     slot
        #     =
        #     810 // 30
        #     =
        #     27
        #
        intraday_slot = (
            self._build_intraday_slot(
                training_frame[
                    timestamp_column
                ],
                slot_minutes=validated_slot_minutes,
            )
        )

        training_frame[
            "_intraday_slot"
        ] = intraday_slot

        # -------------------------------------------------------------
        # Στάδιο 9: Εκτίμηση συνολικής training μεταβλητότητας
        # -------------------------------------------------------------
        #
        # Sample standard deviation:
        #
        #                         Σ(r_i - r̄)²
        #     sigma = sqrt( -------------------- )
        #                              N - 1
        #
        overall_volatility = float(
            training_frame[
                return_column
            ]
            .std(
                ddof=1
            )
        )

        if not np.isfinite(
            overall_volatility
        ):
            raise ValueError(
                "Overall training volatility could not be estimated "
                "as a finite value."
            )

        if overall_volatility <= 0.0:
            raise ValueError(
                "Overall training volatility must be greater than zero."
            )

        # -------------------------------------------------------------
        # Στάδιο 10: Ξεχωριστή εκτίμηση μεταβλητότητας ανά intraday slot
        # -------------------------------------------------------------
        #
        # groupby("_intraday_slot") δημιουργεί μία return group
        # για κάθε observed time-of-day slot.
        #
        # Η std(ddof=1) εφαρμόζει sample standard deviation
        # ανεξάρτητα σε κάθε group.
        #
        slot_volatility = (
            training_frame
            .groupby(
                "_intraday_slot"
            )[
                return_column
            ]
            .std(
                ddof=1
            )
            .sort_index()
        )

        slot_volatility.index.name = (
            "intraday_slot"
        )

        slot_volatility.name = (
            "slot_volatility"
        )

        # -------------------------------------------------------------
        # Στάδιο 11: Έλεγχος δυνατότητας εκτίμησης slots
        # -------------------------------------------------------------
        #
        # Slot με μόνο μία valid observation έχει sample std = NaN
        # επειδή για ddof=1 χρειάζεται τουλάχιστον N=2.
        #
        if slot_volatility.isna().any():

            invalid_slots = (
                slot_volatility[
                    slot_volatility.isna()
                ]
                .index
                .tolist()
            )

            raise ValueError(
                "Some intraday slots do not have enough valid "
                "training observations to estimate sample volatility. "
                f"Slots: {invalid_slots}"
            )

        slot_values = slot_volatility.to_numpy(
            dtype=float,
            copy=False,
        )

        if not np.isfinite(
            slot_values
        ).all():
            raise ValueError(
                "Estimated slot volatilities must all be finite."
            )

        if (
            slot_volatility
            <= 0.0
        ).any():

            zero_or_negative_slots = (
                slot_volatility[
                    slot_volatility
                    <= 0.0
                ]
                .index
                .tolist()
            )

            raise ValueError(
                "Every fitted intraday slot must have strictly "
                "positive volatility. "
                f"Invalid slots: {zero_or_negative_slots}"
            )

        # -------------------------------------------------------------
        # Στάδιο 12: Κανονικοποίηση μεταβλητότητας slots σε seasonality factors
        # -------------------------------------------------------------
        #
        # Για κάθε slot s:
        #
        #                  sigma_s
        #     factor_s = -------------
        #                sigma_train
        #
        factors = (
            slot_volatility
            / overall_volatility
        )

        factors.name = (
            "seasonality_factor"
        )

        factor_values = factors.to_numpy(
            dtype=float,
            copy=False,
        )

        if not np.isfinite(
            factor_values
        ).all():
            raise ValueError(
                "Estimated seasonality factors must all be finite."
            )

        if (
            factors
            <= 0.0
        ).any():
            raise ValueError(
                "Estimated seasonality factors must all be "
                "strictly positive."
            )

        # -------------------------------------------------------------
        # Στάδιο 13: Επιστροφή ρητού προσαρμοσμένου profile
        # -------------------------------------------------------------
        #
        # Copies αποτρέπουν downstream code από το να μεταβάλει
        # accidental τα Series που δημιουργήθηκαν στο fitting stage.
        #
        return IntradaySeasonalityProfile(
            factors=factors.copy(),
            slot_volatility=slot_volatility.copy(),
            overall_volatility=overall_volatility,
            slot_minutes=validated_slot_minutes,
            fit_before=resolved_fit_before,
        )

    def apply_profile(
        self,
        df: pd.DataFrame,
        *,
        profile: IntradaySeasonalityProfile,
        return_column: str = "log_return",
        timestamp_column: str = "timestamp",
        output_column: str = "adjusted_log_return",
        factor_output_column: str | None = None,
    ) -> pd.DataFrame:
        """
        Applies fixed fitted seasonality factors σε return observations.

        Παράμετροι
        ----------
        df : pd.DataFrame
            DataFrame πάνω στο οποίο θα εφαρμοστεί το already-fitted
            intraday profile.

        profile : IntradaySeasonalityProfile
            Profile που δημιουργήθηκε από fit_profile().

            Οι factors του profile δεν επανεκτιμώνται.

        return_column : str
            Raw return column που θα adjusted.

        timestamp_column : str
            Timestamp column για intraday-slot lookup.

        output_column : str
            Όνομα της νέας adjusted-return column.

        Επιστρέφει
        -------
        pd.DataFrame
            Νέο DataFrame με την adjusted return feature.

        Εξαιρέσεις
        ------
        KeyError
            Αν required column δεν υπάρχει.

        TypeError
            Αν:

            - το profile δεν είναι IntradaySeasonalityProfile,
            - return column δεν είναι numeric,
            - timestamp column δεν είναι datetime.

        ValueError
            Αν:

            - εμφανιστεί intraday slot με non-missing return που
              δεν υπάρχει στο fitted training profile,
            - κάποιο mapped factor είναι missing / non-positive,
            - υπάρχουν non-finite non-missing returns.

        Σημειώσεις
        -----
        Η transformation είναι:

                             r_t
            r_adjusted,t = ----------------
                            factor_{s(t)}

        Missing raw returns παραμένουν missing.

        Μία observation με missing raw return δεν χρειάζεται fitted
        seasonality factor, επειδή δεν υπάρχει απόδοση που πρέπει να
        προσαρμοστεί. Σε αυτή την περίπτωση τόσο το adjusted return όσο
        και το προαιρετικό factor output παραμένουν missing.

        Αντίθετα, ένα άγνωστο slot με πραγματικό non-missing return
        εξακολουθεί να απορρίπτεται. Δεν χρησιμοποιείται ουδέτερος
        factor, forward-fill ή άλλη implicit fallback πολιτική.

        Δεν γίνεται:

        - fill,
        - interpolation,
        - forward-fill,
        - backward-fill.
        """

        # -------------------------------------------------------------
        # Στάδιο 1: Αμυντικό αντίγραφο
        # -------------------------------------------------------------
        #
        result = df.copy()

        # -------------------------------------------------------------
        # Στάδιο 2: Έλεγχος αντικειμένου προσαρμοσμένου profile
        # -------------------------------------------------------------
        #
        if not isinstance(
            profile,
            IntradaySeasonalityProfile,
        ):
            raise TypeError(
                "profile must be an IntradaySeasonalityProfile."
            )

        # -------------------------------------------------------------
        # Στάδιο 3: Έλεγχος αναγνωριστικών στηλών
        # -------------------------------------------------------------
        #
        self._validate_column_name(
            return_column,
            parameter_name="return_column",
        )

        self._validate_column_name(
            timestamp_column,
            parameter_name="timestamp_column",
        )

        self._validate_column_name(
            output_column,
            parameter_name="output_column",
        )
        
        # -------------------------------------------------------------
        # Στάδιο 3b: Έλεγχος προαιρετικής στήλης εξόδου factor
        # -------------------------------------------------------------
        #
        # Το factor output είναι optional στο low-level calculator.
        #
        # Αυτό επιτρέπει direct χρήση όπου ο caller χρειάζεται μόνο
        # τα adjusted returns, χωρίς να προσθέτουμε υποχρεωτικά
        # βοηθητική στήλη.
        #
        if factor_output_column is not None:

            self._validate_column_name(
                factor_output_column,
                parameter_name="factor_output_column",
            )

        # -------------------------------------------------------------
        # Στάδιο 4: Έλεγχος απαιτούμενων στηλών
        # -------------------------------------------------------------
        #
        if return_column not in result.columns:
            raise KeyError(
                f"Return column {return_column!r} does not exist "
                "in the DataFrame."
            )

        if timestamp_column not in result.columns:
            raise KeyError(
                f"Timestamp column {timestamp_column!r} does not exist "
                "in the DataFrame."
            )

        # -------------------------------------------------------------
        # Στάδιο 5: Έλεγχος αναπαραστάσεων εισόδου
        # -------------------------------------------------------------
        #
        return_series = result[
            return_column
        ]

        if not pd.api.types.is_numeric_dtype(
            return_series
        ):
            raise TypeError(
                f"Return column {return_column!r} must contain "
                "numeric data."
            )

        non_missing_returns = (
            return_series
            .dropna()
            .to_numpy(
                dtype=float,
                copy=False,
            )
        )

        if not np.isfinite(
            non_missing_returns
        ).all():
            raise ValueError(
                f"Return column {return_column!r} contains "
                "non-finite values."
            )

        timestamp_series = result[
            timestamp_column
        ]

        if not pd.api.types.is_datetime64_any_dtype(
            timestamp_series.dtype
        ):
            raise TypeError(
                f"Timestamp column {timestamp_column!r} must already "
                "have pandas datetime dtype."
            )

        # -------------------------------------------------------------
        # Στάδιο 6: Κατασκευή slots με την προσαρμοσμένη πολιτική slot
        # -------------------------------------------------------------
        #
        # Δεν επιτρέπουμε caller-supplied διαφορετικό slot_minutes
        # κατά το transform.
        #
        # Το slot definition είναι μέρος του fitted profile.
        #
        intraday_slot = (
            self._build_intraday_slot(
                timestamp_series,
                slot_minutes=profile.slot_minutes,
            )
        )

        # -------------------------------------------------------------
        # Στάδιο 7: Αντιστοίχιση προσαρμοσμένων factors σε κάθε παρατήρηση
        # -------------------------------------------------------------
        #
        # Series.map(profile.factors):
        #
        #     slot id
        #         ↓
        #     fitted factor
        #
        applied_factors = (
            intraday_slot
            .map(
                profile.factors
            )
        )

        # -------------------------------------------------------------
        # Στάδιο 8: Απόρριψη μη παρατηρημένων out-of-sample slots
        # -------------------------------------------------------------
        #
        # Αν στο transform dataset εμφανιστεί clock-time slot που δεν
        # υπήρχε στο training profile ΚΑΙ η observation έχει πραγματικό
        # return, δεν κάνουμε implicit fallback.
        #
        # Αυτό θα έκρυβε αλλαγή στο market/session structure.
        #
        # Αν όμως το raw return είναι missing, δεν υπάρχει τιμή που
        # πρέπει να προσαρμοστεί. Αυτό συμβαίνει φυσιολογικά στην πρώτη
        # γραμμή ή σε candles αμέσως μετά από χρονικό κενό. Σε αυτές τις
        # γραμμές επιτρέπουμε να παραμείνουν missing τόσο ο factor όσο
        # και το adjusted return.
        #
        missing_factor_mask = (
            applied_factors.isna()
            & return_series.notna()
        )

        if missing_factor_mask.any():

            unseen_slots = sorted(
                set(
                    intraday_slot.loc[
                        missing_factor_mask
                    ]
                    .tolist()
                )
            )

            raise ValueError(
                "Some observations belong to intraday slots that were "
                "not present in the fitted training profile. "
                f"Unseen slots: {unseen_slots}"
            )

        if (
            applied_factors
            <= 0.0
        ).any():
            raise ValueError(
                "Applied seasonality factors must be strictly positive."
            )

        # -------------------------------------------------------------
        # Στάδιο 9: Αφαίρεση ντετερμινιστικής εποχικότητας μεταβλητότητας
        # -------------------------------------------------------------
        #
        #                         r_t
        #     r_adjusted,t = ----------------
        #                    factor_{slot(t)}
        #
        # pandas performs element-wise division with aligned indices.
        #
        # Αν raw return είναι NaN, το result παραμένει NaN.
        #
        adjusted_returns = (
            return_series.astype(float)
            / applied_factors
        )

        # -------------------------------------------------------------
        # Στάδιο 10: Αποθήκευση προσαρμοσμένου feature
        # -------------------------------------------------------------
        #
        result[
            output_column
        ] = adjusted_returns

        # -------------------------------------------------------------
        # Στάδιο 11: Προαιρετική αποθήκευση εφαρμοσμένου seasonality factor
        # -------------------------------------------------------------
        #
        # Ο factor είναι χρήσιμος downstream όταν ένα model fitted
        # πάνω στα adjusted returns παράγει conditional variance.
        #
        # Αν:
        #
        #     r_adjusted,t
        #     =
        #     r_t / factor_t
        #
        # τότε:
        #
        #     Var(r_t)
        #     =
        #     factor_t²
        #     *
        #     Var(r_adjusted,t)
        #
        # Επομένως το explicit factor column επιτρέπει downstream
        # model forecasts να μετατραπούν ξανά στα original return units.
        #
        if factor_output_column is not None:

            result[
                factor_output_column
            ] = applied_factors
        return result

    def add_adjusted_returns(
        self,
        df: pd.DataFrame,
        *,
        return_column: str = "log_return",
        timestamp_column: str = "timestamp",
        output_column: str = "adjusted_log_return",
        factor_output_column: str | None = None,
        slot_minutes: int = 30,
        fit_before: str | pd.Timestamp | None = None,
    ) -> pd.DataFrame:
        """
        Fits training seasonality profile και προσθέτει adjusted returns.

        Παράμετροι
        ----------
        df : pd.DataFrame
            Feature-enriched market DataFrame.

        return_column : str
            Raw return input.

        timestamp_column : str
            Normalized timestamp input.

        output_column : str
            Νέα adjusted-return feature column.

        slot_minutes : int
            Intraday slot width σε minutes.

        fit_before : str | pd.Timestamp | None
            Exclusive fitting boundary.

        Επιστρέφει
        -------
        pd.DataFrame
            Νέο DataFrame με seasonality-adjusted returns.

        Σημειώσεις
        -----
        Η method είναι convenience orchestration:

            fit_profile()
                ↓
            apply_profile()

        Υπάρχει κυρίως ώστε το FeaturePipeline να μπορεί αργότερα
        να χρησιμοποιήσει ένα απλό calculator call.

        Για research όπου θέλουμε να επιθεωρήσουμε το fitted profile,
        προτιμάται explicit:

            profile = fit_profile(...)
            result = apply_profile(...)
        """

        # -------------------------------------------------------------
        # Στάδιο 1: Προσαρμογή profile μόνο με επιτρεπόμενες παρατηρήσεις
        # -------------------------------------------------------------
        #
        profile = self.fit_profile(
            df,
            return_column=return_column,
            timestamp_column=timestamp_column,
            slot_minutes=slot_minutes,
            fit_before=fit_before,
        )

        # -------------------------------------------------------------
        # Στάδιο 2: Εφαρμογή του παγωμένου profile σε ολόκληρο το DataFrame
        # -------------------------------------------------------------
        #
        return self.apply_profile(
            df,
            profile=profile,
            return_column=return_column,
            timestamp_column=timestamp_column,
            output_column=output_column,
            factor_output_column=factor_output_column,
        )

    # -----------------------------------------------------------------
    # Κοινοί helpers ελέγχου και υπολογισμού
    # -----------------------------------------------------------------

    @staticmethod
    def _validate_column_name(
        value: str,
        *,
        parameter_name: str,
    ) -> None:
        """
        Ελέγχει μία παράμετρο ονόματος στήλης DataFrame.

        Εξαιρέσεις
        ------
        TypeError
            Αν το value δεν είναι string.

        ValueError
            Αν είναι empty / whitespace-only.
        """

        if not isinstance(
            value,
            str,
        ):
            raise TypeError(
                f"{parameter_name} must be a string."
            )

        if not value.strip():
            raise ValueError(
                f"{parameter_name} must not be empty."
            )

    @staticmethod
    def _validate_slot_minutes(
        slot_minutes: int,
    ) -> int:
        """
        Ελέγχει το πλάτος του intraday slot.

        Παράμετροι
        ----------
        slot_minutes : int
            Slot width σε minutes.

        Επιστρέφει
        -------
        int
            Validated slot width.

        Εξαιρέσεις
        ------
        TypeError
            Αν δεν είναι integer ή είναι bool.

        ValueError
            Αν:

            - slot_minutes <= 0,
            - δεν διαιρεί ακριβώς μία 24-hour day.

        Σημειώσεις
        -----
        Μία ημέρα έχει:

            24 * 60 = 1440 minutes.

        Απαιτούμε exact division ώστε το slot grid να είναι
        deterministic μέσα σε κάθε ημέρα.
        """

        if (
            not isinstance(
                slot_minutes,
                int,
            )
            or isinstance(
                slot_minutes,
                bool,
            )
        ):
            raise TypeError(
                "slot_minutes must be an integer."
            )

        if slot_minutes <= 0:
            raise ValueError(
                "slot_minutes must be greater than zero."
            )

        minutes_per_day = (
            24
            * 60
        )

        if (
            minutes_per_day
            % slot_minutes
            != 0
        ):
            raise ValueError(
                "slot_minutes must divide 1440 minutes exactly."
            )

        return slot_minutes

    @staticmethod
    def _resolve_fit_before(
        fit_before: str | pd.Timestamp | None,
    ) -> pd.Timestamp | None:
        """
        Μετατρέπει το προαιρετικό fitting boundary σε pandas Timestamp.

        Επιστρέφει
        -------
        pd.Timestamp | None
            Parsed boundary ή None.

        Εξαιρέσεις
        ------
        TypeError
            Αν η input type δεν υποστηρίζεται.

        ValueError
            Αν string boundary δεν μπορεί να γίνει parse.
        """

        if fit_before is None:
            return None

        if not isinstance(
            fit_before,
            (
                str,
                pd.Timestamp,
            ),
        ):
            raise TypeError(
                "fit_before must be a string, pandas Timestamp, or None."
            )

        try:
            return pd.Timestamp(
                fit_before
            )

        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Could not parse fit_before={fit_before!r} "
                "as pandas Timestamp."
            ) from exc

    @staticmethod
    def _build_intraday_slot(
        timestamps: pd.Series,
        *,
        slot_minutes: int,
    ) -> pd.Series:
        """
        Αντιστοιχίζει timestamps σε ντετερμινιστικά αναγνωριστικά time-of-day slots.

        Παράμετροι
        ----------
        timestamps : pd.Series
            Datetime Series.

        slot_minutes : int
            Validated slot width.

        Επιστρέφει
        -------
        pd.Series
            Integer slot id aligned με το input index.

        Σημειώσεις
        -----
        Για κάθε timestamp:

            minutes_since_midnight
            =
            hour * 60
            +
            minute

        και:

            slot
            =
            minutes_since_midnight // slot_minutes

        Δεν χρησιμοποιούμε:

        - date,
        - day of week,
        - future observations.

        Χρησιμοποιούμε μόνο clock time.
        """

        # -------------------------------------------------------------
        # Στάδιο 1: Μετατροπή ώρας ρολογιού σε λεπτά από τα μεσάνυχτα
        # -------------------------------------------------------------
        #
        minutes_since_midnight = (
            timestamps.dt.hour
            * 60
            + timestamps.dt.minute
        )

        # -------------------------------------------------------------
        # Στάδιο 2: Έλεγχος ευθυγράμμισης πλέγματος slots
        # -------------------------------------------------------------
        #
        # Για slot_minutes=30 επιτρέπονται:
        #
        #     xx:00
        #     xx:30
        #
        # αλλά όχι:
        #
        #     xx:15
        #
        # Το validation αποτρέπει silent floor assignment ενός
        # timestamp σε λάθος slot.
        #
        aligned_to_slot_grid = (
            (
                minutes_since_midnight
                % slot_minutes
            )
            == 0
        )

        zero_seconds = (
            timestamps.dt.second
            == 0
        )

        zero_microseconds = (
            timestamps.dt.microsecond
            == 0
        )

        valid_alignment = (
            aligned_to_slot_grid
            & zero_seconds
            & zero_microseconds
        )

        if not valid_alignment.all():

            invalid_timestamps = (
                timestamps.loc[
                    ~valid_alignment
                ]
                .head(5)
                .tolist()
            )

            raise ValueError(
                "Some timestamps are not aligned to the configured "
                f"{slot_minutes}-minute intraday grid. "
                "Examples: "
                f"{invalid_timestamps}"
            )

        # -------------------------------------------------------------
        # Στάδιο 3: Υπολογισμός ακέραιου αναγνωριστικού slot
        # -------------------------------------------------------------
        #
        return (
            minutes_since_midnight
            // slot_minutes
        ).astype(
            int
        )


__all__ = [
    "IntradaySeasonalityProfile",
    "IntradayVolatilitySeasonalityCalculator",
]
