"""
Εργαλεία υπολογισμού κινητών μέσων.

Το module αυτό περιέχει τη mathematical implementation
διαφορετικών moving-average algorithms που μπορούν να
χρησιμοποιηθούν ως historical time-series features.

Υποστηριζόμενα moving-average kinds
-----------------------------------

Simple Moving Average:

    SMA

Exponential Moving Average:

    EMA

Linearly Weighted Moving Average:

    WMA

Wilder / Running Moving Average:

    RMA

Double Exponential Moving Average:

    DEMA

Triple Exponential Moving Average:

    TEMA

Triangular Moving Average:

    TRIMA

Hull Moving Average:

    HMA

Zero-Lag Exponential Moving Average:

    ZLEMA

Kaufman Adaptive Moving Average:

    KAMA

Arnaud Legoux Moving Average:

    ALMA


Βασική αρχή
-----------
Το MovingAverageCalculator είναι calculation component.

Αναλαμβάνει:

    input Series
        ↓
    moving-average kind
        ↓
    mathematical parameters
        ↓
    moving-average calculation
        ↓
    output column


Δεν αναλαμβάνει:

- feature registry lookup,
- dependency resolution,
- interpretation ολόκληρου του feature dictionary,
- data loading,
- structural validation,
- temporal validation,
- cleaning,
- timestamp normalization,
- feature transforms όπως slope / distance / ratio,
- strategy logic,
- backtesting,
- execution.


Αυτές οι ευθύνες παραμένουν σε διαφορετικά layers.


Αρχιτεκτονική
------------

Η intended data flow είναι:

    prepared DataFrame
        ↓
    FeaturePipeline
        ↓
    runtime feature configuration
        ↓
    MovingAverageCalculator
        ↓
    kind dispatch
        │
        ├── sma
        ├── ema
        ├── wma
        ├── rma
        ├── dema
        ├── tema
        ├── trima
        ├── hma
        ├── zlema
        ├── kama
        └── alma
        ↓
    calculated Series
        ↓
    output column
        ↓
    feature-enriched DataFrame


Runtime ρύθμιση
---------------------
Το calculator έχει σχεδιαστεί ώστε να ταιριάζει με το
nested feature-configuration schema του project.

Conceptual example:

    features = {
        "moving_average": {
            "instances": [
                {
                    "input": "close",
                    "outputs": [
                        {
                            "kind": "sma",
                            "period": 20,
                            "col": "sma_close_20",
                        },
                        {
                            "kind": "ema",
                            "period": 20,
                            "col": "ema_close_20",
                        },
                        {
                            "kind": "ema",
                            "period": 50,
                            "col": "ema_close_50",
                        },
                        {
                            "kind": "hma",
                            "period": 20,
                            "col": "hma_close_20",
                        },
                    ],
                },
            ],
        },
    }

Το feature dictionary αποτελεί responsibility του
FeaturePipeline.

Ο calculator βλέπει μόνο τα resolved runtime parameters:

    input_column
    output_column
    kind
    period
    optional kind-specific parameters


Γιατί το `kind` είναι runtime parameter
----------------------------------------
Δεν αντιμετωπίζουμε:

    sma
    ema
    wma
    hma

ως διαφορετικά top-level logical features.

Αντίθετα χρησιμοποιούμε:

    moving_average
        ↓
    kind

επειδή όλα ανήκουν στην ίδια conceptual feature family.

Έτσι:

    Feature Registry
        -> ΤΙ feature family υπάρχει

    Runtime Configuration
        -> ΠΟΙΑ συγκεκριμένη moving-average παραλλαγή θέλουμε

    MovingAverageCalculator
        -> ΠΩΣ υπολογίζεται μαθηματικά


Historical-information policy
-----------------------------
Όλες οι implementations του module είναι trailing /
historical calculations.

Ένα output στο observation t χρησιμοποιεί μόνο:

    P_t
    P_{t-1}
    P_{t-2}
    ...

και όχι future observations:

    P_{t+1}
    P_{t+2}

Άρα το module δεν εισάγει από μόνο του look-ahead leakage.

Παρ' όλα αυτά, το downstream strategy / backtesting layer
πρέπει να αποφασίζει πότε ένα feature θεωρείται διαθέσιμο
για trading decisions.


Warm-up observations
--------------------
Οι moving averages χρειάζονται ιστορικά observations.

Για παράδειγμα:

    SMA(period=20)

δεν μπορεί να θεωρηθεί πλήρως υπολογισμένη πριν υπάρξουν
20 observations.

Για αυτό οι implementations χρησιμοποιούν συντηρητικά
NaN values στα αρχικά warm-up observations όπου απαιτείται.

Τα NaN αυτά είναι mathematical consequence του rolling
window και όχι αυτόματα data-quality problem.


Current scope
-------------
Το module χειρίζεται moving averages με ένα primary input
price Series.

Δεν υποστηρίζει ακόμη VWMA επειδή:

    VWMA
        ↓
    price input
        +
    volume input

και επομένως απαιτεί explicit design για auxiliary /
multi-column feature inputs.

Δεν προσθέτουμε αυτό το abstraction πρόωρα μόνο για μία
περίπτωση.
"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Real
from typing import Any

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# Υποστηριζόμενοι τύποι κινητού μέσου
# ---------------------------------------------------------------------
#
# Το tuple αποτελεί centralized definition των canonical
# runtime identifiers που αναγνωρίζει ο calculator.
#
# Δεν δημιουργούμε aliases όπως:
#
#     exponential
#     exp
#     simple
#     hull
#
# γιατί θέλουμε experiment configurations με ένα σταθερό,
# αναπαραγώγιμο λεξιλόγιο.
#
SUPPORTED_MOVING_AVERAGE_KINDS: tuple[str, ...] = (
    "sma",
    "ema",
    "wma",
    "rma",
    "dema",
    "tema",
    "trima",
    "hma",
    "zlema",
    "kama",
    "alma",
)


@dataclass(frozen=True)
class MovingAverageCalculator:
    """
    Calculator για historical moving-average features.

    Σημειώσεις
    -----
    Η class είναι intentionally stateless.

    Δεν αποθηκεύει:

        input column
        output column
        period
        kind

    ως object state.

    Αυτές οι τιμές αποτελούν runtime feature-instance
    configuration και περνούν στην public method:

        add_moving_average()

    Ο διαχωρισμός είναι:

        FeaturePipeline
            -> orchestration / configuration

        MovingAverageCalculator
            -> mathematical implementation


    Το component επίσης δεν μεταβάλλει caller-owned
    DataFrames in-place.

    Η public calculation method δημιουργεί defensive copy
    και επιστρέφει νέο DataFrame.
    """

    def add_moving_average(
        self,
        df: pd.DataFrame,
        *,
        input_column: str,
        output_column: str,
        kind: str,
        period: int,
        **parameters: Any,
    ) -> pd.DataFrame:
        """
        Προσθέτει ένα configured moving average σε νέο DataFrame.

        Παράμετροι
        ----------
        df : pd.DataFrame
            Το prepared market dataset.

        input_column : str
            Η column πάνω στην οποία θα εφαρμοστεί
            ο moving-average calculation.

            Συνήθως:

                "close"

            αλλά μπορεί να είναι οποιαδήποτε numerical Series,
            για παράδειγμα:

                "open"
                "high"
                "low"

        output_column : str
            Το explicit όνομα της νέας feature column.

            Παραδείγματα:

                "sma_close_20"
                "ema_close_50"
                "hma_close_20"

            Το calculator δεν δημιουργεί αυτόματα column names.

            Το naming αποτελεί responsibility του runtime
            experiment configuration.

        kind : str
            Το moving-average algorithm.

            Supported values:

                "sma"
                "ema"
                "wma"
                "rma"
                "dema"
                "tema"
                "trima"
                "hma"
                "zlema"
                "kama"
                "alma"

        period : int
            Το primary lookback / smoothing period.

            Πρέπει να είναι positive integer.

        **parameters : Any
            Optional kind-specific parameters.

            Για KAMA:

                fast_period : int
                    Default:
                    2

                slow_period : int
                    Default:
                    30

            Για ALMA:

                offset : float
                    Default:
                    0.85

                sigma : float
                    Default:
                    6.0

            Τα υπόλοιπα moving-average kinds δεν δέχονται
            additional parameters στην τρέχουσα implementation.

        Επιστρέφει
        -------
        pd.DataFrame
            Νέο DataFrame που περιέχει την calculated
            moving-average column.

        Εξαιρέσεις
        ------
        KeyError
            Αν η input_column δεν υπάρχει στο DataFrame.

        TypeError
            Αν:

            - input_column / output_column / kind δεν είναι strings,
            - period δεν είναι integer,
            - η input Series δεν είναι numeric,
            - kind-specific parameter έχει invalid type.

        ValueError
            Αν:

            - κάποιο string parameter είναι empty,
            - period <= 0,
            - το kind δεν υποστηρίζεται,
            - υπάρχουν unsupported parameters,
            - KAMA parameters είναι invalid,
            - ALMA parameters είναι invalid.

        Σημειώσεις
        -----
        Η execution flow είναι:

            DataFrame
                ↓
            defensive copy
                ↓
            common validation
                ↓
            kind normalization
                ↓
            kind-specific parameter resolution
                ↓
            mathematical dispatch
                ↓
            calculated Series
                ↓
            output assignment
                ↓
            enriched DataFrame


        Παραδείγματα
        ------------
        EMA:

            calculator.add_moving_average(
                df,
                input_column="close",
                output_column="ema_close_20",
                kind="ema",
                period=20,
            )

        KAMA:

            calculator.add_moving_average(
                df,
                input_column="close",
                output_column="kama_close_10",
                kind="kama",
                period=10,
                fast_period=2,
                slow_period=30,
            )

        ALMA:

            calculator.add_moving_average(
                df,
                input_column="close",
                output_column="alma_close_20",
                kind="alma",
                period=20,
                offset=0.85,
                sigma=6.0,
            )
        """

        # -------------------------------------------------------------
        # Στάδιο 1: Αμυντικό αντίγραφο
        # -------------------------------------------------------------
        #
        # Δεν μεταβάλλουμε το DataFrame που ανήκει στον caller.
        #
        # Αυτό είναι ιδιαίτερα σημαντικό σε research notebooks,
        # όπου το ίδιο prepared dataset μπορεί να χρησιμοποιείται
        # από πολλά διαφορετικά experiments.
        #
        result = df.copy()

        # -------------------------------------------------------------
        # Στάδιο 2: Έλεγχος αναγνωριστικών στηλών
        # -------------------------------------------------------------
        #
        self._validate_column_name(
            input_column,
            parameter_name="input_column",
        )

        self._validate_column_name(
            output_column,
            parameter_name="output_column",
        )

        # -------------------------------------------------------------
        # Στάδιο 3: Έλεγχος ύπαρξης στήλης εισόδου
        # -------------------------------------------------------------
        #
        # Το calculator δεν προσπαθεί να μαντέψει fallback input.
        #
        # Αν το experiment ζητήσει:
        #
        #     input = "close"
        #
        # τότε η συγκεκριμένη column πρέπει πραγματικά να υπάρχει.
        #
        if input_column not in result.columns:

            raise KeyError(
                f"Input column {input_column!r} does not exist "
                "in the DataFrame."
            )

        # -------------------------------------------------------------
        # Στάδιο 4: Έλεγχος αριθμητικής εισόδου
        # -------------------------------------------------------------
        #
        # Moving averages είναι numerical transformations.
        #
        # Δεν κάνουμε silent:
        #
        #     pd.to_numeric(..., errors='coerce')
        #
        # γιατί κάτι τέτοιο θα μπορούσε να μετατρέψει malformed
        # observations σε NaN χωρίς explicit data-quality signal.
        #
        input_series = result[
            input_column
        ]

        if not pd.api.types.is_numeric_dtype(
            input_series
        ):

            raise TypeError(
                f"Input column {input_column!r} must contain "
                "numeric data."
            )

        # -------------------------------------------------------------
        # Στάδιο 5: Κανονικοποίηση και έλεγχος κοινού configuration
        # -------------------------------------------------------------
        #
        normalized_kind = self._normalize_kind(
            kind
        )

        validated_period = self._validate_period(
            period
        )

        # -------------------------------------------------------------
        # Στάδιο 6: Προσδιορισμός παραμέτρων συγκεκριμένου τύπου
        # -------------------------------------------------------------
        #
        # KAMA και ALMA χρειάζονται additional parameters.
        #
        # Τα defaults εφαρμόζονται εδώ, στο mathematical component,
        # και όχι στο FeaturePipeline.
        #
        # Έτσι το pipeline δεν χρειάζεται να γνωρίζει τις λεπτομέρειες
        # κάθε moving-average algorithm.
        #
        resolved_parameters = (
            self._resolve_kind_parameters(
                kind=normalized_kind,
                parameters=parameters,
            )
        )

        # -------------------------------------------------------------
        # Στάδιο 7: Κανονικοποίηση εσωτερικής αριθμητικής αναπαράστασης
        # -------------------------------------------------------------
        #
        # Χρησιμοποιούμε float representation για calculations που
        # περιλαμβάνουν:
        #
        # - weighted sums,
        # - exponential smoothing,
        # - recursive formulas,
        # - προσαρμοστικές σταθερές εξομάλυνσης.
        #
        # Αυτό δεν μεταβάλλει την original input column.
        #
        series = input_series.astype(
            float
        )

        # -------------------------------------------------------------
        # Στάδιο 8: Δρομολόγηση μαθηματικού υπολογισμού
        # -------------------------------------------------------------
        #
        calculated = self._calculate_moving_average(
            series=series,
            kind=normalized_kind,
            period=validated_period,
            parameters=resolved_parameters,
        )

        # -------------------------------------------------------------
        # Στάδιο 9: Ανάθεση εξόδου
        # -------------------------------------------------------------
        #
        # Το output naming είναι explicit runtime configuration.
        #
        # Αν η column υπάρχει ήδη, η pandas assignment semantics
        # αντικαθιστά το υπάρχον column.
        #
        # Δεν προσθέτουμε hidden suffixes ή automatic renaming.
        #
        result[
            output_column
        ] = calculated

        # -------------------------------------------------------------
        # Στάδιο 10: Επιστροφή εμπλουτισμένου DataFrame
        # -------------------------------------------------------------
        #
        return result

    # -----------------------------------------------------------------
    # Έλεγχος ρύθμισης
    # -----------------------------------------------------------------

    @staticmethod
    def _validate_column_name(
        value: str,
        *,
        parameter_name: str,
    ) -> None:
        """
        Validates ένα column-name parameter.

        Παράμετροι
        ----------
        value : str
            Η τιμή προς validation.

        parameter_name : str
            Το όνομα του public parameter για informative errors.

        Εξαιρέσεις
        ------
        TypeError
            Αν το value δεν είναι string.

        ValueError
            Αν το string είναι empty ή whitespace-only.
        """

        if not isinstance(value, str):

            raise TypeError(
                f"{parameter_name} must be a string."
            )

        if not value.strip():

            raise ValueError(
                f"{parameter_name} must not be empty."
            )

    @staticmethod
    def _normalize_kind(
        kind: str,
    ) -> str:
        """
        Normalizes και validates το moving-average kind.

        Παράμετροι
        ----------
        kind : str
            Runtime moving-average identifier.

        Επιστρέφει
        -------
        str
            Lowercase canonical identifier.

        Εξαιρέσεις
        ------
        TypeError
            Αν το kind δεν είναι string.

        ValueError
            Αν το kind είναι empty ή unsupported.

        Σημειώσεις
        -----
        Επιτρέπουμε case-insensitive input:

            "EMA"
                ↓
            "ema"

        αλλά εσωτερικά χρησιμοποιούμε μόνο canonical lowercase
        identifiers.
        """

        if not isinstance(kind, str):
            raise TypeError(
                "kind must be a string."
            )

        normalized_kind = (
            kind
            .strip()
            .lower()
        )

        if not normalized_kind:
            raise ValueError(
                "kind must not be empty."
            )

        if normalized_kind not in SUPPORTED_MOVING_AVERAGE_KINDS:

            raise ValueError(
                f"Unsupported moving-average kind "
                f"{normalized_kind!r}. "
                "Available kinds: "
                f"{list(SUPPORTED_MOVING_AVERAGE_KINDS)}"
            )

        return normalized_kind

    @staticmethod
    def _validate_period(
        period: int,
    ) -> int:
        """
        Validates το primary moving-average period.

        Παράμετροι
        ----------
        period : int
            Lookback / smoothing period.

        Επιστρέφει
        -------
        int
            Το validated period.

        Εξαιρέσεις
        ------
        TypeError
            Αν το period δεν είναι integer.

        ValueError
            Αν period <= 0.

        Σημειώσεις
        -----
        Το bool απορρίπτεται explicit παρότι στην Python:

            isinstance(True, int)

        επιστρέφει True.

        Δεν θέλουμε configuration όπως:

            period=True

        να ερμηνεύεται ως:

            period=1
        """

        if not isinstance(period, int) or isinstance(period, bool):
            raise TypeError(
                "period must be an integer."
            )

        if period <= 0:
            raise ValueError(
                "period must be greater than zero."
            )

        return period

    def _resolve_kind_parameters(
        self,
        *,
        kind: str,
        parameters: dict[str, Any],
    ) -> dict[str, Any]:
        """
        Resolves και validates kind-specific parameters.

        Παράμετροι
        ----------
        kind : str
            Canonical moving-average kind.

        parameters : dict[str, Any]
            Additional runtime parameters.

        Επιστρέφει
        -------
        dict[str, Any]
            Validated parameters με εφαρμοσμένα defaults.

        Εξαιρέσεις
        ------
        TypeError
            Αν kind-specific parameter έχει invalid type.

        ValueError
            Αν:

            - υπάρχει unsupported parameter,
            - parameter value βρίσκεται έξω από valid range.

        Σημειώσεις
        -----
        Τα current parameter schemas είναι:

            SMA / EMA / WMA / RMA /
            DEMA / TEMA / TRIMA /
            HMA / ZLEMA

                no additional parameters


            KAMA

                fast_period
                slow_period


            ALMA

                offset
                sigma


        Δεν αγνοούμε unknown parameters.

        Για παράδειγμα:

            {
                "kind": "ema",
                "period": 20,
                "foo": 123,
            }

        πρέπει να αποτύχει explicit αντί να εκτελεστεί
        silently αγνοώντας το "foo".
        """

        # -------------------------------------------------------------
        # Στάδιο 1: Ορισμός επιτρεπόμενων παραμέτρων
        # -------------------------------------------------------------
        #
        allowed_parameters_by_kind: dict[
            str,
            set[str],
        ] = {
            "kama": {
                "fast_period",
                "slow_period",
            },
            "alma": {
                "offset",
                "sigma",
            },
        }

        allowed_parameters = (
            allowed_parameters_by_kind.get(
                kind,
                set(),
            )
        )

        # -------------------------------------------------------------
        # Στάδιο 2: Εντοπισμός μη υποστηριζόμενων παραμέτρων
        # -------------------------------------------------------------
        #
        unexpected_parameters = (
            set(parameters)
            - allowed_parameters
        )

        if unexpected_parameters:

            raise ValueError(
                f"Moving-average kind {kind!r} does not support "
                "the following parameters: "
                f"{sorted(unexpected_parameters)}."
            )

        # -------------------------------------------------------------
        # Στάδιο 3: Ρύθμιση KAMA
        # -------------------------------------------------------------
        #
        if kind == "kama":

            fast_period = parameters.get(
                "fast_period",
                2,
            )

            slow_period = parameters.get(
                "slow_period",
                30,
            )

            fast_period = (
                self._validate_positive_integer_parameter(
                    fast_period,
                    parameter_name="fast_period",
                )
            )

            slow_period = (
                self._validate_positive_integer_parameter(
                    slow_period,
                    parameter_name="slow_period",
                )
            )

            if fast_period >= slow_period:

                raise ValueError(
                    "KAMA requires fast_period < slow_period."
                )

            return {
                "fast_period": fast_period,
                "slow_period": slow_period,
            }

        # -------------------------------------------------------------
        # Στάδιο 4: Ρύθμιση ALMA
        # -------------------------------------------------------------
        #
        if kind == "alma":

            offset = parameters.get(
                "offset",
                0.85,
            )

            sigma = parameters.get(
                "sigma",
                6.0,
            )

            offset = (
                self._validate_real_parameter(
                    offset,
                    parameter_name="offset",
                )
            )

            sigma = (
                self._validate_real_parameter(
                    sigma,
                    parameter_name="sigma",
                )
            )

            if not 0.0 <= offset <= 1.0:

                raise ValueError(
                    "ALMA offset must be between 0 and 1."
                )

            if sigma <= 0.0:

                raise ValueError(
                    "ALMA sigma must be greater than zero."
                )

            return {
                "offset": offset,
                "sigma": sigma,
            }

        # -------------------------------------------------------------
        # Στάδιο 5: Τύποι χωρίς παραμέτρους
        # -------------------------------------------------------------
        #
        return {}

    @staticmethod
    def _validate_positive_integer_parameter(
        value: Any,
        *,
        parameter_name: str,
    ) -> int:
        """
        Ελέγχει ότι μία παράμετρος αλγορίθμου είναι θετικός ακέραιος.
        """

        if (
            not isinstance(value, int)
            or isinstance(value, bool)
        ):

            raise TypeError(
                f"{parameter_name} must be an integer."
            )

        if value <= 0:

            raise ValueError(
                f"{parameter_name} must be greater than zero."
            )

        return value

    @staticmethod
    def _validate_real_parameter(
        value: Any,
        *,
        parameter_name: str,
    ) -> float:
        """
        Ελέγχει ότι μία παράμετρος αλγορίθμου είναι πραγματικός αριθμός.
        """

        if (
            not isinstance(value, Real)
            or isinstance(value, bool)
        ):

            raise TypeError(
                f"{parameter_name} must be a real number."
            )

        return float(
            value
        )

    # -----------------------------------------------------------------
    # Δρομολόγηση μαθηματικού υπολογισμού
    # -----------------------------------------------------------------

    def _calculate_moving_average(
        self,
        *,
        series: pd.Series,
        kind: str,
        period: int,
        parameters: dict[str, Any],
    ) -> pd.Series:
        """
        Dispatches το request στην κατάλληλη implementation.

        Παράμετροι
        ----------
        series : pd.Series
            Numerical input Series.

        kind : str
            Canonical moving-average kind.

        period : int
            Validated primary period.

        parameters : dict[str, Any]
            Validated kind-specific parameters.

        Επιστρέφει
        -------
        pd.Series
            Calculated moving-average Series.

        Σημειώσεις
        -----
        Το FeaturePipeline δεν πρέπει να γνωρίζει ότι:

            HMA χρησιμοποιεί WMA

        ή ότι:

            DEMA χρησιμοποιεί nested EMA calculations.

        Αυτές είναι mathematical implementation details
        και παραμένουν μέσα στο calculator.
        """

        # -------------------------------------------------------------
        # Στάδιο 1: Ειδικοί αλγόριθμοι με παραμέτρους
        # -------------------------------------------------------------
        #
        if kind == "kama":

            return self._calculate_kama(
                series,
                period,
                fast_period=parameters[
                    "fast_period"
                ],
                slow_period=parameters[
                    "slow_period"
                ],
            )

        if kind == "alma":

            return self._calculate_alma(
                series,
                period,
                offset=parameters[
                    "offset"
                ],
                sigma=parameters[
                    "sigma"
                ],
            )

        # -------------------------------------------------------------
        # Στάδιο 2: Τυπική δρομολόγηση μίας περιόδου
        # -------------------------------------------------------------
        #
        # Το dispatch dictionary κρατά χωριστά:
        #
        #     algorithm selection
        #
        # από:
        #
        #     algorithm implementation
        #
        calculators = {
            "sma": self._calculate_sma,
            "ema": self._calculate_ema,
            "wma": self._calculate_wma,
            "rma": self._calculate_rma,
            "dema": self._calculate_dema,
            "tema": self._calculate_tema,
            "trima": self._calculate_trima,
            "hma": self._calculate_hma,
            "zlema": self._calculate_zlema,
        }

        calculator = calculators[
            kind
        ]

        return calculator(
            series,
            period,
        )

    # -----------------------------------------------------------------
    # SMA
    # -----------------------------------------------------------------

    @staticmethod
    def _calculate_sma(
        series: pd.Series,
        period: int,
    ) -> pd.Series:
        """
        Υπολογίζει τον Simple Moving Average.

        Σημειώσεις
        -----
        Ο SMA ορίζεται ως:

            SMA_t(n)
            =
            1 / n
            *
            Σ P_{t-i}

        για:

            i = 0, ..., n - 1

        Δηλαδή κάθε observation μέσα στο rolling window
        έχει ίσο weight.

        Η pandas:

            rolling(window=n).mean()

        εφαρμόζει trailing rolling mean.

        Το:

            min_periods=period

        σημαίνει ότι απαιτούμε πλήρες historical window πριν
        θεωρήσουμε το feature διαθέσιμο.
        """

        return (
            series
            .rolling(
                window=period,
                min_periods=period,
            )
            .mean()
        )

    # -----------------------------------------------------------------
    # EMA
    # -----------------------------------------------------------------

    @staticmethod
    def _calculate_ema(
        series: pd.Series,
        period: int,
    ) -> pd.Series:
        """
        Υπολογίζει τον Exponential Moving Average.

        Σημειώσεις
        -----
        Ο recursive EMA γράφεται:

            EMA_t
            =
            α P_t
            +
            (1 - α) EMA_{t-1}

        όπου για span n:

            α
            =
            2 / (n + 1)

        Η pandas:

            ewm(
                span=period,
                adjust=False,
            ).mean()

        χρησιμοποιεί τη recursive μορφή.

        Το:

            adjust=False

        είναι σημαντική explicit design choice.

        Δεν χρησιμοποιούμε τη normalized finite-history μορφή
        του adjust=True.

        Το:

            min_periods=period

        κρατά τα warm-up observations ως NaN μέχρι να υπάρξει
        τουλάχιστον period observations.
        """

        return (
            series
            .ewm(
                span=period,
                adjust=False,
                min_periods=period,
            )
            .mean()
        )

    # -----------------------------------------------------------------
    # WMA
    # -----------------------------------------------------------------

    @staticmethod
    def _calculate_wma(
        series: pd.Series,
        period: int,
    ) -> pd.Series:
        """
        Υπολογίζει τον γραμμικά Weighted Moving Average.

        Σημειώσεις
        -----
        Χρησιμοποιούμε linearly increasing weights:

            1, 2, 3, ..., n

        Το πιο πρόσφατο observation παίρνει το μεγαλύτερο weight.

        Ο WMA είναι:

                      Σ w_i P_i
            WMA_t = -------------
                         Σ w_i

        όπου:

            w_i = 1, 2, ..., n

        Παράδειγμα για period=3:

            prices:
                P_{t-2}, P_{t-1}, P_t

            weights:
                1,       2,       3

        Άρα:

            WMA_t
            =
            (
                1 P_{t-2}
                +
                2 P_{t-1}
                +
                3 P_t
            )
            /
            6
        """

        # -------------------------------------------------------------
        # Στάδιο 1: Κατασκευή ντετερμινιστικών γραμμικών βαρών
        # -------------------------------------------------------------
        #
        weights = np.arange(
            1,
            period + 1,
            dtype=float,
        )

        weight_sum = weights.sum()

        # -------------------------------------------------------------
        # Στάδιο 2: Εφαρμογή σταθμισμένου εσωτερικού γινομένου ανά rolling window
        # -------------------------------------------------------------
        #
        # raw=True σημαίνει ότι η rolling apply callback λαμβάνει
        # NumPy ndarray αντί για pandas Series.
        #
        # Αυτό είναι κατάλληλο εδώ επειδή χρειαζόμαστε καθαρό
        # αριθμητικό εσωτερικό γινόμενο.
        #
        return (
            series
            .rolling(
                window=period,
                min_periods=period,
            )
            .apply(
                lambda window: (
                    np.dot(
                        window,
                        weights,
                    )
                    / weight_sum
                ),
                raw=True,
            )
        )

    # -----------------------------------------------------------------
    # RMA / Wilder Moving Average
    # -----------------------------------------------------------------

    @staticmethod
    def _calculate_rma(
        series: pd.Series,
        period: int,
    ) -> pd.Series:
        """
        Υπολογίζει τον Wilder / Running Moving Average.

        Σημειώσεις
        -----
        Η RMA χρησιμοποιεί Wilder-style recursive smoothing.

        Μετά το initial SMA seed:

            RMA_t
            =
            (
                (n - 1) RMA_{t-1}
                +
                P_t
            )
            /
            n

        Ισοδύναμα η smoothing factor είναι:

            α = 1 / n

        αντί για τον EMA factor:

            α = 2 / (n + 1)

        Χρησιμοποιούμε explicit SMA initialization ώστε η
        mathematical convention να είναι εμφανής μέσα στον
        source code.
        """

        # -------------------------------------------------------------
        # Στάδιο 1: Υπολογισμός πιθανών αρχικών τιμών SMA
        # -------------------------------------------------------------
        #
        seed_series = (
            series
            .rolling(
                window=period,
                min_periods=period,
            )
            .mean()
        )

        result = pd.Series(
            np.nan,
            index=series.index,
            dtype=float,
        )

        valid_seed_positions = np.flatnonzero(
            seed_series
            .notna()
            .to_numpy()
        )

        if len(valid_seed_positions) == 0:

            return result

        # -------------------------------------------------------------
        # Στάδιο 2: Αρχικοποίηση αναδρομικής Series
        # -------------------------------------------------------------
        #
        seed_position = int(
            valid_seed_positions[0]
        )

        result.iloc[
            seed_position
        ] = seed_series.iloc[
            seed_position
        ]

        # -------------------------------------------------------------
        # Στάδιο 3: Αναδρομή Wilder
        # -------------------------------------------------------------
        #
        for position in range(
            seed_position + 1,
            len(series),
        ):

            current_value = series.iloc[
                position
            ]

            previous_rma = result.iloc[
                position - 1
            ]

            if pd.isna(
                current_value
            ):
                continue

            # Αν η recursion έχει διακοπεί από missing values,
            # επιτρέπουμε restart μόνο όταν υπάρχει ξανά πλήρες
        # κυλιόμενο παράθυρο.
            #
            if pd.isna(
                previous_rma
            ):

                restart_seed = (
                    seed_series.iloc[
                        position
                    ]
                )

                if pd.notna(
                    restart_seed
                ):

                    result.iloc[
                        position
                    ] = restart_seed

                continue

            result.iloc[
                position
            ] = (
                (
                    (period - 1)
                    * previous_rma
                )
                + current_value
            ) / period

        return result

    # -----------------------------------------------------------------
    # DEMA
    # -----------------------------------------------------------------

    def _calculate_dema(
        self,
        series: pd.Series,
        period: int,
    ) -> pd.Series:
        """
        Υπολογίζει τον Double Exponential Moving Average.

        Σημειώσεις
        -----
        Ο DEMA είναι:

            DEMA
            =
            2 EMA_1
            -
            EMA_2

        όπου:

            EMA_1 = EMA(P)

            EMA_2 = EMA(EMA_1)

        Παρά το όνομα, δεν σημαίνει απλώς EMA με διπλάσιο
        smoothing factor.

        Είναι combination δύο exponential smoothings με στόχο
        μικρότερο lag σε σχέση με τον απλό EMA.
        """

        ema_1 = self._calculate_ema(
            series,
            period,
        )

        ema_2 = self._calculate_ema(
            ema_1,
            period,
        )

        return (
            2.0
            * ema_1
            - ema_2
        )

    # -----------------------------------------------------------------
    # TEMA
    # -----------------------------------------------------------------

    def _calculate_tema(
        self,
        series: pd.Series,
        period: int,
    ) -> pd.Series:
        """
        Υπολογίζει τον Triple Exponential Moving Average.

        Σημειώσεις
        -----
        Ο TEMA είναι:

            TEMA
            =
            3 EMA_1
            -
            3 EMA_2
            +
            EMA_3

        όπου:

            EMA_1 = EMA(P)

            EMA_2 = EMA(EMA_1)

            EMA_3 = EMA(EMA_2)

        Το construction έχει στόχο τη μείωση smoothing lag
        χωρίς απλή μείωση του period.
        """

        ema_1 = self._calculate_ema(
            series,
            period,
        )

        ema_2 = self._calculate_ema(
            ema_1,
            period,
        )

        ema_3 = self._calculate_ema(
            ema_2,
            period,
        )

        return (
            3.0
            * ema_1
            - 3.0
            * ema_2
            + ema_3
        )

    # -----------------------------------------------------------------
    # TRIMA
    # -----------------------------------------------------------------

    def _calculate_trima(
        self,
        series: pd.Series,
        period: int,
    ) -> pd.Series:
        """
        Υπολογίζει τον Triangular Moving Average.

        Σημειώσεις
        -----
        Ο TRIMA μπορεί να κατασκευαστεί ως SMA ενός SMA.

        Τα δύο internal windows επιλέγονται έτσι ώστε το
        effective triangular window να έχει συνολικό period n.

        Για odd n:

            n1 = (n + 1) / 2
            n2 = (n + 1) / 2

        Για even n:

            n1 = n / 2
            n2 = n / 2 + 1

        Παράδειγμα:

            period = 5

            SMA(3)
                ↓
            SMA(3)

        Παράγει triangular weighting πάνω στα original prices.
        """

        if period % 2 == 0:

            first_period = (
                period // 2
            )

            second_period = (
                first_period
                + 1
            )

        else:

            first_period = (
                period + 1
            ) // 2

            second_period = (
                first_period
            )

        first_sma = self._calculate_sma(
            series,
            first_period,
        )

        return self._calculate_sma(
            first_sma,
            second_period,
        )

    # -----------------------------------------------------------------
    # HMA
    # -----------------------------------------------------------------

    def _calculate_hma(
        self,
        series: pd.Series,
        period: int,
    ) -> pd.Series:
        """
        Υπολογίζει τον Hull Moving Average.

        Σημειώσεις
        -----
        Η HMA χρησιμοποιεί Weighted Moving Averages.

        Conceptually:

            HMA(n)
            =
            WMA(
                2 WMA(P, n/2)
                -
                WMA(P, n),
                sqrt(n),
            )

        Δηλαδή:

            prices
                ├── WMA(n/2)
                │
                └── WMA(n)
                     ↓
            2 * short WMA - long WMA
                     ↓
                WMA(sqrt(n))
                     ↓
                    HMA

        Για integer windows χρησιμοποιούμε:

            floor(n / 2)

        για το half period και:

            round(sqrt(n))

        για το final smoothing period.

        Και τα δύο περιορίζονται σε minimum value 1.
        """

        half_period = max(
            1,
            period // 2,
        )

        sqrt_period = max(
            1,
            int(
                round(
                    np.sqrt(
                        period
                    )
                )
            ),
        )

        half_wma = self._calculate_wma(
            series,
            half_period,
        )

        full_wma = self._calculate_wma(
            series,
            period,
        )

        raw_hma = (
            2.0
            * half_wma
            - full_wma
        )

        return self._calculate_wma(
            raw_hma,
            sqrt_period,
        )

    # -----------------------------------------------------------------
    # ZLEMA
    # -----------------------------------------------------------------

    def _calculate_zlema(
        self,
        series: pd.Series,
        period: int,
    ) -> pd.Series:
        """
        Υπολογίζει τον Zero-Lag Exponential Moving Average.

        Σημειώσεις
        -----
        Η βασική ιδέα είναι να αφαιρεθεί μέρος του lag από
        την input price series πριν εφαρμοστεί EMA.

        Χρησιμοποιούμε lag:

            lag
            =
            floor(
                (period - 1) / 2
            )

        και de-lagged input:

            Z_t
            =
            P_t
            +
            (
                P_t
                -
                P_{t-lag}
            )

        δηλαδή:

            Z_t
            =
            2 P_t
            -
            P_{t-lag}

        Μετά εφαρμόζεται:

            EMA(Z_t, period)

        Δεν χρησιμοποιείται future observation.
        Η shift(lag) κοιτάζει μόνο προς το παρελθόν.
        """

        lag = (
            period - 1
        ) // 2

        if lag == 0:

            adjusted_series = (
                series.copy()
            )

        else:

            lagged_series = (
                series.shift(
                    lag
                )
            )

            adjusted_series = (
                series
                + (
                    series
                    - lagged_series
                )
            )

        return self._calculate_ema(
            adjusted_series,
            period,
        )

    # -----------------------------------------------------------------
    # KAMA
    # -----------------------------------------------------------------

    @staticmethod
    def _calculate_kama(
        series: pd.Series,
        period: int,
        *,
        fast_period: int,
        slow_period: int,
    ) -> pd.Series:
        """
        Υπολογίζει τον Kaufman Adaptive Moving Average.

        Παράμετροι
        ----------
        series : pd.Series
            Input numerical Series.

        period : int
            Efficiency-ratio lookback.

        fast_period : int
            Fast smoothing period.

        slow_period : int
            Slow smoothing period.

        Επιστρέφει
        -------
        pd.Series
            KAMA Series.

        Σημειώσεις
        -----
        Η KAMA προσαρμόζει δυναμικά το smoothing σύμφωνα με
        την directional efficiency της αγοράς.


        Stage 1: Directional change
        ---------------------------

            Change_t
            =
            |P_t - P_{t-n}|


        Stage 2: Path volatility
        ------------------------

            Volatility_t
            =
            Σ |P_i - P_{i-1}|


        Stage 3: Efficiency Ratio
        -------------------------

            ER_t
            =
            Change_t
            /
            Volatility_t

        Θεωρητικά:

            0 <= ER <= 1

        ER κοντά στο 1 σημαίνει ότι η τιμή κινήθηκε σχετικά
        αποτελεσματικά προς μία κατεύθυνση.

        ER κοντά στο 0 σημαίνει περισσότερο noisy / oscillating
        path.


        Stage 4: Adaptive smoothing constant
        ------------------------------------

            fast_alpha
            =
            2 / (fast_period + 1)

            slow_alpha
            =
            2 / (slow_period + 1)

            SC_t
            =
            [
                ER_t
                *
                (
                    fast_alpha
                    -
                    slow_alpha
                )
                +
                slow_alpha
            ]²


        Stage 5: Recursive KAMA
        -----------------------

            KAMA_t
            =
            KAMA_{t-1}
            +
            SC_t
            *
            (
                P_t
                -
                KAMA_{t-1}
            )


        Όταν η rolling volatility είναι ακριβώς zero,
        η price path είναι flat.

        Σε αυτή την περίπτωση χρησιμοποιούμε:

            ER = 0

        αντί για undefined:

            0 / 0
        """

        # -------------------------------------------------------------
        # Στάδιο 1: Απόλυτη κατευθυντική μεταβολή
        # -------------------------------------------------------------
        #
        directional_change = (
            series
            .diff(
                periods=period
            )
            .abs()
        )

        # -------------------------------------------------------------
        # Στάδιο 2: Συνολική διαδρομή
        # -------------------------------------------------------------
        #
        one_period_change = (
            series
            .diff()
            .abs()
        )

        volatility = (
            one_period_change
            .rolling(
                window=period,
                min_periods=period,
            )
            .sum()
        )

        # -------------------------------------------------------------
        # Στάδιο 3: Λόγος αποδοτικότητας
        # -------------------------------------------------------------
        #
        efficiency_ratio = (
            directional_change
            / volatility
        )

        # Flat window:
        #
        #     directional change = 0
        #     volatility         = 0
        #
        # Το mathematical ratio είναι 0/0.
        #
        # Για KAMA θεωρούμε conservative:
        #
        #     ER = 0
        #
        efficiency_ratio = (
            efficiency_ratio
            .mask(
                volatility.eq(
                    0.0
                ),
                0.0,
            )
        )

        # -------------------------------------------------------------
        # Στάδιο 4: Γρήγοροι / αργοί coefficients εξομάλυνσης
        # -------------------------------------------------------------
        #
        fast_alpha = (
            2.0
            / (
                fast_period
                + 1.0
            )
        )

        slow_alpha = (
            2.0
            / (
                slow_period
                + 1.0
            )
        )

        smoothing_constant = (
            (
                efficiency_ratio
                * (
                    fast_alpha
                    - slow_alpha
                )
                + slow_alpha
            )
            ** 2
        )

        # -------------------------------------------------------------
        # Στάδιο 5: Αρχική τιμή SMA
        # -------------------------------------------------------------
        #
        seed_series = (
            series
            .rolling(
                window=period,
                min_periods=period,
            )
            .mean()
        )

        result = pd.Series(
            np.nan,
            index=series.index,
            dtype=float,
        )

        valid_seed_positions = np.flatnonzero(
            seed_series
            .notna()
            .to_numpy()
        )

        if len(valid_seed_positions) == 0:

            return result

        seed_position = int(
            valid_seed_positions[0]
        )

        result.iloc[
            seed_position
        ] = seed_series.iloc[
            seed_position
        ]

        # -------------------------------------------------------------
        # Στάδιο 6: Προσαρμοστική αναδρομή
        # -------------------------------------------------------------
        #
        for position in range(
            seed_position + 1,
            len(series),
        ):

            current_price = (
                series.iloc[
                    position
                ]
            )

            previous_kama = (
                result.iloc[
                    position - 1
                ]
            )

            current_sc = (
                smoothing_constant.iloc[
                    position
                ]
            )

            if (
                pd.isna(current_price)
                or pd.isna(current_sc)
            ):
                continue

            # Αν έχει προηγηθεί missing-data interruption,
            # ξαναρχίζουμε μόνο όταν υπάρχει valid full-window seed.
            #
            if pd.isna(
                previous_kama
            ):

                restart_seed = (
                    seed_series.iloc[
                        position
                    ]
                )

                if pd.notna(
                    restart_seed
                ):

                    result.iloc[
                        position
                    ] = restart_seed

                continue

            result.iloc[
                position
            ] = (
                previous_kama
                + current_sc
                * (
                    current_price
                    - previous_kama
                )
            )

        return result

    # -----------------------------------------------------------------
    # ALMA
    # -----------------------------------------------------------------

    @staticmethod
    def _calculate_alma(
        series: pd.Series,
        period: int,
        *,
        offset: float,
        sigma: float,
    ) -> pd.Series:
        """
        Υπολογίζει τον Arnaud Legoux Moving Average.

        Παράμετροι
        ----------
        series : pd.Series
            Input numerical Series.

        period : int
            Rolling window length.

        offset : float
            Μετακινεί το κέντρο της Gaussian weighting curve.

            Συνήθως:

                0.85

        sigma : float
            Ελέγχει το width της Gaussian distribution.

            Συνήθως:

                6.0

        Επιστρέφει
        -------
        pd.Series
            ALMA Series.

        Σημειώσεις
        -----
        Η ALMA χρησιμοποιεί Gaussian weights.

        Για positions:

            i = 0, ..., n - 1

        ορίζουμε:

            m
            =
            offset
            *
            (n - 1)

        και:

            s
            =
            n / sigma

        Τα unnormalized weights είναι:

            w_i
            =
            exp(
                -
                (i - m)²
                /
                (2 s²)
            )

        και στη συνέχεια:

            ALMA_t
            =
            Σ w_i P_i
            /
            Σ w_i

        Το offset επιτρέπει το Gaussian center να βρίσκεται
        πιο κοντά στα recent observations χωρίς να χρησιμοποιείται
        future information.
        """

        # -------------------------------------------------------------
        # Στάδιο 1: Παράμετροι θέσης Gaussian
        # -------------------------------------------------------------
        #
        center = (
            offset
            * (
                period - 1
            )
        )

        width = (
            period
            / sigma
        )

        positions = np.arange(
            period,
            dtype=float,
        )

        # -------------------------------------------------------------
        # Στάδιο 2: Gaussian βάρη
        # -------------------------------------------------------------
        #
        weights = np.exp(
            -(
                (
                    positions
                    - center
                )
                ** 2
            )
            / (
                2.0
                * (
                    width
                    ** 2
                )
            )
        )

        weight_sum = (
            weights.sum()
        )

        # -------------------------------------------------------------
        # Στάδιο 3: Σταθμισμένος κυλιόμενος υπολογισμός
        # -------------------------------------------------------------
        #
        return (
            series
            .rolling(
                window=period,
                min_periods=period,
            )
            .apply(
                lambda window: (
                    np.dot(
                        window,
                        weights,
                    )
                    / weight_sum
                ),
                raw=True,
            )
        )

    # -----------------------------------------------------------------
    # Μελλοντικά στάδια
    # -----------------------------------------------------------------
    #
    # 1. VWMA
    #
    #    Volume Weighted Moving Average:
    #
    #        VWMA
    #        =
    #        Σ(P_i V_i)
    #        /
    #        ΣV_i
    #
    #    Χρειάζεται δεύτερο input:
    #
    #        price
    #        +
    #        volume
    #
    #    Πριν υλοποιηθεί πρέπει να αποφασιστεί το generic
    #    auxiliary-input configuration του FeaturePipeline.
    #
    #
    # 2. Additional specialized moving averages
    #
    #    Πιθανές μελλοντικές implementations:
    #
    #    - T3
    #    - LSMA
    #    - McGinley Dynamic
    #
    #    Δεν προστίθενται πριν υπάρξει πραγματικό research use case.
    #
    #
    # 3. Feature transforms
    #
    #    Moving-average transforms όπως:
    #
    #        slope
    #        distance from price
    #        fast / slow ratio
    #        crossover state
    #
    #    δεν πρέπει να προστεθούν εδώ.
    #
    #    Αυτά είναι reusable transforms και πρέπει να ανήκουν
    #    σε ξεχωριστό transform layer.
    #
    #
    # 4. Output dependency relationships
    #
    #    Παράδειγμα:
    #
    #        ema_20
    #            ↓
    #        distance_from_close
    #
    #    Η orchestration τέτοιων dependencies δεν αποτελεί
    #    responsibility του MovingAverageCalculator.


__all__ = [
    "SUPPORTED_MOVING_AVERAGE_KINDS",
    "MovingAverageCalculator",
]
