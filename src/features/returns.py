"""
Εργαλεία υπολογισμού αποδόσεων.

Το module αυτό περιέχει τη μαθηματική implementation
των βασικών financial return features.

Υποστηριζόμενοι υπολογισμοί
---------------------------

Simple return:

    r_t = P_t / P_{t-1} - 1

Log return:

    log_r_t = log(P_t) - log(P_{t-1})

Cumulative simple return:

    R_t = Π(1 + r_i) - 1


Βασική αρχή
-----------
Το ReturnCalculator είναι calculation component.

Αναλαμβάνει:

    input column
        ↓
    mathematical transformation
        ↓
    optional transition mask
        ↓
    output column

Δεν αναλαμβάνει:

- feature registry lookup,
- dependency resolution,
- runtime configuration parsing,
- loading,
- validation του market dataset,
- cleaning,
- timestamp handling,
- gap detection,
- gap classification,
- market-calendar interpretation,
- transforms όπως slope / ratio / normalization.

Αυτές οι ευθύνες ανήκουν σε άλλα layers.


Fixed-frequency transition masking
----------------------------------
Για fixed-frequency analysis δεν αρκεί δύο observations
να είναι απλώς διαδοχικές rows στο DataFrame.

Για παράδειγμα, σε 30-minute FX data:

    Friday close
        ↓
    Sunday open

οι δύο observations είναι διαδοχικές μέσα στο DataFrame,
αλλά το temporal transition δεν είναι 30 minutes.

Η απόφαση για το ποια transitions είναι valid δεν ανήκει
στο ReturnCalculator.

Ένα upstream component μπορεί να δημιουργήσει boolean mask:

    True
        -> το transition επιτρέπεται για fixed-frequency analysis

    False
        -> το transition δεν επιτρέπεται

και να το περάσει στον calculator:

    calculator.add_simple_returns(
        df,
        price_column="close",
        output_column="simple_return",
        valid_transition_mask=valid_transition_mask,
    )

Ο ReturnCalculator δεν γνωρίζει γιατί μία mask value είναι False.

Δεν γνωρίζει έννοιες όπως:

- weekend,
- expected closure,
- suspicious gap,
- holiday,
- market session.

Απλώς εφαρμόζει το ήδη αποφασισμένο analytical mask.

Για invalid transitions δεν διαγράφεται row και δεν αλλάζει
η price observation.

Το corresponding return γίνεται:

    NaN

Έτσι αποφεύγουμε να παρουσιάσουμε, για παράδειγμα,
ένα weekend price movement ως 30-minute return.


Runtime ρύθμιση
---------------------
Το input και το output column περνούν στις public methods.

Παράδειγμα:

    calculator.add_simple_returns(
        df,
        price_column="close",
        output_column="close_return",
    )

ή:

    calculator.add_simple_returns(
        df,
        price_column="open",
        output_column="open_return",
    )

Έτσι το ίδιο calculator μπορεί να υπολογίζει πολλαπλά
instances του ίδιου mathematical feature.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal

import numpy as np
import pandas as pd


ReturnType = Literal[
    "simple",
    "log",
]

SUPPORTED_RETURN_TYPES: tuple[ReturnType, ...] = (
    "simple",
    "log",
)

CANONICAL_RETURN_COLUMNS: Mapping[
    ReturnType,
    str,
] = MappingProxyType(
    {
        "simple": "simple_return",
        "log": "log_return",
    }
)


def get_canonical_return_column(
    return_type: object,
) -> str:
    """
    Επιστρέφει την canonical column ενός logical return type.

    Παράμετροι
    ----------
    return_type : object
        Η logical επιλογή return calculation.

        Υποστηρίζονται:

        - ``"simple"``
        - ``"log"``

    Επιστρέφει
    ----------
    str
        Το σταθερό canonical column name:

        - ``"simple_return"`` για ``"simple"``
        - ``"log_return"`` για ``"log"``

    Εξαιρέσεις
    ----------
    TypeError
        Αν το ``return_type`` δεν είναι string.

    ValueError
        Αν το string δεν είναι υποστηριζόμενος return type.

    Σημειώσεις
    ----------
    Η function αποτελεί το μοναδικό mapping ανάμεσα στο logical
    configuration και στα canonical return-column names.

    Δεν γίνεται silent normalization. Για παράδειγμα, το ``"LOG"``
    απορρίπτεται αντί να μετατραπεί αυθαίρετα σε ``"log"``.
    """

    if not isinstance(return_type, str):
        raise TypeError("Το return_type πρέπει να είναι string.")

    try:
        return CANONICAL_RETURN_COLUMNS[return_type]
    except KeyError as error:
        raise ValueError(
            f"Μη υποστηριζόμενο return_type {return_type!r}. "
            f"Διαθέσιμες τιμές: {SUPPORTED_RETURN_TYPES}."
        ) from error


@dataclass(frozen=True)
class ReturnCalculator:
    """
    Calculator για βασικά financial returns.

    Σημειώσεις
    -----
    Η class δεν κρατά feature-instance configuration.

    Δηλαδή parameters όπως:

        input column
        output column
        optional transition mask

    περνούν στις αντίστοιχες calculation methods.

    Ο διαχωρισμός είναι:

        FeaturePipeline
            -> orchestration / configuration

        FixedFrequencyTransitionPolicy
            -> analytical transition eligibility

        ReturnCalculator
            -> mathematical implementation / mask application

    Το component δεν μεταβάλλει caller-owned DataFrames
    in-place.

    Κάθε public calculation method δημιουργεί copy
    και επιστρέφει νέο DataFrame.

    Το optional transition mask αποτελεί ήδη ληφθείσα
    analytical απόφαση.

    Ο calculator δεν παράγει και δεν ερμηνεύει το mask.
    """

    def add_simple_returns(
        self,
        df: pd.DataFrame,
        price_column: str = "close",
        output_column: str = CANONICAL_RETURN_COLUMNS["simple"],
        valid_transition_mask: pd.Series | None = None,
    ) -> pd.DataFrame:
        """
        Προσθέτει simple returns σε νέο DataFrame.

        Παράμετροι
        ----------
        df : pd.DataFrame
            Το prepared market dataset.

        price_column : str
            Η price column πάνω στην οποία θα εφαρμοστεί
            ο return calculation.

            Default:
            "close"

        output_column : str
            Το όνομα της νέας return column.

            Default:
            "simple_return"

        valid_transition_mask : pd.Series | None
            Optional boolean Series που δηλώνει ποια temporal
            transitions επιτρέπεται να χρησιμοποιηθούν στο
            return analysis.

            Για κάθε row:

                True
                    Το calculated return διατηρείται.

                False
                    Το calculated return αντικαθίσταται με NaN.

            Default:

                None

            Αν είναι None, δεν εφαρμόζεται temporal masking
            και η method συμπεριφέρεται όπως η αρχική
            implementation.

            Το mask πρέπει:

            - να είναι pandas Series,
            - να έχει boolean dtype,
            - να έχει ακριβώς το ίδιο index με το df.

        Επιστρέφει
        -------
        pd.DataFrame
            Νέο DataFrame με την calculated output column.

        Εξαιρέσεις
        ------
        KeyError
            Αν η price_column δεν υπάρχει στο DataFrame.

        TypeError
            Αν το valid_transition_mask δόθηκε αλλά:

            - δεν είναι pandas Series,
            - δεν έχει boolean dtype.

        ValueError
            Αν το valid_transition_mask δεν έχει ακριβώς
            το ίδιο pandas index με το input DataFrame.

        Σημειώσεις
        -----
        Ο simple return ορίζεται:

            r_t = P_t / P_{t-1} - 1

        Η pandas pct_change() υπολογίζει:

            current / previous - 1

        άρα αντιστοιχεί ακριβώς στον financial formula.

        Η πρώτη observation έχει NaN επειδή δεν υπάρχει
        προηγούμενη τιμή P_{t-1}.

        Αν δοθεί valid_transition_mask, πρώτα υπολογίζεται
        μαθηματικά ο return και μετά εφαρμόζεται:

            returns.where(valid_transition_mask)

        Η pandas Series.where() κρατά την original value όταν
        το condition είναι True και βάζει NaN όταν είναι False.

        Δεν αφαιρούμε rows πριν από την pct_change().

        Αυτό είναι κρίσιμο.

        Αν αφαιρούσαμε πρώτα invalid rows, δύο observations που
        δεν ήταν πραγματικά διαδοχικές στο original dataset
        θα μπορούσαν να γίνουν τεχνητά γειτονικές και να
        δημιουργήσουν λανθασμένο return.
        """

        # -------------------------------------------------------------
        # Στάδιο 1: Αμυντικό αντίγραφο
        # -------------------------------------------------------------
        #
        # Δεν μεταβάλλουμε το caller-owned DataFrame.
        #
        result = df.copy()

        # -------------------------------------------------------------
        # Στάδιο 2: Υπολογισμός απλής απόδοσης
        # -------------------------------------------------------------
        #
        # Η:
        #
        #     pct_change()
        #
        # εφαρμόζει:
        #
        #     P_t / P_{t-1} - 1
        #
        # Δεν κάνουμε filtering πριν από τον calculation.
        #
        # Θέλουμε ο previous price P_{t-1} να είναι πάντοτε
        # η πραγματικά προηγούμενη observation του prepared
        # dataset εισόδου.
        #
        simple_returns = (
            result[price_column]
            .pct_change()
        )

        # -------------------------------------------------------------
        # Στάδιο 3: Προαιρετικός έλεγχος transition mask
        # -------------------------------------------------------------
        #
        # Το mask είναι optional ώστε το existing API να παραμένει
        # backward-compatible.
        #
        # Όταν δεν δοθεί mask, η method συμπεριφέρεται όπως πριν.
        #
        if valid_transition_mask is not None:

            # ---------------------------------------------------------
            # Στάδιο 3a: Απαίτηση pandas Series
            # ---------------------------------------------------------
            #
            # Χρειαζόμαστε pandas Series επειδή βασιζόμαστε στο
            # explicit index alignment της pandas.
            #
            if not isinstance(
                valid_transition_mask,
                pd.Series,
            ):
                raise TypeError(
                    "valid_transition_mask must be a pandas Series "
                    "or None."
                )

            # ---------------------------------------------------------
            # Στάδιο 3b: Απαίτηση boolean dtype
            # ---------------------------------------------------------
            #
            # Ένα transition mask πρέπει να εκφράζει καθαρά:
            #
            #     True / False
            #
            # Δεν δεχόμαστε integer ή arbitrary object Series,
            # ώστε values όπως 0 / 1 / strings να μην ερμηνευτούν
            # implicit ως analytical policy.
            #
            if not pd.api.types.is_bool_dtype(
                valid_transition_mask.dtype
            ):
                raise TypeError(
                    "valid_transition_mask must have boolean dtype."
                )

            # ---------------------------------------------------------
            # Στάδιο 3c: Απαίτηση ακριβούς ευθυγράμμισης index
            # ---------------------------------------------------------
            #
            # Η pandas ευθυγραμμίζει Series βάσει index labels.
            #
            # Αυτό είναι χρήσιμο μόνο όταν το mask περιγράφει
            # ακριβώς τις ίδιες observations με το DataFrame.
            #
            # Δεν χρησιμοποιούμε reset_index() ή positional
            # conversion, επειδή κάτι τέτοιο θα μπορούσε να
            # κρύψει λανθασμένη alignment.
            #
            if not valid_transition_mask.index.equals(
                result.index
            ):
                raise ValueError(
                    "valid_transition_mask must have exactly "
                    "the same index as the input DataFrame."
                )

            # ---------------------------------------------------------
            # Στάδιο 3d: Εφαρμογή μάσκας αναλυτικής επιλεξιμότητας
            # ---------------------------------------------------------
            #
            # Series.where(condition):
            #
            #     condition == True
            #         -> κρατά την calculated value
            #
            #     condition == False
            #         -> αντικαθιστά την value με NaN
            #
            # Παράδειγμα:
            #
            #     normal 30m transition
            #         -> return remains available
            #
            #     Friday -> Sunday transition
            #         -> return becomes NaN
            #
            simple_returns = simple_returns.where(
                valid_transition_mask
            )

        # -------------------------------------------------------------
        # Στάδιο 4: Αποθήκευση υπολογισμένου feature
        # -------------------------------------------------------------
        #
        result[output_column] = simple_returns

        # -------------------------------------------------------------
        # Στάδιο 5: Επιστροφή εμπλουτισμένου DataFrame
        # -------------------------------------------------------------
        #
        return result

    def add_log_returns(
        self,
        df: pd.DataFrame,
        price_column: str = "close",
        output_column: str = CANONICAL_RETURN_COLUMNS["log"],
        valid_transition_mask: pd.Series | None = None,
    ) -> pd.DataFrame:
        """
        Προσθέτει log returns σε νέο DataFrame.

        Παράμετροι
        ----------
        df : pd.DataFrame
            Το prepared market dataset.

        price_column : str
            Η price column που χρησιμοποιείται.

            Default:
            "close"

        output_column : str
            Το όνομα της νέας log-return column.

            Default:
            "log_return"

        valid_transition_mask : pd.Series | None
            Optional boolean Series με analytical eligibility
            ανά temporal transition.

            Για κάθε row:

                True
                    Το calculated log return διατηρείται.

                False
                    Το calculated log return γίνεται NaN.

            Default:

                None

            Το mask πρέπει να είναι boolean pandas Series
            με ακριβώς το ίδιο index με το df.

        Επιστρέφει
        -------
        pd.DataFrame
            Νέο DataFrame με την calculated output column.

        Εξαιρέσεις
        ------
        KeyError
            Αν η price_column δεν υπάρχει στο DataFrame.

        TypeError
            Αν το valid_transition_mask δόθηκε αλλά:

            - δεν είναι pandas Series,
            - δεν έχει boolean dtype.

        ValueError
            Αν το valid_transition_mask δεν έχει ακριβώς
            το ίδιο pandas index με το input DataFrame.

        Σημειώσεις
        -----
        Ο log return είναι:

            log_r_t
            =
            log(P_t) - log(P_{t-1})

        και ισοδύναμα:

            log_r_t
            =
            log(P_t / P_{t-1})

        Τα log returns είναι additive στον χρόνο.

        Όπως και στα simple returns, ο mathematical calculation
        γίνεται πριν από το masking.

        Δεν αφαιρούμε invalid-transition rows πριν από diff(),
        επειδή κάτι τέτοιο θα άλλαζε ποιο observation θεωρείται
        P_{t-1}.
        """

        # -------------------------------------------------------------
        # Στάδιο 1: Αμυντικό αντίγραφο
        # -------------------------------------------------------------
        #
        result = df.copy()

        # -------------------------------------------------------------
        # Στάδιο 2: Φυσικός λογάριθμος
        # -------------------------------------------------------------
        #
        # Η np.log() εφαρμόζεται element-wise στην Series.
        #
        log_prices = np.log(
            result[price_column]
        )

        # -------------------------------------------------------------
        # Στάδιο 3: Πρώτη διαφορά
        # -------------------------------------------------------------
        #
        # diff():
        #
        #     x_t - x_{t-1}
        #
        # Άρα:
        #
        #     diff(log(P))
        #
        # είναι ακριβώς ο log return.
        #
        log_returns = (
            log_prices.diff()
        )

        # -------------------------------------------------------------
        # Στάδιο 4: Προαιρετικός έλεγχος transition mask
        # -------------------------------------------------------------
        #
        if valid_transition_mask is not None:

            # ---------------------------------------------------------
            # Στάδιο 4a: Απαίτηση pandas Series
            # ---------------------------------------------------------
            #
            if not isinstance(
                valid_transition_mask,
                pd.Series,
            ):
                raise TypeError(
                    "valid_transition_mask must be a pandas Series "
                    "or None."
                )

            # ---------------------------------------------------------
            # Στάδιο 4b: Απαίτηση boolean dtype
            # ---------------------------------------------------------
            #
            if not pd.api.types.is_bool_dtype(
                valid_transition_mask.dtype
            ):
                raise TypeError(
                    "valid_transition_mask must have boolean dtype."
                )

            # ---------------------------------------------------------
            # Στάδιο 4c: Απαίτηση ακριβούς ευθυγράμμισης index
            # ---------------------------------------------------------
            #
            if not valid_transition_mask.index.equals(
                result.index
            ):
                raise ValueError(
                    "valid_transition_mask must have exactly "
                    "the same index as the input DataFrame."
                )

            # ---------------------------------------------------------
            # Στάδιο 4d: Εφαρμογή μάσκας αναλυτικής επιλεξιμότητας
            # ---------------------------------------------------------
            #
            log_returns = log_returns.where(
                valid_transition_mask
            )

        # -------------------------------------------------------------
        # Στάδιο 5: Αποθήκευση υπολογισμένου feature
        # -------------------------------------------------------------
        #
        result[output_column] = log_returns

        # -------------------------------------------------------------
        # Στάδιο 6: Επιστροφή εμπλουτισμένου DataFrame
        # -------------------------------------------------------------
        #
        return result

    def add_cumulative_returns(
        self,
        df: pd.DataFrame,
        return_column: str = CANONICAL_RETURN_COLUMNS["simple"],
        output_column: str = "cumulative_return",
    ) -> pd.DataFrame:
        """
        Προσθέτει cumulative simple returns.

        Παράμετροι
        ----------
        df : pd.DataFrame
            Το current feature-enriched DataFrame.

        return_column : str
            Η simple-return column που χρησιμοποιείται
            για compounding.

            Default:
            "simple_return"

        output_column : str
            Το όνομα της cumulative-return column.

            Default:
            "cumulative_return"

        Επιστρέφει
        -------
        pd.DataFrame
            Νέο DataFrame με την cumulative-return column.

        Εξαιρέσεις
        ------
        KeyError
            Αν η return_column δεν υπάρχει στο DataFrame.

        Σημειώσεις
        -----
        Ο cumulative simple return είναι:

            R_t = Π(1 + r_i) - 1

        Τα simple returns δεν αθροίζονται απλώς.

        Για:

            r_1 = 10%
            r_2 = 5%

        έχουμε:

            (1.10 * 1.05) - 1
            =
            15.5%

        και όχι:

            15%

        Η return_column πρέπει να έχει ήδη υπολογιστεί.

        Η dependency αυτή επιλύεται από FeaturePipeline
        και FeatureRegistry.

        Αν η input return column περιέχει NaN επειδή έχουν
        αποκλειστεί invalid fixed-frequency transitions,
        το resulting cumulative series πρέπει να ερμηνεύεται
        ως compounding των included returns και όχι αυτόματα
        ως πλήρης realized market return.

        Αυτό είναι analysis-policy concern και δεν αλλάζει
        τον mathematical responsibility της method.
        """

        # -------------------------------------------------------------
        # Στάδιο 1: Αμυντικό αντίγραφο
        # -------------------------------------------------------------
        #
        result = df.copy()

        # -------------------------------------------------------------
        # Στάδιο 2: Returns -> factors μεγέθυνσης
        # -------------------------------------------------------------
        #
        # Simple return:
        #
        #     r_t
        #
        # Growth factor:
        #
        #     1 + r_t
        #
        growth_factors = (
            1
            + result[return_column]
        )

        # -------------------------------------------------------------
        # Στάδιο 3: Ανατοκισμένη μεγέθυνση
        # -------------------------------------------------------------
        #
        # cumprod() δημιουργεί:
        #
        # g_1
        # g_1 * g_2
        # g_1 * g_2 * g_3
        # ...
        #
        cumulative_growth = (
            growth_factors.cumprod()
        )

        # -------------------------------------------------------------
        # Στάδιο 4: Μεγέθυνση -> σωρευτική απόδοση
        # -------------------------------------------------------------
        #
        result[output_column] = (
            cumulative_growth
            - 1
        )

        # -------------------------------------------------------------
        # Στάδιο 5: Επιστροφή εμπλουτισμένου DataFrame
        # -------------------------------------------------------------
        #
        return result

    def add_all(
        self,
        df: pd.DataFrame,
        valid_transition_mask: pd.Series | None = None,
    ) -> pd.DataFrame:
        """
        Προσθέτει τα default return features.

        Παράμετροι
        ----------
        df : pd.DataFrame
            Το prepared market dataset.

        valid_transition_mask : pd.Series | None
            Optional boolean mask που εφαρμόζεται στα:

            - simple_return
            - log_return

            Default:

                None

            Η cumulative_return υπολογίζεται στη συνέχεια από
            τη resulting simple_return column.

        Επιστρέφει
        -------
        pd.DataFrame
            DataFrame με:

            - simple_return
            - log_return
            - cumulative_return

        Σημειώσεις
        -----
        Convenience API για direct χρήση του calculator.

        Το FeaturePipeline δεν βασίζεται στην add_all(),
        επειδή χρειάζεται να μπορεί να εφαρμόζει runtime
        configuration ανά feature instance.

        Αν δοθεί valid_transition_mask, τα invalid transitions
        γίνονται NaN τόσο στα simple όσο και στα log returns.

        Η cumulative_return που ακολουθεί βασίζεται τότε μόνο
        στα available simple returns και πρέπει να ερμηνεύεται
        αναλόγως.
        """

        # -------------------------------------------------------------
        # Στάδιο 1: Απλή απόδοση
        # -------------------------------------------------------------
        #
        result = self.add_simple_returns(
            df,
            valid_transition_mask=valid_transition_mask,
        )

        # -------------------------------------------------------------
        # Στάδιο 2: Λογαριθμική απόδοση
        # -------------------------------------------------------------
        #
        result = self.add_log_returns(
            result,
            valid_transition_mask=valid_transition_mask,
        )

        # -------------------------------------------------------------
        # Στάδιο 3: Σωρευτική απόδοση
        # -------------------------------------------------------------
        #
        result = self.add_cumulative_returns(
            result
        )

        return result

    # -------------------------------------------------------------
    # Μελλοντικά στάδια
    # -------------------------------------------------------------
    #
    # Πιθανές μελλοντικές return calculations:
    #
    # - multi-period historical returns
    # - excess returns
    # - normalized returns
    #
    # Forward returns πρέπει να αντιμετωπιστούν διαφορετικά,
    # επειδή χρησιμοποιούν future information και συνήθως
    # ανήκουν περισσότερο στο target-construction layer.
    #
    # Δεν πρέπει να δημιουργήσουμε look-ahead leakage
    # αναμειγνύοντας future targets με historical features.


__all__ = [
    "CANONICAL_RETURN_COLUMNS",
    "ReturnCalculator",
    "ReturnType",
    "SUPPORTED_RETURN_TYPES",
    "get_canonical_return_column",
]
