"""
Γραμμικό μοντέλο μεταβλητότητας τύπου HAR.

Το module αυτό περιέχει τη reusable modeling implementation για
Heterogeneous Autoregressive (HAR-style) linear models.

Τρέχουσα ευθύνη
----------------------
Η πρώτη έκδοση του module αναλαμβάνει:

- validation ενός ήδη κατασκευασμένου predictor matrix,
- validation του modeling target,
- explicit intercept handling,
- Ordinary Least Squares (OLS) estimation,
- optional HAC / Newey-West covariance estimation,
- prediction με συνεπή predictor ordering.

Το module ΔΕΝ αναλαμβάνει:

- data loading,
- data cleaning,
- return calculation,
- temporal-gap handling,
- intraday-seasonality estimation,
- rolling-volatility calculation,
- HAR feature construction,
- target construction,
- train/test splitting,
- walk-forward orchestration,
- forecast evaluation,
- QLIKE / MAE / RMSE calculation,
- conversion από adjusted σε raw volatility,
- model comparison.

Οι παραπάνω responsibilities παραμένουν στα αντίστοιχα
data / feature / research layers.

Αρχιτεκτονική
------------

    raw market data
        ↓
    DataPipeline
        ↓
    valid return sequence
        ↓
    FeaturePipeline / research feature construction
        ↓
    HAR predictors + target
        ↓
    chronological train/test split
        ↓
    HARModel
        ↓
    OLS estimation
        ↓
    RegressionResultsWrapper
        ↓
    HARModel.predict(...)
        ↓
    forecast Series


Mathematical model
------------------
Ένα HAR-style linear specification γράφεται γενικά:

    y_t = β_0 + β_1 x_{1,t} + ... + β_k x_{k,t} + ε_t

Στο πρώτο volatility research experiment χρησιμοποιήσαμε:

    σ_future,t
        =
    β_0
        + β_short  σ_48,t
        + β_medium σ_240,t
        + β_long   σ_960,t
        + ε_t

όπου:

    σ_48,t
        = trailing volatility των τελευταίων 48 valid returns

    σ_240,t
        = trailing volatility των τελευταίων 240 valid returns

    σ_960,t
        = trailing volatility των τελευταίων 960 valid returns

και:

    σ_future,t
        = realized volatility των επόμενων 48 valid returns.

Σημαντικό
---------
Το model component ΔΕΝ γνωρίζει τη σημασιολογία των predictors.

Για παράδειγμα, το HARModel δεν γνωρίζει ότι μία column ονομάζεται
``vol_short_48`` ή ότι αντιπροσωπεύει 48 observations.

Αυτό είναι intentional separation of concerns:

    feature construction
        -> τι σημαίνει κάθε predictor

    HARModel
        -> πώς εκτιμώνται οι linear coefficients


HAR versus canonical HAR-RV
---------------------------
Το module ονομάζεται HARModel επειδή χρησιμοποιείται για HAR-style
multi-scale regressions.

Δεν επιβάλλει όμως canonical realized-variance feature definitions.

Η classic HAR-RV βιβλιογραφία συχνά χρησιμοποιεί daily / weekly /
monthly realized variance components.

Στο current project χρησιμοποιούμε ένα HAR-style specification πάνω
σε trailing volatility measures διαφορετικών horizons.

Αυτό πρέπει να παραμένει explicit ώστε να μη συγχέεται η research
implementation με μία αυστηρά canonical HAR-RV specification.


HAC covariance
--------------
Σε overlapping forecasting targets τα regression residuals μπορούν να
έχουν σημαντική serial dependence.

Για παράδειγμα, με horizon H = 48:

    target_t
        χρησιμοποιεί returns t+1 ... t+48

    target_(t+1)
        χρησιμοποιεί returns t+2 ... t+49

Άρα δύο διαδοχικά targets μοιράζονται 47 observations.

Για τέτοιες περιπτώσεις το ``fit()`` υποστηρίζει optional
HAC / Newey-West covariance estimation.

Μία φυσική research επιλογή είναι:

    hac_maxlags = H - 1

αλλά το model ΔΕΝ συμπεραίνει αυτόματα το horizon.

Το forecast horizon ανήκει στο research / target-construction layer,
οπότε το HAC lag δίνεται explicit από τον caller.


Prediction policy
-----------------
Το OLS model δεν επιβάλλει positivity constraint.

Άρα ένα volatility regression θεωρητικά μπορεί να παράγει:

    forecast <= 0

Το module ΔΕΝ κάνει clipping.

Silent clipping θα έκρυβε ένα modeling failure και θα άλλαζε
το statistical model μετά το fitting.

Ο caller πρέπει να ελέγχει positivity πριν από volatility-specific
metrics όπως QLIKE.


Μελλοντικά στάδια
-------------
Πιθανές μελλοντικές επεκτάσεις, μόνο αν προκύψει πραγματική ανάγκη:

- alternative linear specifications,
- log-volatility / log-variance targets,
- regularized HAR variants,
- asymmetric HAR features,
- explicit walk-forward orchestration,
- model serialization.

Δεν δημιουργούμε ακόμη generic model registry, model pipeline,
abstract base class ή forecasting framework.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.regression.linear_model import RegressionResultsWrapper


# ---------------------------------------------------------------------
# Δημόσιοι τύποι ρύθμισης
# ---------------------------------------------------------------------
#
# Κρατάμε μικρό το public configuration surface.
#
# Το current research use case χρειάζεται:
#
# - standard OLS covariance,
# - HAC / Newey-West covariance.
#
# Δεν εκθέτουμε όλα τα covariance estimators του statsmodels πριν
# υπάρξει πραγματικό project requirement.
#
CovarianceType = Literal[
    "nonrobust",
    "HAC",
]


@dataclass(frozen=True)
class HARModel:
    """
    Stateless configuration component για HAR-style linear regression.

    Παράμετροι
    ----------
    include_intercept : bool
        Αν είναι ``True``, το model προσθέτει explicit constant term:

            y_t = β_0 + β_1 x_1,t + ... + β_k x_k,t + ε_t

        Αν είναι ``False``:

            y_t = β_1 x_1,t + ... + β_k x_k,t + ε_t

        Default:
        ``True``

    Εξαιρέσεις
    ------
    TypeError
        Αν ``include_intercept`` δεν είναι boolean.

    Σημειώσεις
    -----
    Η class είναι frozen dataclass επειδή αντιπροσωπεύει immutable
    model configuration.

    Το fitted statistical state δεν αποθηκεύεται μέσα στο object.

    Η intended χρήση είναι:

        model = HARModel()

        result = model.fit(
            features=X_train,
            target=y_train,
            cov_type="HAC",
            hac_maxlags=47,
        )

        forecast = model.predict(
            fitted_result=result,
            features=X_test,
        )

    Αυτό ακολουθεί την ίδια βασική design philosophy με το
    ``GARCHModel``:

        immutable configuration
            ↓
        explicit input data
            ↓
        fit
            ↓
        explicit fitted result

    Το HARModel δεν δημιουργεί τα predictors.

    Columns όπως:

        vol_short_48
        vol_medium_240
        vol_long_960

    πρέπει να έχουν ήδη δημιουργηθεί από προηγούμενο layer.
    """

    include_intercept: bool = True

    def __post_init__(self) -> None:
        """
        Validate το immutable HAR configuration.

        Εξαιρέσεις
        ------
        TypeError
            Αν ``include_intercept`` δεν είναι boolean.

        Σημειώσεις
        -----
        Το validation γίνεται κατά τη δημιουργία του configuration
        object ώστε invalid specifications να αποτυγχάνουν νωρίς.
        """

        # -------------------------------------------------------------
        # Στάδιο 1: Έλεγχος ρύθμισης intercept
        # -------------------------------------------------------------
        #
        # Δεν χρησιμοποιούμε truthiness conversion:
        #
        #     bool(value)
        #
        # επειδή values όπως 1, "yes" ή [1] θα μετατρέπονταν επίσης
        # σε True και θα έκρυβαν configuration mistakes.
        #
        if not isinstance(
            self.include_intercept,
            bool,
        ):
            raise TypeError(
                "include_intercept must be a boolean."
            )

    def fit(
        self,
        features: pd.DataFrame,
        target: pd.Series,
        *,
        cov_type: CovarianceType = "nonrobust",
        hac_maxlags: int | None = None,
    ) -> RegressionResultsWrapper:
        """
        Προσαρμόζει γραμμική regression τύπου HAR.

        Παράμετροι
        ----------
        features : pd.DataFrame
            Predictor matrix ``X``.

            Κάθε row αντιστοιχεί σε ένα modeling observation και κάθε
            column σε έναν ήδη υπολογισμένο predictor.

            Η DataFrame πρέπει:

            - να μην είναι empty,
            - να έχει τουλάχιστον μία predictor column,
            - να περιέχει μόνο numeric columns,
            - να μην περιέχει NaN,
            - να μην περιέχει +inf ή -inf,
            - να έχει unique column names.

        target : pd.Series
            Modeling target ``y``.

            Η Series πρέπει:

            - να μην είναι empty,
            - να είναι numeric,
            - να μην περιέχει NaN,
            - να μην περιέχει +inf ή -inf,
            - να έχει ακριβώς το ίδιο index με το ``features``.

        cov_type : {"nonrobust", "HAC"}
            Covariance estimator για regression inference.

            ``"nonrobust"``:
                standard OLS covariance assumptions.

            ``"HAC"``:
                heteroskedasticity- and autocorrelation-consistent
                Newey-West covariance estimator.

            Default:
            ``"nonrobust"``

        hac_maxlags : int | None
            Maximum autocorrelation lag για HAC covariance.

            Απαιτείται όταν:

                cov_type="HAC"

            και πρέπει να είναι non-negative integer.

            Για overlapping target horizon ``H`` μία common research
            επιλογή είναι:

                hac_maxlags = H - 1

            αλλά η επιλογή παραμένει explicit responsibility του caller.

        Επιστρέφει
        -------
        RegressionResultsWrapper
            Fitted statsmodels OLS result.

            Το result περιέχει μεταξύ άλλων:

            - estimated coefficients,
            - standard errors,
            - t statistics,
            - p-values,
            - R-squared,
            - adjusted R-squared,
            - fitted values,
            - residuals,
            - prediction functionality.

        Εξαιρέσεις
        ------
        TypeError
            Αν:

            - ``features`` δεν είναι pandas DataFrame,
            - ``target`` δεν είναι pandas Series,
            - predictor ή target data δεν είναι numeric,
            - ``hac_maxlags`` δεν είναι integer όταν παρέχεται.

        ValueError
            Αν:

            - features ή target είναι empty,
            - δεν υπάρχουν predictor columns,
            - υπάρχουν duplicate predictor names,
            - υπάρχει missing ή non-finite value,
            - features και target δεν έχουν identical index,
            - το covariance specification δεν υποστηρίζεται,
            - ``cov_type="HAC"`` χωρίς ``hac_maxlags``,
            - ``hac_maxlags < 0``,
            - ``hac_maxlags`` δοθεί με ``cov_type="nonrobust"``.

        Σημειώσεις
        -----
        Η OLS εκτίμηση επιλέγει:

            β_hat

        ώστε να ελαχιστοποιείται:

                       n
            SSE = Σ (y_t - y_hat_t)^2
                      t=1

        όπου:

            y_hat = X β_hat

        Αν ``include_intercept=True``, προστίθεται constant column
        πριν από την estimation.

        Το method δεν κάνει scaling, standardization ή feature
        transformation.

        Αυτές οι αποφάσεις πρέπει να είναι explicit upstream.
        """

        # -------------------------------------------------------------
        # Στάδιο 1: Έλεγχος runtime ρύθμισης covariance
        # -------------------------------------------------------------
        self._validate_covariance_configuration(
            cov_type=cov_type,
            hac_maxlags=hac_maxlags,
        )

        # -------------------------------------------------------------
        # Στάδιο 2: Έλεγχος πίνακα predictors
        # -------------------------------------------------------------
        self._validate_features(
            features,
        )

        # -------------------------------------------------------------
        # Στάδιο 3: Έλεγχος target
        # -------------------------------------------------------------
        self._validate_target(
            target,
        )

        # -------------------------------------------------------------
        # Στάδιο 4: Έλεγχος ευθυγράμμισης σε επίπεδο γραμμών
        # -------------------------------------------------------------
        #
        # Σε time-series regression δεν αρκεί:
        #
        #     len(features) == len(target)
        #
        # Δύο objects μπορούν να έχουν ίδιο length αλλά διαφορετικά
        # observations ή διαφορετική chronological σειρά.
        #
        # Για αυτό απαιτούμε exact index equality.
        #
        if not features.index.equals(
            target.index
        ):
            raise ValueError(
                "features and target must have identical indexes "
                "in identical order."
            )

        # -------------------------------------------------------------
        # Στάδιο 5: Δημιουργία αμυντικών αριθμητικών αντιγράφων
        # -------------------------------------------------------------
        #
        # Δεν τροποποιούμε τα caller-owned objects.
        #
        # Η conversion σε float δημιουργεί μία σαφή numerical
        # representation για statsmodels OLS.
        #
        feature_data = features.astype(
            float
        ).copy()

        target_data = target.astype(
            float
        ).copy()

        # -------------------------------------------------------------
        # Στάδιο 6: Κατασκευή design matrix παλινδρόμησης
        # -------------------------------------------------------------
        design_matrix = self._build_design_matrix(
            feature_data
        )

        # -------------------------------------------------------------
        # Στάδιο 7: Κατασκευή της προδιαγραφής OLS
        # -------------------------------------------------------------
        #
        # Το sm.OLS(...) κατασκευάζει το statistical model.
        #
        # Δεν έχει γίνει estimation μέχρι να καλέσουμε .fit().
        #
        ols_model = sm.OLS(
            target_data,
            design_matrix,
        )

        # -------------------------------------------------------------
        # Στάδιο 8: Εκτίμηση coefficients
        # -------------------------------------------------------------
        if cov_type == "nonrobust":
            fitted_result = ols_model.fit()

        else:
            # ---------------------------------------------------------
            # HAC / Newey-West συμπερασματολογία
            # ---------------------------------------------------------
            #
            # Το covariance estimator επηρεάζει:
            #
            #     standard errors
            #     t statistics
            #     p-values
            #     confidence intervals
            #
            # Δεν αλλάζει τα OLS coefficient estimates.
            #
            fitted_result = ols_model.fit(
                cov_type="HAC",
                cov_kwds={
                    "maxlags": hac_maxlags,
                },
            )

        # -------------------------------------------------------------
        # Στάδιο 9: Ρητή επιστροφή προσαρμοσμένου αποτελέσματος
        # -------------------------------------------------------------
        return fitted_result

    def predict(
        self,
        fitted_result: RegressionResultsWrapper,
        features: pd.DataFrame,
    ) -> pd.Series:
        """
        Παράγει προβλέψεις από προσαρμοσμένη HAR regression.

        Παράμετροι
        ----------
        fitted_result : RegressionResultsWrapper
            Result returned by ``HARModel.fit()``.

        features : pd.DataFrame
            Predictor observations για τα οποία θέλουμε forecasts.

            Τα predictor names πρέπει να είναι τα ίδια με εκείνα που
            χρησιμοποιήθηκαν κατά το fitting.

            Η column order του caller δεν χρειάζεται να είναι ίδια.
            Το method αναδιατάσσει explicit τις columns σύμφωνα με
            το fitted model.

        Επιστρέφει
        -------
        pd.Series
            Predicted target values με το ίδιο index όπως το input
            ``features``.

        Εξαιρέσεις
        ------
        TypeError
            Αν ``fitted_result`` δεν είναι statsmodels
            ``RegressionResultsWrapper`` ή αν ``features`` δεν είναι
            valid numeric DataFrame.

        ValueError
            Αν το prediction DataFrame έχει missing ή unexpected
            predictor columns.

        Σημειώσεις
        -----
        Το prediction method χειρίζεται μόνο regression mechanics.

        Δεν:

        - μετατρέπει adjusted volatility σε raw volatility,
        - εφαρμόζει intraday factors,
        - κάνει clipping αρνητικών forecasts,
        - υπολογίζει evaluation metrics.

        Ειδικά για volatility targets, ο caller πρέπει να ελέγξει
        explicit αν οι προβλέψεις είναι strictly positive πριν από
        metrics όπως QLIKE.
        """

        # -------------------------------------------------------------
        # Στάδιο 1: Έλεγχος container προσαρμοσμένου αποτελέσματος
        # -------------------------------------------------------------
        if not isinstance(
            fitted_result,
            RegressionResultsWrapper,
        ):
            raise TypeError(
                "fitted_result must be a statsmodels "
                "RegressionResultsWrapper."
            )

        # -------------------------------------------------------------
        # Στάδιο 2: Έλεγχος features πρόβλεψης
        # -------------------------------------------------------------
        self._validate_features(
            features,
        )

        # -------------------------------------------------------------
        # Στάδιο 3: Ανάκτηση ονομάτων predictors που χρησιμοποιήθηκαν στο fitting
        # -------------------------------------------------------------
        #
        # statsmodels αποθηκεύει τη σειρά των regression columns στο:
        #
        #     fitted_result.model.exog_names
        #
        # Αν χρησιμοποιούμε intercept, η πρώτη column είναι η
        # statsmodels constant:
        #
        #     "const"
        #
        fitted_exog_names = list(
            fitted_result.model.exog_names
        )

        if self.include_intercept:
            expected_predictor_names = [
                column_name
                for column_name in fitted_exog_names
                if column_name != "const"
            ]

        else:
            expected_predictor_names = (
                fitted_exog_names
            )

        # -------------------------------------------------------------
        # Στάδιο 4: Εντοπισμός ασυμφωνίας schema
        # -------------------------------------------------------------
        provided_predictor_names = list(
            features.columns
        )

        missing_predictors = sorted(
            set(expected_predictor_names)
            - set(provided_predictor_names)
        )

        unexpected_predictors = sorted(
            set(provided_predictor_names)
            - set(expected_predictor_names)
        )

        if missing_predictors:
            raise ValueError(
                "Prediction features are missing required predictors: "
                f"{missing_predictors}."
            )

        if unexpected_predictors:
            raise ValueError(
                "Prediction features contain unexpected predictors: "
                f"{unexpected_predictors}."
            )

        # -------------------------------------------------------------
        # Στάδιο 5: Επαναφορά σειράς training predictors
        # -------------------------------------------------------------
        #
        # Matrix multiplication είναι column-order sensitive.
        #
        # Αν ο caller δώσει:
        #
        #     long, short, medium
        #
        # ενώ το model fitted:
        #
        #     short, medium, long
        #
        # δεν πρέπει να επιτρέψουμε positional coefficient mismatch.
        #
        ordered_features = (
            features.loc[
                :,
                expected_predictor_names,
            ]
            .astype(float)
            .copy()
        )

        # -------------------------------------------------------------
        # Στάδιο 6: Κατασκευή design matrix πρόβλεψης
        # -------------------------------------------------------------
        design_matrix = self._build_design_matrix(
            ordered_features
        )

        # -------------------------------------------------------------
        # Στάδιο 7: Αντιστοίχιση του τελικού exogenous schema του statsmodels
        # -------------------------------------------------------------
        design_matrix = design_matrix.loc[
            :,
            fitted_exog_names,
        ]

        # -------------------------------------------------------------
        # Στάδιο 8: Παραγωγή προβλέψεων
        # -------------------------------------------------------------
        predicted_values = fitted_result.predict(
            design_matrix
        )

        # -------------------------------------------------------------
        # Στάδιο 9: Επιστροφή ρητής Series με index
        # -------------------------------------------------------------
        return pd.Series(
            np.asarray(
                predicted_values,
                dtype=float,
            ),
            index=features.index,
            name="prediction",
        )

    # -----------------------------------------------------------------
    # Helpers validation
    # -----------------------------------------------------------------

    @staticmethod
    def _validate_features(
        features: pd.DataFrame,
    ) -> None:
        """
        Ελέγχει έναν πίνακα HAR predictors.

        Παράμετροι
        ----------
        features : pd.DataFrame
            Predictor matrix προς validation.

        Εξαιρέσεις
        ------
        TypeError
            Αν το input δεν είναι DataFrame ή κάποια predictor column
            δεν είναι numeric.

        ValueError
            Αν:

            - η DataFrame είναι empty,
            - δεν έχει predictor columns,
            - έχει duplicate column names,
            - περιέχει missing values,
            - περιέχει non-finite values.

        Σημειώσεις
        -----
        Η method κάνει detection μόνο.

        Δεν:

        - κάνει dropna(),
        - κάνει imputation,
        - κάνει scaling,
        - αφαιρεί problematic columns.

        Η correction / feature policy παραμένει responsibility του
        calling workflow.
        """

        # -------------------------------------------------------------
        # Στάδιο 1: Έλεγχος container
        # -------------------------------------------------------------
        if not isinstance(
            features,
            pd.DataFrame,
        ):
            raise TypeError(
                "features must be a pandas DataFrame."
            )

        if features.empty:
            raise ValueError(
                "features must not be empty."
            )

        if features.shape[1] == 0:
            raise ValueError(
                "features must contain at least one predictor column."
            )

        # -------------------------------------------------------------
        # Στάδιο 2: Έλεγχος ονομάτων predictors
        # -------------------------------------------------------------
        if not features.columns.is_unique:
            raise ValueError(
                "features must have unique column names."
            )

        # -------------------------------------------------------------
        # Στάδιο 3: Έλεγχος αριθμητικών dtypes
        # -------------------------------------------------------------
        non_numeric_columns = [
            column_name
            for column_name in features.columns
            if not pd.api.types.is_numeric_dtype(
                features[column_name]
            )
        ]

        if non_numeric_columns:
            raise TypeError(
                "All feature columns must be numeric. "
                f"Non-numeric columns: {non_numeric_columns}."
            )

        # -------------------------------------------------------------
        # Στάδιο 4: Απόρριψη missing τιμών
        # -------------------------------------------------------------
        #
        # Δεν κάνουμε:
        #
        #     features.dropna()
        #
        # επειδή κάτι τέτοιο θα άλλαζε σιωπηρά το modeling sample.
        #
        if features.isna().any().any():
            raise ValueError(
                "features contain missing values. "
                "Resolve the modeling-sample policy before fitting "
                "or predicting."
            )

        # -------------------------------------------------------------
        # Στάδιο 5: Απόρριψη άπειρων τιμών
        # -------------------------------------------------------------
        feature_values = features.to_numpy(
            dtype=float,
            copy=False,
        )

        if not np.isfinite(
            feature_values
        ).all():
            raise ValueError(
                "features must contain only finite values."
            )

    @staticmethod
    def _validate_target(
        target: pd.Series,
    ) -> None:
        """
        Ελέγχει ένα modeling target για HAR.

        Παράμετροι
        ----------
        target : pd.Series
            Target observations προς validation.

        Εξαιρέσεις
        ------
        TypeError
            Αν το target δεν είναι pandas Series ή δεν είναι numeric.

        ValueError
            Αν το target είναι empty ή περιέχει missing / non-finite
            observations.

        Σημειώσεις
        -----
        Δεν επιβάλλουμε positivity constraint.

        Το HARModel μπορεί μελλοντικά να χρησιμοποιηθεί για:

        - volatility,
        - variance,
        - log-volatility,
        - log-variance,
        - άλλους continuous targets.

        Η semantic validity του target ανήκει στο upstream workflow.
        """

        # -------------------------------------------------------------
        # Στάδιο 1: Έλεγχος container
        # -------------------------------------------------------------
        if not isinstance(
            target,
            pd.Series,
        ):
            raise TypeError(
                "target must be a pandas Series."
            )

        if target.empty:
            raise ValueError(
                "target must not be empty."
            )

        # -------------------------------------------------------------
        # Στάδιο 2: Έλεγχος αριθμητικού dtype
        # -------------------------------------------------------------
        if not pd.api.types.is_numeric_dtype(
            target
        ):
            raise TypeError(
                "target must contain numeric values."
            )

        # -------------------------------------------------------------
        # Στάδιο 3: Απόρριψη missing παρατηρήσεων
        # -------------------------------------------------------------
        if target.isna().any():
            raise ValueError(
                "target contains missing values. "
                "Resolve the modeling-sample policy before fitting."
            )

        # -------------------------------------------------------------
        # Στάδιο 4: Απόρριψη άπειρων παρατηρήσεων
        # -------------------------------------------------------------
        target_values = target.to_numpy(
            dtype=float,
            copy=False,
        )

        if not np.isfinite(
            target_values
        ).all():
            raise ValueError(
                "target must contain only finite values."
            )

    def _build_design_matrix(
        self,
        features: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Κατασκευάζει το exogenous design matrix του statsmodels.

        Παράμετροι
        ----------
        features : pd.DataFrame
        Ήδη ελεγμένος αριθμητικός πίνακας predictors.

        Επιστρέφει
        -------
        pd.DataFrame
            Regression design matrix.

            Αν ``include_intercept=True``:

                const | x_1 | ... | x_k

            διαφορετικά:

                x_1 | ... | x_k

        Σημειώσεις
        -----
        Η intercept handling συγκεντρώνεται σε ένα helper ώστε fit και
        predict να χρησιμοποιούν ακριβώς την ίδια transformation.

        Αυτό αποφεύγει subtle train/test schema mismatches.
        """

        # -------------------------------------------------------------
        # Στάδιο 1: Διατήρηση προδιαγραφής χωρίς intercept
        # -------------------------------------------------------------
        if not self.include_intercept:
            return features.copy()

        # -------------------------------------------------------------
        # Στάδιο 2: Προσθήκη ρητής σταθεράς
        # -------------------------------------------------------------
        #
        # has_constant="add" σημαίνει ότι ζητάμε explicit μία
        # intercept column ανεξάρτητα από heuristic detection.
        #
        # Επειδή οι feature columns έχουν ήδη validation και αποτελούν
        # predictors, η intercept policy ελέγχεται αποκλειστικά εδώ.
        #
        return sm.add_constant(
            features,
            has_constant="add",
        )

    @staticmethod
    def _validate_covariance_configuration(
        *,
        cov_type: str,
        hac_maxlags: int | None,
    ) -> None:
        """
        Ελέγχει τη ρύθμιση covariance της regression.

        Παράμετροι
        ----------
        cov_type : str
            Requested covariance estimator.

        hac_maxlags : int | None
            Maximum HAC autocorrelation lag.

        Εξαιρέσεις
        ------
        TypeError
            Αν ``hac_maxlags`` παρέχεται αλλά δεν είναι integer.

        ValueError
            Αν:

            - ``cov_type`` δεν υποστηρίζεται,
            - HAC ζητηθεί χωρίς ``hac_maxlags``,
            - ``hac_maxlags`` είναι negative,
            - HAC-specific configuration δοθεί σε non-HAC fit.
        """

        # -------------------------------------------------------------
        # Στάδιο 1: Έλεγχος covariance estimator
        # -------------------------------------------------------------
        supported_covariance_types = {
            "nonrobust",
            "HAC",
        }

        if cov_type not in supported_covariance_types:
            raise ValueError(
                f"Unsupported cov_type {cov_type!r}. "
                "Supported values: "
                f"{sorted(supported_covariance_types)}."
            )

        # -------------------------------------------------------------
        # Στάδιο 2: Έλεγχος προαιρετικού τύπου HAC lag
        # -------------------------------------------------------------
        if hac_maxlags is not None:
            if not isinstance(
                hac_maxlags,
                int,
            ) or isinstance(
                hac_maxlags,
                bool,
            ):
                raise TypeError(
                    "hac_maxlags must be an integer or None."
                )

            if hac_maxlags < 0:
                raise ValueError(
                    "hac_maxlags must be greater than or equal to zero."
                )

        # -------------------------------------------------------------
        # Στάδιο 3: Απαίτηση HAC lag όταν ζητείται HAC covariance
        # -------------------------------------------------------------
        if (
            cov_type == "HAC"
            and hac_maxlags is None
        ):
            raise ValueError(
                "hac_maxlags is required when cov_type='HAC'."
            )

        # -------------------------------------------------------------
        # Στάδιο 4: Απόρριψη HAC configuration που θα αγνοούνταν
        # -------------------------------------------------------------
        #
        # Δεν αγνοούμε silently ένα hac_maxlags όταν ο caller έχει
        # ζητήσει nonrobust covariance.
        #
        # Ένα ignored configuration option μπορεί να δημιουργήσει
        # ψευδή αίσθηση ότι HAC inference χρησιμοποιήθηκε.
        #
        if (
            cov_type == "nonrobust"
            and hac_maxlags is not None
        ):
            raise ValueError(
                "hac_maxlags must be None when cov_type='nonrobust'."
            )


__all__ = [
    "HARModel",
]
