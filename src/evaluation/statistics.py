"""
Στατιστική σύγκριση ζευγαρωμένων forecast losses.

Το module περιέχει επαναχρησιμοποιήσιμα, model-agnostic στατιστικά εργαλεία
για τη σύγκριση δύο forecasting μεθόδων στις ίδιες out-of-sample
παρατηρήσεις.

Τοποθετείται μετά το deterministic forecast evaluation:

    πραγματοποιημένες τιμές
          +
    forecasts μοντέλων
          |
          v
    +--------------------------+
    | evaluation.metrics       |
    |                          |
    | losses ανά παρατήρηση     |
    +--------------------------+
          |
          v
    Series loss A
          +
    Series loss B
          |
          v
    +--------------------------+
    | evaluation.statistics    |
    |                          |
    | ζευγαρωμένη διαφορά loss |
    | HAC / Newey-West test    |
    +--------------------------+
          |
          v
    στατιστική ένδειξη για τη
    μέση διαφορά των losses

Ευθύνες
-------
Το module είναι υπεύθυνο για:

1. Τη σύγκριση δύο loss Series παρατήρηση προς παρατήρηση.
2. Την κατασκευή του ζευγαρωμένου loss differential:

       d_t = L_{A,t} - L_{B,t}

3. Την εκτίμηση του μέσου loss differential με intercept-only regression.
4. Τον υπολογισμό Newey-West standard error που είναι ανθεκτικό σε
   ετεροσκεδαστικότητα και αυτοσυσχέτιση.
5. Την επιστροφή περιγραφικών και inferential statistics για τη
   ζευγαρωμένη σύγκριση.

Ευθύνες που δεν ανήκουν εδώ
---------------------------
Το module σκόπιμα δεν:

- υπολογίζει QLIKE ή άλλο forecast loss,
- προσαρμόζει HAR, GARCH ή άλλα forecasting models,
- κατασκευάζει walk-forward folds,
- επιλέγει αυτόματα το κατάλληλο μήκος HAC lag,
- αποφασίζει ποιο μοντέλο είναι οικονομικά προτιμότερο,
- εκτελεί cross-asset σύνθεση,
- φορτώνει ή καθαρίζει market data.

Αυτές οι ευθύνες ανήκουν σε άλλα αρχιτεκτονικά layers.

Μαθηματική διατύπωση
--------------------
Έστω ότι δύο forecasting μέθοδοι παράγουν losses στις ίδιες παρατηρήσεις:

    L_{A,t}
    L_{B,t}

Το ζευγαρωμένο loss differential είναι:

    d_t = L_{A,t} - L_{B,t}

Εκτιμούμε:

    d_t = mu + epsilon_t

με intercept-only regression.

Η παράμετρος:

    mu = E[d_t]

είναι η αναμενόμενη μέση διαφορά loss.

Ερμηνεία
--------
Επειδή μικρότερο forecast loss σημαίνει καλύτερο μοντέλο:

    mu < 0
        -> το μοντέλο Α έχει μικρότερο μέσο loss.

    mu > 0
        -> το μοντέλο Β έχει μικρότερο μέσο loss.

    mu = 0
        -> ίσο μέσο loss.

Η μηδενική υπόθεση είναι:

    H0: mu = 0

Η εναλλακτική υπόθεση του module είναι two-sided:

    H1: mu != 0

Γιατί HAC;
---------
Τα forecast losses μπορεί να έχουν σειριακή εξάρτηση.

Αυτό είναι ιδιαίτερα σημαντικό στα overlapping forecast horizons. Για
παράδειγμα, με volatility target 48 παρατηρήσεων:

    origin t:
        το target χρησιμοποιεί t+1 ... t+48

    origin t+1:
        το target χρησιμοποιεί t+2 ... t+49

Τα δύο realized targets μοιράζονται 47 παρατηρήσεις.

Ένα συνηθισμένο iid standard error θα αγνοούσε αυτή την εξάρτηση. Για αυτό
ο πίνακας συνδιακύμανσης της regression εκτιμάται με HAC / Newey-West
estimator.

Το μήκος lag παρέχεται ρητά από τον caller, επειδή η σωστή επιλογή
εξαρτάται από τον σχεδιασμό του experiment.

Για overlapping forecast horizon 48 παρατηρήσεων, ο τρέχων research
σχεδιασμός χρησιμοποιεί:

    maxlags = 47

Μελλοντικά στάδια
----------------
Πιθανές μεταγενέστερες επεκτάσεις είναι:

- confidence intervals για τη μέση διαφορά loss,
- διαδικασίες σύγκρισης πολλών μοντέλων,
- εναλλακτικοί long-run variance estimators.

Αυτές οι δυνατότητες πρέπει να προστεθούν μόνο όταν το απαιτήσει η
πραγματική research ροή.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm


def _validate_paired_losses(
    loss_a: pd.Series,
    loss_b: pd.Series,
    *,
    maxlags: int,
) -> None:
    """
    Επικύρωση δύο ζευγαρωμένων forecast-loss Series και του HAC lag.

    Παράμετροι
    ----------
    loss_a : pandas.Series
        Observation-level losses της forecasting μεθόδου Α.

    loss_b : pandas.Series
        Observation-level losses της forecasting μεθόδου Β.

        Η Series πρέπει να αναφέρεται ακριβώς στις ίδιες παρατηρήσεις και
        με την ίδια σειρά όπως το ``loss_a``.

    maxlags : int
        Μέγιστο lag του HAC / Newey-West covariance estimator.

        Πρέπει να ικανοποιεί:

            0 <= maxlags < N

        όπου ``N`` είναι το πλήθος των ζευγαρωμένων παρατηρήσεων.

    Επιστρέφει
    ----------
    None
        Η συνάρτηση εκτελεί μόνο validation.

    Εξαιρέσεις
    ---------
    TypeError
        Αν κάποια είσοδος loss δεν είναι pandas Series ή αν το ``maxlags``
        δεν είναι ακέραιος.

    ValueError
        Αν:

        - κάποια loss Series είναι κενή,
        - τα indices δεν είναι ακριβώς ίδια,
        - κάποια Series περιέχει μη πεπερασμένες τιμές,
        - το ``maxlags`` είναι αρνητικό,
        - το ``maxlags`` δεν είναι μικρότερο από το πλήθος παρατηρήσεων.

    Σημειώσεις
    ----------
    Η απαίτηση για ακριβή ισότητα των indices είναι σκόπιμη.

    Μία ζευγαρωμένη στατιστική σύγκριση απαιτεί:

        L_{A,t}
        and
        L_{B,t}

    να ανήκουν στο ίδιο forecast origin ``t``.

    Η σύγκριση Series ίσου μήκους αλλά με διαφορετικά timestamps θα παρήγαγε
    στατιστικά άκυρο loss differential, παρότι οι διαστάσεις των arrays θα
    συνέπιπταν.
    """

    # -------------------------------------------------------------
    # Στάδιο 1: Έλεγχος τύπων εισόδου
    # -------------------------------------------------------------
    #
    # Απαιτούνται pandas Series επειδή το index των παρατηρήσεων αποτελεί
    # μέρος του συμβολαίου της ζευγαρωμένης σύγκρισης.
    #
    if not isinstance(loss_a, pd.Series):
        raise TypeError(
            "loss_a must be a pandas Series."
        )

    if not isinstance(loss_b, pd.Series):
        raise TypeError(
            "loss_b must be a pandas Series."
        )

    # -------------------------------------------------------------
    # Στάδιο 2: Έλεγχος ρύθμισης HAC lag
    # -------------------------------------------------------------
    #
    # Το bool είναι τεχνικά subclass του int στην Python:
    #
    #     isinstance(True, int) -> True
    #
    # όμως η αποδοχή True/False ως μήκος lag θα ήταν σημασιολογικά
    # ασαφής. Για αυτό οι boolean τιμές απορρίπτονται ρητά.
    #
    if isinstance(maxlags, bool) or not isinstance(maxlags, int):
        raise TypeError(
            "maxlags must be an integer."
        )

    if maxlags < 0:
        raise ValueError(
            "maxlags cannot be negative."
        )

    # -------------------------------------------------------------
    # Στάδιο 3: Απαίτηση μη κενού ζευγαρωμένου δείγματος
    # -------------------------------------------------------------
    if loss_a.empty:
        raise ValueError(
            "loss_a must contain at least one observation."
        )

    if loss_b.empty:
        raise ValueError(
            "loss_b must contain at least one observation."
        )

    # -------------------------------------------------------------
    # Στάδιο 4: Απαίτηση ακριβούς ευθυγράμμισης παρατηρήσεων
    # -------------------------------------------------------------
    #
    # Το index.equals() ελέγχει τόσο τις τιμές όσο και τη σειρά του index.
    #
    if not loss_a.index.equals(
        loss_b.index
    ):
        raise ValueError(
            "loss_a and loss_b must have exactly the same "
            "index and observation ordering."
        )

    # -------------------------------------------------------------
    # Στάδιο 5: Μετατροπή τιμών για αριθμητικό validation
    # -------------------------------------------------------------
    #
    # Η μετατροπή χρησιμοποιείται μόνο για validation. Οι αρχικές pandas
    # Series διατηρούνται για τη regression, ώστε το index των παρατηρήσεων
    # να παραμένει διαθέσιμο σε όλο τον υπολογισμό.
    #
    try:
        loss_a_values = loss_a.to_numpy(
            dtype=float
        )
        loss_b_values = loss_b.to_numpy(
            dtype=float
        )

    except (TypeError, ValueError) as exc:
        raise TypeError(
            "Loss series must contain numeric values."
        ) from exc

    # -------------------------------------------------------------
    # Στάδιο 6: Απόρριψη NaN και άπειρων τιμών loss
    # -------------------------------------------------------------
    #
    # Η στατιστική συμπερασματολογία πρέπει να εκτελείται σε ρητά ορισμένο
    # δείγμα. Η σιωπηρή αφαίρεση missing παρατηρήσεων εδώ θα μπορούσε να
    # διαφοροποιήσει το effective paired sample από το forecast-evaluation
    # δείγμα.
    #
    if not np.isfinite(loss_a_values).all():
        raise ValueError(
            "loss_a contains non-finite values."
        )

    if not np.isfinite(loss_b_values).all():
        raise ValueError(
            "loss_b contains non-finite values."
        )

    # -------------------------------------------------------------
    # Στάδιο 7: Απαίτηση έγκυρου HAC lag ως προς το μέγεθος δείγματος
    # -------------------------------------------------------------
    #
    # Το μήκος lag δεν μπορεί να φτάνει ή να υπερβαίνει το πλήθος των
    # διαθέσιμων παρατηρήσεων, επειδή δεν υπάρχουν ζευγαρωμένες παρατηρήσεις
    # που να απέχουν τόσες θέσεις.
    #
    n_observations = len(
        loss_a
    )

    if maxlags >= n_observations:
        raise ValueError(
            "maxlags must be smaller than the number of paired "
            "observations."
        )


def compare_paired_losses_hac(
    loss_a: pd.Series,
    loss_b: pd.Series,
    *,
    maxlags: int,
) -> dict[str, float | int]:
    """
    Σύγκριση δύο ζευγαρωμένων forecast-loss Series με HAC inference.

    Παράμετροι
    ----------
    loss_a : pandas.Series
        Observation-level losses της forecasting μεθόδου Α.

    loss_b : pandas.Series
        Observation-level losses της forecasting μεθόδου Β.

        Οι παρατηρήσεις και το index πρέπει να ταιριάζουν ακριβώς με το
        ``loss_a``.

    maxlags : int
        Μέγιστο lag του Newey-West / HAC covariance estimator.

        Για overlapping forecast horizon ``H`` παρατηρήσεων, μία συνηθισμένη
        επιλογή που προκύπτει από το experiment design είναι:

            maxlags = H - 1

        Για παράδειγμα, ο τρέχων σχεδιασμός volatility forecast 48
        παρατηρήσεων χρησιμοποιεί:

            maxlags = 47

    Επιστρέφει
    ----------
    dict[str, float]
        Dictionary που περιέχει:

        ``mean_loss_difference``
            Μέση ζευγαρωμένη διαφορά loss:

                mean(L_A - L_B)

            Οι αρνητικές τιμές ευνοούν τη μέθοδο Α, επειδή μικρότερο loss
            σημαίνει καλύτερο forecast.

        ``hac_standard_error``
            HAC / Newey-West standard error της εκτιμημένης μέσης διαφοράς
            loss.

        ``t_statistic``
            Test statistic για:

                H0: E[L_A - L_B] = 0

        ``p_value``
            Two-sided ασυμπτωτικό p-value για τη μηδενική υπόθεση.

        ``model_a_lower_loss_rate``
            Ποσοστό παρατηρήσεων για τις οποίες:

                L_A < L_B

        ``n_observations``
            Πλήθος ζευγαρωμένων παρατηρήσεων που χρησιμοποιήθηκαν στο test.

    Εξαιρέσεις
    ---------
    TypeError
        Αν οι είσοδοι παραβιάζουν τους απαιτούμενους τύπους Series ή integer.

    ValueError
        Αν οι loss Series είναι κενές, μη ευθυγραμμισμένες ή μη πεπερασμένες,
        ή αν η ρύθμιση HAC lag είναι άκυρη.

    Σημειώσεις
    ----------
    Το ζευγαρωμένο loss differential είναι:

        d_t = L_{A,t} - L_{B,t}

    Εκτιμούμε το intercept-only model:

        d_t = mu + epsilon_t

    Η OLS εκτίμηση του intercept είναι απλώς ο μέσος του δείγματος:

        mu_hat
            =
        (1 / N) * sum(d_t)

    Επομένως η regression δεν χρησιμοποιείται για την εκτίμηση predictive
    σχέσης. Παρέχει ένα σαφές στατιστικό πλαίσιο για την εκτίμηση της μέσης
    διαφοράς loss μαζί με HAC covariance estimator.

    Το test statistic είναι:

        t
            =
        mu_hat / SE_HAC(mu_hat)

    Το ``statsmodels`` καλείται ρητά με ``use_t=False``.

    Άρα το p-value χρησιμοποιεί την ασυμπτωτική κανονική κατανομή αναφοράς
    και όχι finite-sample Student-t κατανομή. Με αυτόν τον τρόπο παγώνει
    ρητά η σύμβαση των volatility research notebooks.

    Το ``model_a_lower_loss_rate`` είναι περιγραφικό και όχι inferential.

    Για παράδειγμα:

        model_a_lower_loss_rate = 0.60

    σημαίνει ότι η μέθοδος Α είχε μικρότερο loss στο 60% των μεμονωμένων
    παρατηρήσεων. Δεν συνεπάγεται ότι η μέθοδος Α έχει στατιστικά σημαντικά
    μικρότερο μέσο loss, επειδή η συχνότητα νικών αγνοεί τόσο το μέγεθος όσο
    και τη σειριακή εξάρτηση των διαφορών loss.
    """

    # -------------------------------------------------------------
    # Στάδιο 1: Έλεγχος του ζευγαρωμένου στατιστικού δείγματος
    # -------------------------------------------------------------
    _validate_paired_losses(
        loss_a=loss_a,
        loss_b=loss_b,
        maxlags=maxlags,
    )

    # -------------------------------------------------------------
    # Στάδιο 2: Κατασκευή του ζευγαρωμένου loss differential
    # -------------------------------------------------------------
    #
    # Για κάθε forecast origin t:
    #
    #     d_t = L_A,t - L_B,t
    #
    # Ερμηνεία:
    #
    #     d_t < 0
    #         η μέθοδος Α είχε μικρότερο loss.
    #
    #     d_t > 0
    #         η μέθοδος Β είχε μικρότερο loss.
    #
    loss_difference = (
        loss_a
        -
        loss_b
    )

    loss_difference.name = "loss_difference"

    # -------------------------------------------------------------
    # Στάδιο 3: Κατασκευή του intercept-only regression design
    # -------------------------------------------------------------
    #
    # Η regression είναι:
    #
    #     d_t = mu + epsilon_t
    #
    # Επομένως το design matrix περιέχει μόνο μία στήλη από μονάδες.
    #
    # Χρησιμοποιούμε pandas DataFrame αντί για απλό NumPy array, ώστε ο
    # εκτιμημένος coefficient να έχει το ρητό όνομα "const".
    #
    design_matrix = pd.DataFrame(
        {
            "const": 1.0,
        },
        index=loss_difference.index,
    )

    # -------------------------------------------------------------
    # Στάδιο 4: Προσαρμογή OLS με HAC / Newey-West covariance
    # -------------------------------------------------------------
    #
    # Η OLS εκτιμά:
    #
    #     mu_hat = mean(d_t)
    #
    # Στη συνέχεια ο covariance estimator αντικαθίσταται από HAC estimator
    # που επιτρέπει ταυτόχρονα:
    #
    #     ετεροσκεδαστικότητα
    #
    # και
    #
    #     σειριακή συσχέτιση μέχρι τη ρυθμισμένη δομή lag.
    #
    # Το use_t=False παγώνει ρητά την ασυμπτωτική κανονική συμπερασματολογία.
    #
    hac_result = sm.OLS(
        endog=loss_difference,
        exog=design_matrix,
    ).fit(
        cov_type="HAC",
        cov_kwds={
            "maxlags": maxlags,
        },
        use_t=False,
    )

    # -------------------------------------------------------------
    # Στάδιο 5: Εξαγωγή inferential statistics
    # -------------------------------------------------------------
    #
    # Επειδή υπάρχει μόνο ένας coefficient, το "const" είναι η εκτιμημένη
    # μέση διαφορά loss.
    #
    mean_loss_difference = float(
        hac_result.params["const"]
    )

    hac_standard_error = float(
        hac_result.bse["const"]
    )

    t_statistic = float(
        hac_result.tvalues["const"]
    )

    p_value = float(
        hac_result.pvalues["const"]
    )

    # -------------------------------------------------------------
    # Στάδιο 6: Υπολογισμός περιγραφικής συχνότητας μικρότερου loss
    # -------------------------------------------------------------
    #
    # Η boolean σύγκριση παράγει:
    #
    #     True   όταν L_A < L_B
    #     False  διαφορετικά
    #
    # Το pandas αντιμετωπίζει:
    #
    #     True  -> 1
    #     False -> 0
    #
    # κατά τον υπολογισμό του μέσου.
    #
    # Επομένως:
    #
    #     mean(loss_a < loss_b)
    #
    # είναι ακριβώς το ποσοστό παρατηρήσεων που κερδίζει το μοντέλο Α.
    #
    model_a_lower_loss_rate = float(
        (
            loss_a
            <
            loss_b
        ).mean()
    )

    # -------------------------------------------------------------
    # Στάδιο 7: Επιστροφή σταθερού στατιστικού interface
    # -------------------------------------------------------------
    return {
        "mean_loss_difference": mean_loss_difference,
        "hac_standard_error": hac_standard_error,
        "t_statistic": t_statistic,
        "p_value": p_value,
        "model_a_lower_loss_rate": model_a_lower_loss_rate,
        "n_observations": len(loss_difference),
    }
