"""
Επαναχρησιμοποιήσιμα εργαλεία αξιολόγησης forecasting models.

Το package ``src.evaluation`` περιέχει model-agnostic υποδομή για την
out-of-sample αξιολόγηση προβλέψεων.

Τρέχουσες ευθύνες
-----------------
Το package εκθέτει σήμερα:

- deterministic metrics αξιολόγησης volatility forecasts,
- observation-level QLIKE losses,
- ζευγαρωμένη σύγκριση loss differentials,
- HAC / Newey-West στατιστική συμπερασματολογία,
- αυστηρά επικυρωμένα walk-forward forecast ledgers,
- calibration και normalized risk-targeting αξιολόγηση,
- leakage-safe στόχους μελλοντικής κίνησης τιμής και expanding
  ταξινόμηση forecast states,
- out-of-sample αξιολόγηση σταθερότητας intraday volatility profiles.
- παγωμένο H1 walk-forward volatility forecasting με explicit folds.

Το H1 forecasting component ενορχηστρώνει τα reusable data, feature και
model stages. Το reporting και η experiment-specific σύνθεση παραμένουν
στα notebooks.

Μελλοντικά, αν προκύψει πραγματική ανάγκη, μπορεί να προστεθεί ξεχωριστό
module για γενικούς walk-forward ημερολογιακούς μηχανισμούς.
"""

from src.evaluation.metrics import (
    evaluate_volatility_forecast,
    qlike_loss,
)
from src.evaluation.forecast_ledger import (
    DEFAULT_VOLATILITY_MODEL_COLUMNS,
    FORECAST_LEDGER_COLUMNS,
    build_forecast_ledger,
    combine_forecast_ledgers,
    compute_forecast_ledger_sha256,
    read_forecast_ledger,
    validate_forecast_ledger,
    write_forecast_ledger,
)
from src.evaluation.statistics import (
    compare_paired_losses_hac,
)
from src.evaluation.volatility_utility import (
    assess_calibration_monotonicity,
    compare_normalized_risk_targeting_hac,
    evaluate_non_overlapping_risk_targeting,
    summarize_calibration_by_quantile,
)
from src.evaluation.conditional_moves import (
    build_price_move_targets,
    classify_expanding_direction_target,
    classify_expanding_forecast_state,
)
from src.evaluation.intraday_seasonality import (
    IntradaySeasonalityDiagnostics,
    IntradayVolatilitySeasonalityEvaluator,
)
from src.evaluation.volatility_walk_forward import (
    VolatilityForecastSpec,
    VolatilityWalkForwardResult,
    run_volatility_walk_forward,
)

__all__ = [
    "DEFAULT_VOLATILITY_MODEL_COLUMNS",
    "FORECAST_LEDGER_COLUMNS",
    "IntradaySeasonalityDiagnostics",
    "IntradayVolatilitySeasonalityEvaluator",
    "VolatilityForecastSpec",
    "VolatilityWalkForwardResult",
    "assess_calibration_monotonicity",
    "build_forecast_ledger",
    "build_price_move_targets",
    "classify_expanding_direction_target",
    "classify_expanding_forecast_state",
    "combine_forecast_ledgers",
    "compare_paired_losses_hac",
    "compare_normalized_risk_targeting_hac",
    "compute_forecast_ledger_sha256",
    "evaluate_volatility_forecast",
    "evaluate_non_overlapping_risk_targeting",
    "qlike_loss",
    "read_forecast_ledger",
    "run_volatility_walk_forward",
    "summarize_calibration_by_quantile",
    "validate_forecast_ledger",
    "write_forecast_ledger",
]
