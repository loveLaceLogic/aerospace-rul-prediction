"""Maintenance priority rules: the ONE place where alert thresholds are defined.

Thresholds are in engine cycles of predicted remaining useful life (RUL).
Change them here and every script (alerts, dashboard, API) picks them up.
"""

HIGH_RUL_THRESHOLD = 30    # below this: act now
MEDIUM_RUL_THRESHOLD = 75  # below this: plan maintenance


def priority_for(predicted_rul: float) -> tuple[str, str]:
    """Return (priority, recommended_action) for a predicted RUL."""
    if predicted_rul < HIGH_RUL_THRESHOLD:
        return "HIGH", "Immediate maintenance required"
    if predicted_rul < MEDIUM_RUL_THRESHOLD:
        return "MEDIUM", "Schedule maintenance soon"
    return "LOW", "Continue monitoring"
