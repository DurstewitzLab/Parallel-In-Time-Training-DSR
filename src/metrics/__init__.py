from .registry import register, get_metric, available_metrics
from .stsp_gmm import state_space_divergence_gmm, state_space_divergence_gmm_with_delays

# Metrics are automatically registered via decorators when imported above
__all__ = [
    "register",
    "get_metric",
    "available_metrics",
    "state_space_divergence_gmm",
    "state_space_divergence_gmm_with_delays",
]
