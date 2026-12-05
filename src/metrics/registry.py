from typing import Callable, Dict

MetricFn = Callable[..., float]
_METRICS: Dict[str, MetricFn] = {}


def register(name: str) -> Callable[[MetricFn], MetricFn]:
    def _decorator(fn: MetricFn) -> MetricFn:
        if name in _METRICS:
            raise ValueError(f"Metric '{name}' already registered.")
        _METRICS[name] = fn
        return fn

    return _decorator


def get_metric(name: str) -> MetricFn:
    if name not in _METRICS:
        raise ValueError(f"Metric '{name}' not found.")
    return _METRICS[name]


def available_metrics() -> list[str]:
    return list(_METRICS.keys())
