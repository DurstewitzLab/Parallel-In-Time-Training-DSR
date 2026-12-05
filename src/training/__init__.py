"""Training utilities."""

_EXPORTS = {
    "BaseTrainer": ("base_trainer", "BaseTrainer"),
    "TrainingDiverged": ("base_trainer", "TrainingDiverged"),
    "SlowNewtonAbort": ("base_trainer", "SlowNewtonAbort"),
    "Trainer": ("trainer", "Trainer"),
    "GTFTrainer": ("gtf_trainer", "GTFTrainer"),
    "GTFDEERTrainer": ("gtf_deer_trainer", "GTFDEERTrainer"),
    "GTFLoss": ("gtf_loss", "GTFLoss"),
    "GTFDEERLoss": ("gtf_deer_loss", "GTFDEERLoss"),
    "compute_loss": ("loss", "compute_loss"),
    "MARRegularizer": ("regularization", "MARRegularizer"),
    "ParameterRegularizer": ("regularization", "ParameterRegularizer"),
    "BRegularizer": ("regularization", "BRegularizer"),
    "BConditionRegularizer": ("regularization", "BConditionRegularizer"),
    "StateRegularizer": ("regularization", "StateRegularizer"),
    "LatentEnergyRegularizer": ("regularization", "LatentEnergyRegularizer"),
    "Penalty": ("regularization", "Penalty"),
    "RNNComponents": ("regularization", "RNNComponents"),
    "extract_components": ("regularization", "extract_components"),
    "create_regularizers": ("regularization", "create_regularizers"),
}


def __getattr__(name):
    """Lazily import training exports to avoid helper/evaluation import cycles."""
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = _EXPORTS[name]
    from importlib import import_module

    value = getattr(import_module(f".{module_name}", __name__), attr_name)
    globals()[name] = value
    return value

__all__ = [
    "BaseTrainer",
    "TrainingDiverged",
    "SlowNewtonAbort",
    "Trainer",
    "GTFTrainer",
    "GTFDEERTrainer",
    "GTFLoss",
    "GTFDEERLoss",
    "MARRegularizer",
    "ParameterRegularizer",
    "BRegularizer",
    "BConditionRegularizer",
    "StateRegularizer",
    "LatentEnergyRegularizer",
    "Penalty",
    "RNNComponents",
    "extract_components",
    "create_regularizers",
    "compute_loss",
]
