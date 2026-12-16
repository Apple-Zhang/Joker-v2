from .collections import *
    
def make_criterion(criterion: str, c: float = 1.0, **kwargs) -> DualCriterion:
    if criterion == "mse":
        return MeanSquareError(c=c)
    elif criterion == "huber":
        delta = kwargs.get("delta", kwargs.get("delta_huber", 0.5))
        return Huber(c=c, delta=0.5 if delta is None or delta <= 0 else delta)
    elif criterion == "svm":
        return SquaredHinge(c=c)
    elif criterion == "log":
        return LogLoss(c=c, dtype=kwargs["dtype"])
    elif criterion == "svr":
        return EpsInsensitive(c=c, eps=kwargs["eps"])
    else:
        raise ValueError(f"Unknown criterion: {criterion}")
    
__all__ = ["make_criterion", "MeanSquareError", "Huber", "SquaredHinge", "LogLoss", "EpsInsensitive"]