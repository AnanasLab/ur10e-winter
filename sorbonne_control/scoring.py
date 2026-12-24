"""Stops that still require a physical assessment of completed work."""


def assess_stop(status):
    code = status.partition(":")[0]
    return code in {"finished", "time_limit", "timeout", "policy_error"}


def outcome(points, maximum):
    return "complete" if points == maximum else "partial" if points else "empty"


def active_pairs(truth):
    """Contacting body pairs, from the 500 Hz worker or a detailed diagnostic."""
    if "active_pairs" in truth:
        return truth["active_pairs"]
    return [(c["a"], c["b"]) for c in truth["contacts"] if c["normal_N"] > 0]
