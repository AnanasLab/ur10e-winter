"""Reverse the checked path up to the observation pose that began this pick."""

from arm import Way


def retreat(plan, visited, obs, holding, start_q=None):
    grip = plan.grip
    completed = [s for s in visited if s.phase != "observe"]
    pre = []
    for s in completed:
        if s.phase == "grip":
            break
        pre.append(s)
    post = completed[len(pre) + 1 :]
    ret = []

    def reverse(s, w):
        ret.append(Way("recover", s.q, w, w))

    opened = grip.open
    if len(pre) == len(completed):
        # If the approach was interrupted, return along the prefix already travelled.
        for s in reversed(pre):
            reverse(s, s.nominal)
    elif holding:
        # Keep contact until the package has returned to its original support.
        for s in reversed(post):
            ret.append(Way("recover", s.q, 0.0, grip.width))
        pick = completed[len(pre)]
        ret.extend(
            [
                Way("recover", pick.q, 0.0, grip.width, 0.08),
                Way("return-release", pick.q, opened, opened, 0.1),
            ]
        )
        for s in reversed(pre):
            if s.phase != "pick":
                reverse(s, opened)
    elif not post:
        ret.append(Way("empty-open", obs["q"], opened, opened, 0.05))
        for s in reversed(pre):
            if s.phase != "pick":
                reverse(s, opened)
    else:
        ret.append(Way("empty-open", obs["q"], grip.width, grip.width, 0.05))
        # Retrace to the highest completed lift. Never descend to a lost item.
        for s in reversed(post):
            reverse(s, grip.width)
            if s.phase == "lift":
                break
        for s in reversed(pre):
            if s.phase in ("above", "approach-side"):
                reverse(s, opened)
    stop = next(s for s in plan.steps if s.phase == "observe")
    ret.append(
        Way("observe", stop.q if start_q is None else start_q, stop.width, stop.nominal, stop.settle)
    )
    return ret
