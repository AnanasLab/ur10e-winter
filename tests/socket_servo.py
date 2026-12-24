"""Replay local approaches in the Gifts servo. Only the empty gripper is checked."""

from socket_access import *
import time


def replay(c, b, steps):
    c.reset(steps[0])
    ticks = 0
    for goal in steps[1:]:
        for j in range(200):
            c.step(goal)
            ticks += 1
            if c.blocked:
                return c.why
            if blocked(b, c.x):
                return "branch"
            if np.max(abs(goal - c.x)) < 0.0001 and np.max(abs(c.v)) < 0.002:
                break
        else:
            return "timeout"
    return ticks


if __name__ == "__main__":
    s, c, b = setup()
    for d in [0.05, 0.07, 0.08]:
        for i in range(13):
            st = access(s, i, d, c, b)
            print(i, d, replay(c, b, st) if st else "no IK", flush=True)
    c.close()
