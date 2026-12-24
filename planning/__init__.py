"""Optional adapter for a single cuRobo MotionGenResult. No GPU import at startup."""
import numpy as np
from sorbonne.model import JOINTS, LINKS
from sorbonne_control.control import ACC, DT, MAX, MIN, SPEED, PROFILE, PATH_SPEED, PATH_ACCEL


def _numpy(value):
    if hasattr(value, 'detach'):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _corners(q, tolerance):
    """Split at maximum deviation using path length to preserve reversals."""
    if tolerance == 0:
        return np.arange(len(q))
    arc = np.r_[0., np.linalg.norm(np.diff(q, axis=0), axis=1).cumsum()]
    keep = {0, len(q)-1}
    work = [(0, len(q)-1)]
    while work:
        a, b = work.pop()
        if b <= a+1 or arc[b] == arc[a]:
            continue
        u = (arc[a+1:b]-arc[a]) / (arc[b]-arc[a])
        errors = np.abs(q[a+1:b]-q[a]-u[:, None]*(q[b]-q[a])).max(axis=1)
        if errors.max() > tolerance:
            i = a+1+int(errors.argmax())
            keep.add(i)
            if len(keep) > 1024:
                raise ValueError('Too many Winter waypoints')
            work.extend([(a, i), (i, b)])
    return np.array(sorted(keep))


def _retime(q, intervals):
    # Upper bound on TCP travel from the sum of downstream link lengths.
    radii = np.zeros(6)
    active = 0
    for name, _, frame, joint, *_ in LINKS:
        radii[:active] += np.linalg.norm(frame[:3, 3])
        if joint is not None:
            active = joint+1
        if name == 'tcp':
            break
    d = np.abs(np.diff(q, axis=0))
    # Quintic rest-to-rest peaks match environment.plan. Keep extra
    # acceleration margin for an initial position within SDK's 2 mrad tolerance.
    d[0] += .002
    duration = np.maximum.reduce([
        intervals, (PATH_SPEED*d/SPEED[:6]).max(axis=1),
        np.sqrt(PATH_ACCEL*d/ACC[:6]).max(axis=1), PATH_SPEED*(d @ radii)/PROFILE.tcp_speed,
    ])
    counts = np.maximum(1, np.ceil(duration/DT))
    if counts.sum()*DT > 420:
        raise ValueError('Retimed trajectory exceeds 420 seconds')
    return np.r_[0., counts.cumsum()*DT]


def from_curobo(result, *, dt=None, tolerance=.001, joint_names=None):
    """Return Winter times and unwrapped joint angles, including expected start.

    tolerance is in radians per axis. Zero retains every point. Only geometry
    and a lower bound on segment durations are imported, not velocities.
    """
    ok = _numpy(result.success)
    if ok.size != 1 or ok.item() != 1:
        raise ValueError('Expected a single successful cuRobo result')
    step = _numpy(result.interpolation_dt if dt is None else dt)
    if step.size != 1 or not np.isfinite(step.item()) or step.item() <= 0:
        raise ValueError('Expected one positive interpolation period in seconds')
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError('Invalid joint tolerance')
    plan = result.get_interpolated_plan()
    names = getattr(plan, 'joint_names', None)
    if names is None:
        names = joint_names
    elif joint_names is not None and tuple(names) != tuple(joint_names):
        raise ValueError('Joint names conflict with plan metadata')
    if names is None or len(names) != 6 or set(names) != set(JOINTS):
        raise ValueError('Expected six named UR10e joints')
    q = _numpy(plan.position).astype(float)
    if q.ndim == 3 and q.shape[0] == 1:
        q = q[0]
    if q.ndim != 2 or q.shape[1] != 6 or len(q) < 2:
        raise ValueError('Expected one trajectory of shape (N,6), N >= 2')
    q = q[:, [list(names).index(k) for k in JOINTS]]
    if not np.isfinite(q).all() or np.any((q < MIN[:6]) | (q > MAX[:6])):
        raise ValueError('Invalid positions or Winter joint bounds exceeded')
    keep = _corners(q, tolerance)
    if len(keep) > 1024:
        raise ValueError('Too many Winter waypoints')
    path = q[keep]
    return _retime(path, np.diff(keep)*float(step.item())), path


def follow_curobo(arm, result, *, deadline=None, dt=None, tolerance=.001, joint_names=None):
    """Submit to a stationary SDK arm. Guard and runtime still validate the path."""
    t, q = from_curobo(result, dt=dt, tolerance=tolerance, joint_names=joint_names)
    return arm.follow_trajectory(t, q, deadline=deadline)
