"""Sweep low, retreat outward, observe again. All positions are in table metres."""
from vision import GRID, look, treetop, side_map, changes, locate, recheck, changed, patch, disturbed
from motion import Routes, Q0, WIDTH, times, clear, seek, wrap
from numpy.linalg import norm
import numpy as np

RADIUS = .150


def mm(v):
    return np.rint(np.asarray(v)*1000).astype(int).tolist()


def size(gift):
    return np.clip(.465*gift[1].mean(), .039, .072)


def curve(p, goal, side, lead, turn, extra=0):
    # Cubic curve of the payload. Keep both fingertips behind its tangent.
    v = goal - p
    step = .5*np.tan(np.deg2rad(turn))*side*np.stack((-v[..., 1], v[..., 0]), axis=-1)

    def path(m):
        a = np.linspace(0, 1, m)[:, None]
        gift = p + a*v + (a**3 - a)*step
        d = v + (3*a*a - 1)*step
        d /= norm(d, axis=-1, keepdims=True)
        return gift - (lead + extra*np.maximum(0, 1 - 4*a))*d, d

    return path


def proposals(gifts, tree, side, occupied, tried):
    # Sample endpoints on a half-ring; use curvature to vary the final bearing.
    deg, turn = np.mgrid[-55:97:7, -40:42:20].reshape(2, -1)
    rad = np.deg2rad(deg)
    unit = np.column_stack((side*np.cos(rad), np.sin(rad)))
    goal = tree + (RADIUS - .018)*unit
    for i, item in enumerate(gifts):
        p, sz, theta, area = item
        dist = norm(p - tree)
        if dist < .207 or not .041 <= sz.min() <= .15:
            continue
        if any(norm(p - q) < .057 for q in tried):
            continue
        if any(norm(p - q) < .063 for q, r in occupied):
            continue
        # Support distance of the back face plus pad overhang. A low fill
        # ratio indicates a recessed edge (star, heart, etc.).
        fill = area*GRID**2/sz.prod()
        radius = size(item)
        lead = np.clip(.5*sz.mean() + .013, .051, .073)
        lead += .016*np.clip((fill - .8)*2, -.55, .23)
        if sz.max() > .148:
            lead = np.clip(.5*sz.min() + .024, .058, .071)
        path = curve(p, goal[:, None, :], side, lead, turn[:, None, None])
        xy, d = path(13)
        d0, d1 = d[:, 0], d[:, -1]
        h = np.deg2rad(theta)
        c = abs(d0 @ [np.cos(h), np.sin(h)])
        s = np.sqrt(np.maximum(0, 1 - c*c))
        ext = .5*(c*sz[0] + s*sz[1])
        ext = np.clip(ext - .030*max(0, .95 - fill), lead - .018, .112)
        free = ([.634, .254] - .031*abs(d0[:, ::-1]) + np.sign(d0)*p)/np.maximum(abs(d0), 1e-6)
        start = np.minimum(free.min(1), ext + .027)
        obj = xy + lead*d
        back = np.maximum(0, 1 - 4*np.linspace(0, 1, 13))[:, None]
        xy -= (start - lead)[:, None, None]*back*d
        approach = -(unit*d1).sum(1)
        valid = (norm(xy[:, -1] - tree, axis=1) > .173) & (start > ext + .014) & (approach > .31)
        gap = np.full(len(goal), .06)
        for q, r in occupied:
            space = np.minimum(norm(obj - q, axis=2).min(1) - radius, norm(xy - q, axis=2).min(1) - .036) - r
            gap = np.minimum(gap, space)
        valid &= gap > -.001
        # Prefer broad contact and avoid loading the base through a neighbour.
        edge = np.minimum(c, s) * np.clip((fill - .75)/.15, 0, 1)
        # Narrow-end pushes of a long parcel tend to pivot at the corner.
        axial = c if sz[0] > sz[1] else s
        lever = np.clip(sz.max()/sz.min() - 1.28, 0, 1)*np.clip((fill - .72)/.18, 0, 1)
        cost = (.27*dist + .37*(1 - approach) + .004*abs(turn) + .006*np.maximum(0, deg - 62)
                + .32*max(0, sz.max()/sz.min() - 1.53) + 4*np.maximum(0, .021 - gap)
                + .10*max(0, .77 - fill) + np.maximum(0, ext + .026 - start)*3 + .50*edge + .46*lever*axial)
        for j in np.flatnonzero(valid):
            gen = curve(p, goal[j], side, lead, turn[j], start[j] - lead)
            yield i, cost[j], p, goal[j], radius, gen, deg[j], turn[j]


def choose(routes, gifts, tree, side, occupied, tried):
    """Plan up to three compatible pushes; commit to the first only."""
    groups = list(proposals(gifts, tree, side, occupied, tried))
    if not groups or len(gifts) > 8:
        return
    # Half-table. For every path find the obstacle set at the sources,
    # then the directed conflict graph when earlier moves have freed them.
    src, cost, _, b, r, gen, deg, _ = zip(*groups)
    i = np.array(src)
    bits = 1 << i
    cost = np.asarray(cost)
    r = np.asarray(r)
    b = np.array(b)
    M = len(groups)
    xy, d = map(np.stack, zip(*(a(11) for a in gen)))
    lead = norm(xy[:, -1] - b, axis=1)
    obj = xy + lead[:, None, None]*d

    def gap(q, z):
        return np.minimum(norm(obj - q, axis=2).min(1) - r, norm(xy - q, axis=2).min(1) - .036) - z

    at_source = np.stack([gap(v[0], size(v)) for v in gifts]).T
    at_source[np.arange(M), i] = .15
    # Bit j means that parcel j must first vacate its starting position.
    need = (at_source < -.009).astype(int) @ (1 << np.arange(len(gifts)))
    # dest[i,j] is the gap for push j after placing i. Reuse identical slots.
    _, idx, inv = np.unique(deg, return_index=True, return_inverse=True)
    dest = np.stack([gap(q, 0) for q in b[idx]])[inv] - r[:, None]
    good = (i[:, None] != i) & (dest > -.004)
    penalty = np.maximum(.016 - dest, 0)*5
    ok = np.ones(M, bool)
    tested = {}

    def chain(it):
        first = np.flatnonzero((need == 0) & ok)
        if not len(first):
            return []
        c1 = cost + 3.1*np.maximum(0, .021 - at_source.min(1))
        j = first[c1[first].argmin()]
        best, saved = c1[j] - 1., [j]
        # Bound planning time by falling back from triples to pairs to singles.
        if it >= 95:
            return saved
        m, n = np.nonzero(good[first] & ok & (need[None, :] & ~bits[first, None] == 0))
        if not len(m):
            return saved
        m = first[m]
        c2 = c1[m] + .78*cost[n] + penalty[m, n] - 1.75
        z = c2.argmin()
        if c2[z] < best:
            best, saved = c2[z], [m[z], n[z]]
        if len(gifts) < 3 or it >= 70:
            return saved
        for k in range(0, len(m), 768):
            a, f = m[k:k + 768], n[k:k + 768]
            allow = good[a] & good[f] & ok & ((need & ~(bits[a] | bits[f])[:, None]) == 0)
            if not allow.any():
                continue
            v, u = np.nonzero(allow)
            c3 = c2[k + v] + .65*cost[u] + penalty[a[v], u] + penalty[f[v], u] - .57
            z = c3.argmin()
            if c3[z] < best:
                best, saved = c3[z], [a[v[z]], f[v[z]], u[z]]
        return saved

    for attempt in range(135):
        order = chain(attempt)
        if not order:
            return
        for j in order:
            if j in tested:
                continue
            tested[j] = next(seek(routes, gen[j], side, tree), None)
            if not tested[j]:
                ok[j] = False
                break
        else:
            j = order[0]
            _, _, start, goal, radius, path, angle, yaw = groups[j]
            opt, way = tested[j]
            q = wrap(routes, way, side, tree)
            a, b = path(2)[0]
            print('PLAN', mm(start), mm(goal), mm(a), mm(b), opt, 'time', round(times(q)[-1], 1),
                  'deg', angle, 'turn', yaw, 'after', len(tested), 'order',
                  [int(deg[k]) for k in order], flush=True)
            return q, start, goal, radius


def stopped(o, q):
    return (not o['motion_blocked'] and abs(o['dq']).max() < .002 and
            abs(o['q'] - q).max() < .002 and o['gripper_width'] is not None and
            abs(o['gripper_width'] - WIDTH) < .002)


async def fresh(env, q):
    # Next tick need not mean next image. Check all three exposure times.
    o = env.observe()
    stamp = o['time']
    while o['time'] - stamp < 2.:
        if o['motion_blocked']:
            return
        frames = [o['frames'][cam] for cam in ('wrist', 'left', 'right')]
        if (stopped(o, q) and o['q_image'] is not None and abs(o['q_image'] - q).max() < .003
                and all(f['T_base_camera'] is not None and f['capture'] is not None and
                        max(stamp, o['time'] - .35) < f['capture'] <= o['time'] for f in frames)):
            return o
        o = await env.next_observation(o['tick'])


class Stale(Exception):
    """Stale observation or rejection before execution, never a partial move."""


async def move(env, q):
    tm = times(q)
    now = env.observe()
    if not stopped(now, q[0]) or now['time'] + tm[-1] > 410:
        return
    reply = await env.arm.follow_trajectory(tm, q[1:], expected_start=now['q'], deadline=now['time'] + 4.)
    if reply['status'] == 'succeeded':
        return await fresh(env, q[-1])
    print('STOP', reply, flush=True)
    if reply['status'] == 'rejected' and str(reply.get('reason')).lower() in ('stale', 'stale start'):
        raise Stale


def update(base, obs, tracks, tree, shift, goal, radius, side, previous, slip):
    """Track (XY, support radius, view side, observed); keep hidden slots reserved."""
    now = {s: side_map(obs, s) for s in (-1, 1)}
    old = {s: side_map(previous, s) for s in now}
    maps = {s: changes(base[s], now[s]) for s in now}
    diff = {s: changed(old[s], now[s]) for s in now}
    revised = []
    for i, (p, r, s, known) in enumerate(tracks + [(goal, radius, side, True)]):
        last = i == len(tracks)
        if last and slip is not None:
            print('RETRY', i, mm(slip), mm(norm(slip - tree)), flush=True)
            break
        guess = p if last else p + shift*.5
        if last:
            mask = .75*maps[s] + .25*changes(old[s], now[s])
            x = locate(mask, guess, r, revised, .036)
            if x is not None:
                x = .55*x + .45*guess - [0, .003]
        elif patch(diff[s], p, r).mean() < .27:
            # Do not let a stationary silhouette drift as the map gets crowded.
            x = p if known else None
            guess = p
        else:
            print('NEIGHBOR under tree changed', i, flush=True)
            x = locate(maps[s], guess, r, revised, .046) if known else None
            if x is not None:
                x = .70*x + .30*guess
        if x is None:
            print('UNKNOWN', i, mm(guess), flush=True)
            revised.append((guess, r, s, False))
        else:
            dist = norm(x - tree)
            label = 'EDGE' if abs(dist - RADIUS) < .024 else ('NEAR' if dist < RADIUS else 'FAR')
            print('TRACK', i, mm(x), mm(dist), label, 'change', mm(x - p), flush=True)
            revised.append((x, r, s, True))
    return revised


async def play(env, routes):
    o = env.observe()
    if o['motion_blocked'] or abs(o['q'] - Q0).max() > .002 or abs(o['dq']).max() > .002:
        return
    jaw = await env.gripper.target(WIDTH, deadline=o['time'] + 4.)
    if jaw['status'] != 'succeeded':
        return
    o = await fresh(env, Q0)
    if not o:
        return
    tree = treetop(o)
    if tree is None:
        return
    base = {s: side_map(o, s) for s in (-1, 1)}
    tracks, tried = [], []
    for side in (-1, 1):
        q = np.vstack((o['q'], routes.look[side])) if side == -1 else np.vstack((o['q'], Q0, routes.look[side]))
        if routes.fail(q) or clear(q, tree) < .008:
            return
        o = await move(env, q)
        if not o:
            return
        gifts = look(o, tree, side)
        print('SCAN', side, mm(tree), [mm(p) for p, *_ in gifts], flush=True)
        retry = True
        for _ in range(7):
            occupied = [(p, r + (.002 if known else .013)) for p, r, _, known in tracks]
            plan = choose(routes, gifts, tree, side, occupied, tried)
            if not plan:
                break
            q, p, goal, radius = plan
            # Planning can take longer than the vision latency. Verify the starting
            # scene against the latest exposure, including the path to the trunk.
            previous = await fresh(env, q[0])
            check = treetop(previous) if previous else None
            if check is None or norm(check - tree) > .008:
                return
            try:
                if disturbed(o, previous, p, goal):
                    raise Stale
                o = await move(env, q)
            except Stale:
                if not retry:
                    return
                retry = False
                o = await fresh(env, q[0])
                check = treetop(o) if o else None
                if check is None or norm(check - tree) > .005:
                    return
                tree = check
                gifts = look(o, tree, side)
                continue
            if not o:
                return
            new = treetop(o)
            print('OBS', round(o['time'], 2), mm(new) if new is not None else 'occluded', flush=True)
            if new is None:
                return
            found, slip = recheck(previous, o, new, side, gifts, p, goal)
            print('SEEN', [mm(x) for x, *_ in found], flush=True)
            tracks = update(base, o, tracks, new, new - tree, goal, radius, side, previous, slip)
            moved = norm(new - tree)
            tried.append(p)
            gifts, tree = found, new
            if moved > .024:
                # Large translation or tilt: no more pressure from this side.
                o = await fresh(env, q[-1])
                check = treetop(o) if o else None
                if check is None or moved > .055 or norm(check - tree) > .005:
                    return
                tree = check
                break


async def run(env):
    routes = Routes()
    try:
        await play(env, routes)
    except Stale:
        return
    finally:
        routes.close()
