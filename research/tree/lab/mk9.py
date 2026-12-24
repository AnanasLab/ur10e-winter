from pathlib import Path
T=Path(__file__).resolve().parents[1]
v=T/'archive/v8';d=T/'archive/v9';d.mkdir(exist_ok=True)
s=(v/'vision.py').read_text();i=s.index('def recheck');j=s.index('def side_map')
s=s[:i]+'''def patch(image, p, radius):
    n = round(radius/GRID)
    x, y = np.rint((p-XY[0,0])/GRID).astype(int)
    return image[max(y-n,0):y+n, max(x-n,0):x+n]


def changed(a, b):
    return cv.absdiff(a,b).max(2)>22


def recheck(previous, current, tree, side, gifts, source, goal):
    prev = View(previous,'wrist').top()
    im = View(current,'wrist').top()
    diff = changed(prev, im)
    found = find_gifts(im,tree,side)
    others = [(p,d) for p,d,*_ in gifts if np.linalg.norm(p-source)>.055]
    for p,d in others:
        if patch(diff,p,.4*d.mean()).mean()>.32:
            print('NEIGHBOR changed', np.rint(p*1000).astype(int).tolist(), flush=True)
        elif d.max()>.141:
            # A stationary long box should not split when a glint appears at one end.
            found = [g for g in found if np.linalg.norm(g[0]-p)>.48*d.max()]
            found.extend(g for g in gifts if g[0] is p)

    # A slipped parcel is still on the open table. Look for an unmatched
    # contour along the stroke with a changed patch and similar wrapping.
    route = goal-source
    candidates = []
    for p,*_ in found:
        if np.linalg.norm(p-tree)<.21 or any(np.linalg.norm(p-q)<.058 for q,d in others):
            continue
        t = np.clip((p-source)@route/(route@route),0,1)
        if np.linalg.norm(p-source-t*route)<.125:
            candidates.append(p)
    if len(candidates)==1:
        p = candidates[0]
        a,b = [np.percentile(patch(img,x,.036),[25,50,75],axis=(0,1)) for img,x in ((prev,source),(im,p))]
        if patch(diff,p,.036).mean()>.32 and np.mean(abs(a-b))<34:
            return found,p
    return found,None


'''+s[j:];(d/'vision.py').write_text(s)
s=(v/'agent.py').read_text().replace('changes, locate, recheck','changes, locate, recheck, changed, patch');i=s.index('async def fresh')
s=s[:i]+'''def stopped(o, q):
    return (not o['motion_blocked'] and abs(o['dq']).max()<.002 and
            abs(o['q']-q).max()<.002 and o['gripper_width'] is not None and
            abs(o['gripper_width']-WIDTH)<.002)


async def fresh(env, q):
    # Next tick need not mean next image. Check all three exposure times.
    o = env.observe()
    stamp = o['time']
    while o['time']-stamp < 2.:
        if o['motion_blocked']:
            return
        frames = [o['frames'][cam] for cam in ('wrist','left','right')]
        if (stopped(o,q) and o['q_image'] is not None and abs(o['q_image']-q).max()<.003
                and all(f['T_base_camera'] is not None and f['capture'] is not None and
                        max(stamp,o['time']-.35) < f['capture'] <= o['time'] for f in frames)):
            return o
        o = await env.next_observation(o['tick'])


class Stale(Exception):
    """Rejected before execution, never a partial move."""


async def move(env, q):
    tm = times(q)
    now = env.observe()
    if not stopped(now,q[0]) or now['time']+tm[-1]>410:
        return
    reply = await env.arm.follow_trajectory(tm,q[1:],expected_start=now['q'],deadline=now['time']+4.)
    if reply['status']=='succeeded':
        return await fresh(env,q[-1])
    print('STOP',reply,flush=True)
    if reply['status']=='rejected' and reply['reason'].lower() in ('stale','stale start'):
        raise Stale


def update(base, obs, tracks, tree, shift, goal, radius, side, previous, slip):
    now = {s:side_map(obs,s) for s in (-1,1)}
    old = {s:side_map(previous,s) for s in now}
    maps = {s:changes(base[s],now[s]) for s in now}
    diff = {s:changed(old[s],now[s]) for s in now}
    revised = []
    for i,(p,r,s,known) in enumerate(tracks + [(goal,radius,side,True)]):
        last = i==len(tracks)
        if last and slip is not None:
            print('RETRY',i,mm(slip),mm(norm(slip-tree)),flush=True)
            break
        guess = p if last else p+shift*.5
        if last:
            mask = .75*maps[s]+.25*changes(old[s],now[s])
            x = locate(mask,guess,r,revised,.036)
            if x is not None:
                x = .55*x + .45*guess - [0,.003]
        elif patch(diff[s],p,r).mean()<.27:
            # Do not let a stationary silhouette drift as the map gets crowded.
            x = p if known else None
            guess = p
        else:
            print('NEIGHBOR under tree changed',i,flush=True)
            x = locate(maps[s],guess,r,revised,.034) if known else None
            if x is not None:
                x = .70*x + .30*guess
        if x is None:
            print('UNKNOWN',i,mm(guess),flush=True)
            revised.append((guess,r,s,False))
        else:
            dist = norm(x-tree)
            label = 'EDGE' if abs(dist-RADIUS)<.024 else ('NEAR' if dist<RADIUS else 'FAR')
            print('TRACK',i,mm(x),mm(dist),label,'change',mm(x-p),flush=True)
            revised.append((x,r,s,True))
    return revised


async def play(env, routes):
    o = env.observe()
    if o['motion_blocked'] or abs(o['q']-Q0).max()>.002 or abs(o['dq']).max()>.002:
        return
    jaw = await env.gripper.target(WIDTH)
    if jaw['status']!='succeeded':
        return
    o = await fresh(env,Q0)
    if not o:
        return
    tree = treetop(o)
    if tree is None:
        return
    base = {s:side_map(o,s) for s in (-1,1)}
    tracks, tried = [], []
    for side in (-1,1):
        q = np.vstack((o['q'],routes.look[side])) if side==-1 else np.vstack((o['q'],Q0,routes.look[side]))
        if routes.fail(q) or clear(q,tree)<.008:
            return
        o = await move(env,q)
        if not o:
            return
        gifts = look(o, tree, side)
        print('SCAN',side,mm(tree),[mm(p) for p,*_ in gifts],flush=True)
        retry = True
        for _ in range(7):
            occupied = [(p,r+(.002 if known else .013)) for p,r,_,known in tracks]
            plan = choose(routes,gifts,tree,side,occupied,tried)
            if not plan:
                break
            q,p,goal,radius = plan
            previous = o
            try:
                o = await move(env,q)
            except Stale:
                if not retry:
                    return
                retry = False
                o = await fresh(env,q[0])
                check = treetop(o) if o else None
                if check is None or norm(check-tree)>.005:
                    return
                tree = check
                gifts = look(o,tree,side)
                continue
            if not o:
                return
            new = treetop(o)
            print('OBS',round(o['time'],2),mm(new) if new is not None else 'occluded',flush=True)
            if new is None:
                return
            found, slip = recheck(previous,o,new,side,gifts,p,goal)
            print('SEEN',[mm(x) for x,*_ in found],flush=True)
            tracks = update(base,o,tracks,new,new-tree,goal,radius,side,previous,slip)
            moved = norm(new-tree)
            tried.append(p)
            gifts,tree = found,new
            if moved>.024:
                # Large translation or tilt: no more pressure from this side.
                o = await fresh(env,q[-1])
                check = treetop(o) if o else None
                if check is None or moved>.055 or norm(check-tree)>.005:
                    return
                tree = check
                break


async def run(env):
    routes = Routes()
    try:
        await play(env,routes)
    except Stale:
        return
    finally:
        routes.close()
'''
(d/'agent.py').write_text(s)
(d/'motion.py').write_text((v/'motion.py').read_text())
