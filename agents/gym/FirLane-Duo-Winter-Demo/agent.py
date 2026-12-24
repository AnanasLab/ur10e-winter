"""Sweep low, retreat outward, observe again. All positions are in table metres."""
import tier
from vision import GRID, look, treetop, side_map, changes, locate, recheck, changed, patch, disturbed
import time
from motion import fk, INV, ik, tool, Routes, Q0, WIDTH, times, clear, seek, wrap, guarded
from numpy.linalg import norm
import numpy as np

import sdk
RADIUS = sdk.specification()['rules']['gift_radius_m']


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


def proposals(gifts, tree, side, occupied, tried, allowance, recovery=False):
    # Sample endpoints on a half-ring; use curvature to vary the final bearing.
    deg, turn = np.mgrid[-55:97:7, -40:42:20].reshape(2, -1)
    if recovery:
        # Fill gaps between originally sampled bearings. The rule and the
        # allowance are unchanged. Extra oblique pushes only on later visits.
        deg,turn=np.mgrid[-88:109:5,-54:55:18].reshape(2,-1)
    rad = np.deg2rad(deg)
    unit = np.column_stack((side*np.cos(rad), np.sin(rad)))
    goal = tree + (RADIUS - .015 - allowance)*unit
    for i, item in enumerate(gifts):
        p, sz, theta, area = item
        dist = norm(p - tree)
        if dist < (.182 if recovery else .207) or not .041 <= sz.min() <= .15:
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
        valid = (norm(xy[:, -1] - tree, axis=1) > .165) & (start > ext + .014) & (approach > .31)
        if recovery:
            valid &= (norm(goal-p,axis=1) < dist+.012) & (np.sum(d0*(tree-p),axis=1)>.25*dist)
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


def sector(footprint,c,tree):
    if footprint is None:return True
    outside=c+(c-tree)*.24
    return (patch(footprint,c,.040).mean()<.50 and patch(footprint,outside,.036).mean()<.45)


def choose(routes, gifts, tree, side, occupied, tried, driver, allowance, recovery=False, footprint=None):
    """Plan up to three compatible pushes; commit to the first only."""
    groups = list(proposals(gifts, tree, side, occupied, tried, allowance, recovery))
    if footprint is not None:
        cache={}
        def free(group):
            # Static side view warped onto the support plane. Detect filled
            # sectors missed by the circular tracks; do not press a third box
            # into an occupied corridor. Only use after a push on this side.
            k=group[6]
            if k not in cache:
                cache[k]=sector(footprint,group[3],tree)
            return cache[k]
        groups=[g for g in groups if free(g)]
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
    if recovery:
        # Avoid quadratic allocation on the finer recovery grid.
        good=penalty=None
    else:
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
        if recovery or it >= 95:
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
            driver.pulse()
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
        driver.pulse()
        order = chain(attempt)
        if not order:
            return
        for j in order:
            driver.pulse()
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
            q = guarded(routes, q)
            if q is None:
                ok[j] = False
                continue
            a, b = path(2)[0]
            print('PLAN', mm(start), mm(goal), mm(a), mm(b), opt, 'time', round(times(q)[-1], 1),
                  'deg', angle, 'turn', yaw, 'after', len(tested), 'order',
                  [int(deg[k]) for k in order], flush=True)
            return q, start, goal, radius


def update(base, obs, tracks, tree, shift, goal, radius, side, previous, slip):
    """Track (XY, support radius, view side, observed); keep hidden slots reserved."""
    now = {s: side_map(obs, s) for s in (-1, 1)}
    old = {s: side_map(previous, s) for s in now}
    visible = [s for s in now if all(u[s] is not None for u in (base,old,now))]
    maps = {s: changes(base[s], now[s]) for s in visible}
    diff = {s: changed(old[s], now[s]) for s in visible}
    revised = []
    for i, (p, r, s, known) in enumerate(tracks + [(goal, radius, side, True)]):
        last = i == len(tracks)
        if last and slip is not None:
            print('RETRY', i, mm(slip), mm(norm(slip - tree)), flush=True)
            break
        guess = p if last else p + shift*.5
        if s not in visible:
            x=None
        elif last:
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




class Stop(Exception):
    pass


def log(*a):
    print(*a,flush=True)


class Driver:
    def __init__(self,env):
        self.gap=WIDTH;self.holding=None
        self.env=env
        self.o,_=env.reset()
        self.q=Q0
        self.last=time.monotonic()
        if self.o['motion_blocked'] or max(abs(self.o['q']-Q0))>.005:
            raise Stop('not home')

    def tick(self):
        self.o,_,end,timeout,info=self.env.step(sdk.action(self.q,self.gap))
        self.last=time.monotonic()
        if timeout or end:
            raise Stop('episode ended')
        if self.o['motion_blocked'] or info.get('motion_blocked'):
            raise Stop('guard '+str(info))
        if not info.get('accepted',True):
            log('REJECT',info)
            if info.get('reason')!='late':
                raise Stop('invalid action')
        if self.holding is not None and (self.o['gripper_width'] is None or abs(self.o['gripper_width']-self.holding)>.006):
            raise Stop('lost hold')
        return self.o

    def jaw(self,width):
        self.gap=width;self.holding=None
        self.move([self.q])

    def pulse(self):
        if time.monotonic()-self.last>.105:
            self.tick()

    def reached(self):
        o=self.o
        return (max(abs(o['q']-self.q))<.002 and max(abs(o['dq']))<.009 and
                o['gripper_width'] is not None and abs(o['gripper_width']-(self.gap if self.holding is None else self.holding))<.004)

    def move(self,path):
        for q in path:
            self.q=q
            start=self.o['time']
            while True:
                o=self.tick()
                if self.reached():break
                if o['time']-start>12:
                    raise Stop(('tracking timeout',max(abs(q-o['q'])),o['gripper_width']))
                if o['time']-start>1.3 and (o['gripper_width'] is None or abs(o['gripper_width']-(self.gap if self.holding is None else self.holding))>.004):
                    raise Stop('jaw not confirmed')

    def fresh(self):
        t=self.o['time']
        while self.o['time']-t<2.:
            o=self.tick()
            if not self.reached(): continue
            good={}
            for k,f in o['frames'].items():
                if (f.get('capture') is not None and max(t,o['time']-.35)<f['capture']<=o['time']
                    and f.get('T_base_camera') is not None and
                    (k in ('left','right') or (f.get('q_image') is not None and max(abs(f['q_image']-self.q))<.004))):
                    good[k]=f
            if 'wrist' in good and len(good)>=3:
                return dict(o,frames=good)
        raise Stop('no fresh views / jaw')


def observe(driver):
    o=driver.fresh()
    axis=treetop(o)
    log('AXIS',round(o['time'],2),mm(axis.xy) if axis else None,
        (mm(axis.height),mm(axis.error),axis.views) if axis else 'uncertain','jaw',mm(o['gripper_width']))
    return o,axis


def relocate(driver,routes,path,axis):
    q=np.vstack((driver.q,*path))
    if routes.fail(q) or (axis and clear(q,axis.xy)<axis.error):
        raise Stop('no clear observation path')
    full=guarded(routes,q)
    if full is None:raise Stop('insufficient braking room')
    driver.move(full[1:])


def verify_slots(base,o,tracks):
    """Revisit unconfirmed placements with the two fixed-camera views."""
    if all(t[3] for t in tracks):return tracks
    maps={}
    for s in (-1,1):
        cur=side_map(o,s)
        if base[s] is not None and cur is not None:maps[s]=changes(base[s],cur)
    revised=[t for t in tracks if t[3]]
    for p,r,s,known in tracks:
        if known:continue
        if s in maps:
            x=locate(maps[s],p,r,revised,.043)
            if x is not None:
                revised.append((.7*x+.3*p,r,s,True));log('RELOCATED',mm(x));continue
        # No new silhouette around the projected base from either side.
        # Ambiguous (hidden by branches) slots remain reserved.
        if len(maps)==2 and max(patch(m,p,r*.85).mean() for m in maps.values())<.06:
            log('VACANT',mm(p));continue
        revised.append((p,r,s,False))
    return revised


def restage(routes,gifts,tree,side,occupied,banned,driver,allowance,footprint):
    """Push to an open staging position only with a plausible second leg."""
    options=[]
    for i,(p,d,theta,n) in enumerate(gifts):
        driver.pulse()
        if norm(p-tree)<.245 or any(norm(p-x)<.057 for x in banned):continue
        radius=size(gifts[i]); lead=np.clip(.5*d.mean()+.012,.052,.072)
        other=occupied+[(x,size(g)) for j,g in enumerate(gifts) if j!=i for x in [g[0]]]
        for u in np.arange(-90,91,15):
            v=np.deg2rad(u);direction=np.array([-side*np.cos(v),np.sin(v)])
            for travel in (.115,.177,.225):
                target=p+travel*direction
                if abs(target[1])+radius>.245 or side*target[0]<.16 or not .290<norm(target-tree)<min(.46,norm(p-tree)+.035):continue
                if min(norm(target-x) for x in banned+[p])<.080:continue
                heading=np.deg2rad(theta);c=abs(direction@[np.cos(heading),np.sin(heading)])
                extent=.5*(c*d[0]+np.sqrt(max(0,1-c*c))*d[1])
                curve1=curve(p,target,side,lead,0,extent+.028-lead)
                finger,dirs=curve1(10);payload=np.linspace(p,target,10)
                if np.any(np.abs(finger)>[.601,.222]) or norm(finger-tree,axis=1).min()<.245:continue
                if any(min(norm(payload-x,axis=1).min()-radius,norm(finger-x,axis=1).min()-.037)<r-.002 for x,r in other):continue
                driver.pulse()
                second=next((x for x in proposals([(target,d,theta,n)],tree,side,other,[],allowance,True) if sector(footprint,x[3],tree)),None)
                if second:options.append((travel+abs(u)*.0004,p,target,radius,curve1))
    for _,p,t,r,gen in sorted(options,key=lambda x:x[0])[:16]:
        driver.pulse();pair=next(seek(routes,gen,side,tree),None)
        if pair:
            q=guarded(routes,wrap(routes,pair[1],side,tree))
            if q is not None:return q,p,t,r


def fixed_axis(o):
    views={k:v for k,v in o['frames'].items() if k in ('left','right')}
    if len(views)!=2:return None
    if any(v.get('capture') is None or not 0<=o['time']-v['capture']<.35 for v in views.values()):return None
    return treetop(dict(o,frames=views))


def push(driver,routes,q,obs,tree,watch):
    # Compare like with like (fixed stereo, not wrist vs stationary rays).
    # Reuse a checked reverse path on significant displacement. Only measure
    # after q has settled and fresh exposures exist for both fixed cameras.
    start=fixed_axis(obs)
    if watch and start is None:
        start=fixed_axis(driver.fresh())
        if start is None:raise Stop('no stereo to monitor contact')
    if not watch:
        driver.move(q[1:]);return True
    points=(INV @ fk(q,0)['tcp'])[:,:3,3]
    dist=norm(points[:,:2]-tree,axis=1)
    last=int(dist.argmin())
    for i,ang in enumerate(q[1:],1):
        driver.move([ang])
        if i>=last or points[i,2]>.084 or dist[i]>.319:continue
        cur=fixed_axis(driver.fresh())
        if not cur or norm(cur.xy-start.xy)>.017:
            other=fixed_axis(driver.fresh())
            if not other or norm(other.xy-start.xy)>.017:
                log('EARLY RETREAT',i,mm(other.xy-start.xy) if other else None)
                retreat=guarded(routes,q[:i+1][::-1])
                if retreat is None or routes.fail(retreat):raise Stop('retreat not clear')
                driver.move(retreat[1:]);return False
    return True


def pile(driver,proposal):
    top,base,((down,carry,up),opening,closed,w)=proposal
    log('PAIR',mm(top[1]),mm(base[1]),mm([top[4],base[4]]))
    driver.jaw(opening)
    driver.move(down[1:]); driver.gap=closed
    widths=[]
    for _ in range(18):
        width=driver.tick()['gripper_width']
        if width is None:raise Stop('missing jaw feedback')
        widths.append(width)
        if len(widths)>=6 and np.ptp(widths[-4:])<.001:break
    log('PINCH',mm(widths))
    if np.ptp(widths[-4:])>.0015 or not closed+.004<widths[-1]<w+.005:
        driver.jaw(opening);driver.move(down[-2::-1]);driver.jaw(WIDTH)
        log('EMPTY');return
    driver.holding=widths[-1];driver.move(carry[1:]);driver.jaw(opening)
    driver.move(up[1:]);driver.jaw(WIDTH)
    post=driver.fresh();cam=tier.View(post,'wrist');orig=np.linalg.inv(cam.P)[:3,3]
    h=base[4]+top[4];guess=orig[:2]+(base[1]-orig[:2])*(orig[2]-.043)/(orig[2]-h)
    hit=tier.height(post,guess)
    log('TIER',mm(hit[1]) if hit else None, 'expected',mm(h), 'conf',round(hit[2],2) if hit else None)
    if hit and abs(hit[1]-h)<.009 and hit[2]>.85 and hit[3]>.10:return base,h


def tier_present(o,stack):
    base,h=stack
    cam=tier.View(o,'wrist');orig=np.linalg.inv(cam.P)[:3,3]
    guess=orig[:2]+(base[1]-orig[:2])*(orig[2]-.043)/(orig[2]-h)
    hit=tier.height(o,guess)
    return hit and abs(hit[1]-h)<.009 and hit[2]>.85 and hit[3]>.10


def play(driver,routes):
    driver.move([Q0])
    o,a=observe(driver)
    if not a or a.error>.019:
        q,ok=ik([0,.20,.68],tool([0,1]))
        if not ok[0]:raise Stop('inspection IK')
        relocate(driver,routes,q,a)
        o,a=observe(driver)
    if not a or a.error>.020:raise Stop('no reliable stereo after changed view')
    base={s:side_map(o,s) for s in (-1,1)}
    driver.pulse()
    tracks,tried=[],[]
    pile_tried=False; pile_base=None
    acted=0
    staged=[];contacts={-1:0,1:0}
    for visit,side in enumerate((-1,1,-1,1,-1,1)):
        if driver.o['time']>390:break
        if visit%2==0:
            if visit>=4 and acted==before_round:break
            before_round=acted
        recovery=visit>=2
        log('VISIT',visit,side,acted)
        path=[routes.look[side]] if not visit else [Q0,routes.look[side]]
        relocate(driver,routes,path,a)
        o,a=observe(driver)
        misses=0
        for _ in range(9):
            if not a or a.error>.020:
                relocate(driver,routes,[Q0],a)
                _,alternate=observe(driver)
                if not alternate:raise Stop('no axis at second view')
                relocate(driver,routes,[routes.look[side]],alternate)
                o,a=observe(driver)
                if not a or a.error>.020:
                    a=alternate
                    break
            if driver.o['time']>391:raise Stop('reserve')
            gifts=look(o,a.xy,side,recovery)
            if not pile_tried and not recovery and not contacts[side] and not misses and driver.o["time"]<350 and len(gifts)>1:
                prop=tier.stackplan(o,gifts,driver,routes,side,a.xy)
                driver.pulse()
                if prop:
                    pile_tried=True
                    prev,check=observe(driver)
                    if (check and check.error<.020 and norm(check.xy-a.xy)<.018
                        and not disturbed(o,prev,prop[0][1],prop[1][1])):
                        pile_base=pile(driver,prop)
                        o,a=observe(driver);continue
            if pile_base is not None and side*pile_base[0][1][0]>0:
                if not tier_present(o,pile_base):
                    log('STACK NOT CONFIRMED');pile_base=None
                    break
                _,point,w,lg,h,minor=pile_base[0]
                gifts=[x for x in gifts if norm(x[0]-point)>.10]
                gifts.append((point,np.array([w,lg]),np.degrees(np.arctan2(minor[1],minor[0])),int(w*lg*.96/GRID**2)))
            log('SCAN',side,[(mm(p),mm(d)) for p,d,*_ in gifts])
            if recovery:
                tracks=verify_slots(base,o,tracks)
                driver.pulse()
            occupied=[(p,(r if known else r+.013) if recovery else r+(.002 if known else .013))
                      for p,r,_,known in tracks]
            # A failed source may be retried once on a later visit, but not
            # repeatedly until timeout. Keep that visit's local exclusions.
            banned=[x for k,x in tried if k==visit or sum(norm(y-x)<.050 for _,y in tried)>1]
            stage=False
            driver.pulse()
            footprint=None
            if contacts[side]>=2 or (contacts[side] and recovery):
                now=side_map(o,side)
                if now is not None and base[side] is not None:
                    footprint=changes(base[side],now)
            plan=choose(routes,gifts,a.xy,side,occupied,banned,driver,a.error,recovery,footprint)
            if not plan and recovery and gifts and len(staged)<3:
                plan=restage(routes,gifts,a.xy,side,occupied,banned+staged,driver,a.error,footprint)
                stage=plan is not None
            driver.pulse()
            if not plan:
                # One re-exposure before giving up on a side; reject flicker.
                if not misses:
                    o,a=observe(driver)
                    misses+=1
                    continue
                log('NO PATH',side)
                break
            q,p,goal,radius=plan
            if driver.o['time']+times(q)[-1]+8>417:raise Stop('time reserve')
            previous,check=observe(driver)
            if (not check or check.error>.020 or norm(check.xy-a.xy)>np.hypot(a.error,check.error)
                    or disturbed(o,previous,p,goal)):
                log('RESCAN')
                misses+=1
                if misses>2:raise Stop('unstable scene')
                o,a=previous,check
                continue
            # Planning and verification can span several camera periods. Hold
            # the previous target and confirm the actual jaw and arm once more.
            driver.tick()
            if not driver.reached():
                raise Stop('lost starting pose')
            misses=0
            is_stack=pile_base is not None and norm(p-pile_base[0][1])<.060
            if is_stack:
                log('MOVE PILE',mm(p),mm(goal));pile_base=None
            completed=push(driver,routes,q,previous,check.xy,is_stack or contacts[side]>0 or recovery)
            contacts[side]+=1
            o,new=observe(driver)
            if not new or new.error>.020:
                relocate(driver,routes,[Q0],check)
                _,new=observe(driver)
                if not new or new.error>.020:raise Stop('lost axis on retreat')
                relocate(driver,routes,[routes.look[side]],new)
                o=driver.fresh()
            found,slip=recheck(previous,o,new.xy,side,gifts,p,goal)
            log('SEEN',[mm(x) for x,*_ in found]);driver.pulse()
            shift=new.xy-check.xy
            if not completed:
                log("WITHDRAWN",mm(p),mm(shift))
            elif stage:
                staged.extend([p,goal])
                log('RESTAGED',mm(p),mm(goal))
            else:
                tracks=update(base,o,tracks,new.xy,shift,goal,radius,side,previous,slip)
            driver.pulse()
            tried.append((visit,p))
            acted+=1
            a=new
            if norm(shift)>.015+np.hypot(new.error,check.error):
                log('TREE MOVED',mm(shift))
                _,confirmed=observe(driver)
                if not confirmed or norm(confirmed.xy-new.xy)>confirmed.error+new.error or norm(shift)>.055:
                    raise Stop('unstable tree')
                a=confirmed
                break
            if not completed:break


def run(env):
    routes=Routes()
    try:
        play(Driver(env),routes)
        log('DONE')
    except Stop as exc:
        log('STOP',exc)
    finally:
        routes.close()
