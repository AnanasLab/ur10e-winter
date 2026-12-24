from pathlib import Path
T=Path(__file__).resolve().parents[1]
v=T/'archive/blend';d=T/'archive/v8';d.mkdir(exist_ok=True)
s=(v/'vision.py').read_text().replace('white/white.mean()', 'white/max(white.mean(),1)').replace('    white_spread = np.ptp(a/neutral,axis=2)','    white_spread = np.ptp(a/np.maximum(neutral,.4),axis=2)')
(d/'vision.py').write_text(s)
m=(v/'motion.py').read_text();(d/'motion.py').write_text(m)
s=(v/'agent.py').read_text(); a=s.index('def proposals');b=s.index('    if not groups:')
s=s[:a]+'''def proposals(gifts, tree, side, occupied, tried):
    # Sample endpoints on a half-ring; use curvature to vary the final bearing.
    deg, turn = np.mgrid[-55:97:7, -40:42:20].reshape(2, -1)
    rad = np.deg2rad(deg)
    unit = np.column_stack((side*np.cos(rad), np.sin(rad)))
    goal = tree + (RADIUS-.018)*unit
    for i, item in enumerate(gifts):
        p, sz, theta, area = item
        dist = norm(p-tree)
        if dist < .207 or not .041 <= sz.min() <= .15: continue
        if any(norm(p-q) < .057 for q in tried): continue
        if any(norm(p-q) < .063 for q,r in occupied): continue
        # Support distance of the back face plus pad overhang. A low fill
        # ratio indicates a recessed edge (star, heart, etc.).
        fill = area*4.e-6/sz.prod()
        radius = size(item)
        lead = np.clip(.5*sz.mean()+.013, .051, .073)
        lead += .016*np.clip((fill-.8)*2, -.55, .23)
        if sz.max() > .148: lead = np.clip(.5*sz.min()+.024, .058, .071)
        path = curve(p, goal[:,None,:], side, lead, turn[:,None,None])
        xy, d = path(13)
        d0, d1 = d[:,0], d[:,-1]
        h = np.deg2rad(theta)
        c = abs(d0 @ [np.cos(h),np.sin(h)])
        s = np.sqrt(np.maximum(0,1-c*c))
        ext = .5*(c*sz[0]+s*sz[1])
        ext = np.clip(ext-.030*max(0,.95-fill), lead-.018, .112)
        free = ([.634,.254]-.031*abs(d0[:,::-1])+np.sign(d0)*p)/np.maximum(abs(d0),1e-6)
        start = np.minimum(free.min(1), ext+.027)
        obj = xy + lead*d
        back = np.maximum(0,1-4*np.linspace(0,1,13))[:,None]
        xy -= (start-lead)[:,None,None]*back*d
        approach = -(unit*d1).sum(1)
        valid = (norm(xy[:,-1]-tree,axis=1)>.173) & (start>ext+.014) & (approach>.31)
        gap = np.full(len(goal),.06)
        for q,r in occupied:
            space = np.minimum(norm(obj-q,axis=2).min(1)-radius, norm(xy-q,axis=2).min(1)-.036)-r
            gap = np.minimum(gap,space)
        valid &= gap > -.001
        # Prefer broad contact and avoid loading the base through a neighbour.
        edge = np.minimum(c,s) * np.clip((fill-.75)/.15,0,1)
        cost = (.27*dist + .37*(1-approach) + .004*abs(turn) + .006*np.maximum(0,deg-62)
                + .32*max(0,sz.max()/sz.min()-1.53) + 4*np.maximum(0,.021-gap)
                + .10*max(0,.77-fill) + np.maximum(0,ext+.026-start)*3 + .32*edge)
        for j in np.flatnonzero(valid):
            gen = curve(p,goal[j],side,lead,turn[j],start[j]-lead)
            yield i, cost[j], p, goal[j], radius, gen, deg[j], turn[j]


def choose(routes, gifts, tree, side, occupied, tried):
    groups = list(proposals(gifts, tree, side, occupied, tried))
'''+s[b:]
s=s.replace('            dist = norm(x-tree)','''            # Partial silhouettes are biased near the boughs. Fuse the
            # measurement with the motion prior rather than snapping to it.
            if last:
                x = .55*x + .45*guess - [0,.003]
            else:
                x = .65*x + .35*guess
            dist = norm(x-tree)''')
s=s.replace('[(p,r) for p,r,*_ in tracks]','[(p,r + (.002 if known else .013)) for p,r,_,known in tracks]')
s=s.replace('if not groups:return','if not groups or len(gifts)>8: return')
s=s.replace('            a,b=path(2)[0]','            a,b=path(2)[0]')
(d/'agent.py').write_text(s)
