from start6 import v6
p=v6/'vision.py';s=p.read_text();s=s.replace('def tracking(base, cur, side):','def changes(a, b):').replace('    a,b = base[side], side_map(cur,side)\n','')
s=s.replace('def locate(mask, approx, radius=.052, scale=.053):','def locate(mask, approx, radius, obstacles):').replace('    m = mask[sl]','    m = mask[sl].copy()').replace('    score = 1.8*a-b - .17*d2/scale**2','''    score = 1.8*a-b - .16*d2/.064**2
    for p,r,_ in obstacles:
        score[((grid-p)**2).sum(2)<(.81*(r+radius))**2] = 0''').replace('d2[idx]<.056**2','d2[idx]<.126**2')
s+='''


def follow(a, b, point, radius):
    # Compare the same patch between consecutive stationary observations.
    x,y = np.rint((point-XY[0,0])/GRID).astype(int)
    w = round(.75*radius/GRID)
    n = w+22
    x0,y0 = max(x-n,0), max(y-n,0)
    m = a[y-w:y+w+1,x-w:x+w+1]
    if m.size==0 or m.std()<6:return
    corr = cv.matchTemplate(b[y0:y+n+1,x0:x+n+1],m,cv.TM_CCOEFF_NORMED)
    _,score,_,(u,v) = cv.minMaxLoc(corr)
    if score>.64:return point + GRID*.94*np.array([u+x0+w-x,v+y0+w-y])
'''
p.write_text(s)
p=v6/'agent.py';s=p.read_text().replace('side_map, tracking, locate','side_map, changes, locate, follow')
s=s[:s.index('def update(')]+'''def update(base,obs,tracks,tree,shift,goal,radius,side,found,source,previous):
    before = {s:side_map(previous,s) for s in (-1,1)}
    now = {s:side_map(obs,s) for s in (-1,1)}
    revised = []
    for i,(p,r,s) in enumerate(tracks + [(goal,radius,side)]):
        if i<len(tracks):
            x = follow(before[s],now[s],p,r)
        else:
            delta = changes(before[s],now[s])
            mask = delta*.68 + changes(base[s],now[s])*.32
            seen = locate(mask,p,r,revised)
            x = seen[0] if seen is not None else None
        if x is None:
            print('UNKNOWN',i,mm(p),flush=True)
            if i==len(tracks):
                d = (goal-source)/norm(goal-source)
                if any(norm(a-source-d*np.clip((a-source)@d,0,norm(goal-source)))<.10 and
                       norm(a-tree)>.216 for a,*_ in found):continue
            x = p if i==len(tracks) else p+shift*.5
        else:
            dist = norm(x-tree)
            label = 'EDGE' if abs(dist-RADIUS)<.019 else ('IN' if dist<RADIUS else 'OUT')
            print('TRACK',i,mm(x),mm(dist),label,'change',mm(x-p),flush=True)
        revised.append((x,r,s))
    return revised


'''+s[s.index('async def play('):];s=s.replace('            q,p,goal,radius = plan','            q,p,goal,radius = plan\n            previous = o').replace('side,found,p)','side,found,p,previous)');p.write_text(s)
