from pathlib import Path
v=Path('archive/v2/vision.py').read_text();k=Path('lab/track.py').read_text()
Path('proj/vision.py').write_text(v+'\n\n'+k[k.index('def side_map'):])
p=Path('archive/v2/agent.py').read_text();s=p[:p.index('import numpy')]+'''from vision import View, treetop, mask, boxes, X, side_map, tracking, locate
'''+Path('lab/routes3.py').read_text() + '\n\n'+p[p.index('async def fresh'):p.index('async def play')]
s=s[:s.index('    speed =')]+'''    tm = times(q)
'''+s[s.index('    if now[\'time\']'):]
s+='''def update(base,obs,tracks,tree,shift,goal,radius,side,found,source):
    maps={s:tracking(base,obs,s) for s in (-1,1)}
    revised=[]
    for i,(p,r,s) in enumerate(tracks+[(goal,radius,side)]):
        last=i==len(tracks)
        guess=p if last else p+shift*.5
        seen=locate(maps[s],guess,r,.054 if last else .038)
        if seen is not None and not any(norm(seen[0]-v[0])<.060 for v in revised):
            x,confidence=seen
            label='EDGE' if abs(norm(x-tree)-RADIUS)<.016 else ('IN' if norm(x-tree)<RADIUS else 'OUT')
            print('TRACK',i,mm(x),mm(norm(x-tree)),label,'change',mm(x-p),flush=True)
            revised.append((x,r,s))
        else:
            print('UNKNOWN',i,mm(guess),flush=True)
            # Keep the unseen sector reserved unless the box is still outside.
            if last:
                d=(goal-source)/norm(goal-source)
                if any(norm(x-source-d*np.clip((x-source)@d,0,norm(goal-source)))<.09 and
                       norm(x-tree)>.216 for x,*_ in found):continue
            revised.append((guess,r,s))
    return revised


'''+p[p.index('async def play'):p.index('    occupied, tried')] + '''    base = {s:side_map(o,s) for s in (-1,1)}
    tracks, tried = [], []
    for side in (-1,1):
        q = np.vstack((o['q'],routes.look[side])) if side==-1 else np.vstack((o['q'],Q0,routes.look[side]))
        if routes.fail(q) or clear(q,tree)<.008:return
        o = await move(env,q)
        if not o:return
        gifts = look(o, tree, side)
        print('SCAN',side,mm(tree),[mm(p) for p,*_ in gifts],flush=True)
        for _ in range(7):
            plan = choose(routes,gifts,tree,side,[(p,r) for p,r,s in tracks],tried)
            if not plan:break
            q,p,goal,radius = plan
            o = await move(env,q)
            if not o:return
            new = treetop(o)
            print('OBS',round(o['time'],2),mm(new) if new is not None else 'occluded',flush=True)
            if new is None:return
            found = look(o,new,side)
            print('SEEN',[mm(x) for x,*_ in found],flush=True)
            tracks = update(base,o,tracks,new,new-tree,goal,radius,side,found,p)
            if norm(new-tree)>.034:return
            tried.append(p)
            gifts,tree = found,new


'''+p[p.index('async def run'):]
Path('proj/agent.py').write_text(s)
