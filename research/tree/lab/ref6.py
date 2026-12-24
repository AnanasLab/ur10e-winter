from mkv6 import v6
p=v6/'agent.py';s=p.read_text();s=s.replace('side_map, changes, locate, follow','side_map, changes, locate')
s=s.replace("if (min(f['capture'] for f in o['frames'].values())>stamp and", "if (o['q_image'] is not None and all(max(stamp,o['time']-.35) < f['capture'] <= o['time'] for f in o['frames'].values()) and")
s=s.replace("if max(abs(now['q']-q[0]))>.002 or now['motion_blocked']:return", "if max(abs(now['q']-q[0]))>.002 or now['motion_blocked'] or max(abs(now['dq']))>.002:return")
s=s[:s.index('    before = {s:')]+'''    now = {s:side_map(obs,s) for s in (-1,1)}
    maps = {s:changes(base[s],now[s]) for s in now}
    delta = changes(side_map(previous,side),now[side])
    revised = []
    for i,(p,r,s) in enumerate(tracks + [(goal,radius,side)]):
        last = i==len(tracks)
        guess = p if last else p+shift*.5
        mask = .75*maps[s]+.25*delta if last else maps[s]
        x = locate(mask,guess,r,revised,.036 if last else .031)
        if x is None:
            print('UNKNOWN',i,mm(guess),flush=True)
            if last:
                d = (goal-source)/norm(goal-source)
                if any(norm(a-source-d*np.clip((a-source)@d,0,norm(goal-source)))<.10 and
                       norm(a-tree)>.216 for a,*_ in found):continue
            x = guess
        else:
            dist = norm(x-tree)
            label = 'EDGE' if abs(dist-RADIUS)<.024 else ('IN' if dist<RADIUS else 'OUT')
            print('TRACK',i,mm(x),mm(dist),label,'change',mm(x-p),flush=True)
        revised.append((x,r,s))
    return revised


'''+s[s.index('async def play('):];p.write_text(s)
p=v6/'vision.py';s=p.read_text().split('def follow(')[0].rstrip()+'\n';s=s.replace('radius, obstacles):','radius, obstacles, scale):').replace('    m = mask[sl].copy()', '    m = mask[sl]').replace('.16*d2/.064','.17*d2/scale').replace('d2[idx]<.126**2:return grid[idx],score[idx]','d2[idx]<.048**2:return grid[idx]')
p.write_text(s)
