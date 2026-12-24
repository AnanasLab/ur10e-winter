from pathlib import Path
f=Path('code/hang.py');s=f.read_text()
s=s.replace('def station(p,others,plan):','def stations(p,others,plan):').replace('    pts=[np.array([x,y,rad]) for x in np.linspace(.286,.501,13)]','''    pts=[np.array([x,y,rad]) for x in np.linspace(.24,.54,17)]''').replace('    return max(pts,key=quality)','''    # Reserve room for the open pads during the second approach too.
    v=min(.14,rad*2+.047)
    for q in sorted(pts,key=quality,reverse=True):
        if clearance(q,others,direction(AZ))<.035:continue
        if finger_space(q,others,direction(AZ),v,.078):yield q''')
s=s.replace('else: opts=[(a,b) for b in (73,77,69,81)]','''else:
        # Allow a small off-axis pinch, measured and compensated in hand.
        opts=[(a+da,b) for da in (0,-.135,.135) for b in (73,77,69,81)]''')
f.write_text(s)
f=Path('code/agent.py');s=f.read_text().replace('clearance,station,grab','clearance,stations,grab')
s=s.replace('                if r>.66:snaps.append([p])','                snaps.append([p] if r>.66 else [])')
s=s.replace('        if site is None:self.hints=hints','''        if site is None:self.hints=hints
        elif sum(bool(x) for x in snaps)*2<len(snaps) or not any(snaps[-2:]):return []''')
s=s.replace('            if len(ps)<(4 if site is None else 3):continue','            if len(ps)<4:continue')
s=s.replace('                put=station(p,near,plan)\n                if clearance(put,near,direction(AZ))<.025:continue\n                yield rest,.075\n                h=drop(put,w,plan)\n                if h is None:continue','''                for put in list(stations(p,near,plan))[:3]:
                    yield rest,.075
                    h=drop(put,w,plan)
                    if h is None:continue
                    yield rest,.075
                    if grab(rest,put,AZ,.013,others=others):break
                else:continue''')
s=s.replace('                self.failed.append(put)\n                return','                return')
s=s.replace('            for p,s,a in sorted(tracks,key=lambda t:t[0][2]+t[1]):\n                if any(np.linalg.norm(p-b)<.047 for b in self.failed):continue','''            def failures(p):
                return sum(np.linalg.norm(p-b)<.047 for b in self.failed)
            for p,s,a in sorted(tracks,key=lambda t:t[0][2]+t[1]+failures(t[0])):
                if failures(p)>=(1 if direct else 2):continue''')
f.write_text(s)
