from pathlib import Path
f=Path('code/agent.py');s=f.read_text()
s=s.replace('from hang import clearance,stations,grab,contact,cap,AZ,INSPECT,drop,EAST,NORTH','from hang import clearance,stations,grab,contact,cap,AZ,INSPECT,drop,EAST,NORTH,correct')
s=s.replace('            if i==0 and bridge and abs(q[5]-bridge[-1][5])>1.55:', '''            if i==0 and bridge and abs(q[5]-bridge[-1][5])>1.1:''')
s=s.replace('            yield from self.go(q,0 if i<6 else w+.025,i<6)','''            yield from self.go(q,0 if i<6 else w+.025,i<6)
            if i==1 and self.side is not None:
                views=yield from self.fresh(hold=0)
                now=in_hand(views,fk(self.o['q'])[0][0],g,eye)
                if now is not None:
                    print('drift mm',np.round(1000*(now-eye),1).tolist(),flush=True)
                    yield q,0
                    correct(path,eye-now,w,bridge[-1])''')
f.write_text(s)
f=Path('code/hang.py');s=f.read_text()+'''

def correct(path,delta,w,back):
    # The hand stays parallel through approach and release. Transition
    # to the new estimate while still clear of the branch.
    if not .0025<np.linalg.norm(delta)<.026:return
    T=fk(path[2:-1])[0]
    Q=ik(T[:,:,3]+T[:,:,:3]@delta,T[:,:,:3])
    v=w+.025
    updated=[*path[:2],*Q,path[-1],back]
    if safe(updated,[w]*6+[v]*6):path[2:-1]=Q
'''
f.write_text(s)
f=Path('dev/full.py');s=f.read_text();i=s.index('        e.capture_enabled=')
s=s[:i]+'''        if phase in ('dock0','dock1','dock2','dock3'):
            from sorbonne_control.scoring import active_pairs
            contacts=[pair for pair in active_pairs(e.scene.truth) if k in pair and not any('pad' in c for c in pair)]
            if contacts:print('object contact',phase,contacts[:6],flush=True)
'''+s[i:];Path('dev/watch.py').write_text(s)
