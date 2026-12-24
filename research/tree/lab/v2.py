from pathlib import Path
m=Path('proj/motion.py');s=Path('archive/v1slow/motion.py').read_text();s=s.replace('for _ in range(22):','for _ in range(13):').replace('    leave = touch[-1]-np.r_[d*.087,0.]','    leave = touch[-1]-np.r_[d*.105,0.]')
s=s[:s.index('        candidates =')]+'''        # Sweep with the wrist initially drawn towards the centre when near a rim.
        for flip in (1,-1):
            candidates = [(pitch,tilt,flip) for pitch in (.64,.77,.54)
                          for tilt in (.12,-.22,-.41,-.60)]
            strokes = [stroke(a,b,*opt) for opt in candidates]
            lens = [len(t) for t,_ in strokes]
            q,ok = ik(np.vstack([t for t,_ in strokes]),np.vstack([r for _,r in strokes]))
            for opt, l in zip(candidates,lens):
                seg,valid = q[:l],ok[:l]
                q,ok = q[l:],ok[l:]
                if not valid[:-2].all() or abs(np.diff(seg[:-2],axis=0)).max()>1.:continue
                approach = np.vstack((self.look[side],seg[:-2]))
                if clear(approach,tree)<.006 or self.fail(approach):continue
                leave = np.vstack((seg[-3:],self.look[side]))
                if valid[-2:].all() and clear(leave,tree)>=.006 and not self.fail(leave):
                    path = np.vstack((approach,leave[1:]))
                else:
                    path = np.vstack((approach,approach[-2::-1]))
                yield opt,'',path

'''+s[s.index('    def close'):];m.write_text(s)
m=Path('proj/agent.py');s=Path('archive/v1slow/agent.py').read_text();s=s[:s.index('        u =')]+'''        fill = area*.002**2 / sz.prod()
        lead = np.clip(sz.min()*.36+.028,.045,.066)
        if fill<.69:lead -= .009
        for deg in (-31,34,-23,45,-39,24,-14,57,14,0,68):
            rad = np.deg2rad(deg)
            u = np.array([side*np.cos(rad),np.sin(rad)])
            goal = tree + (RADIUS-.017)*u
            d = (goal-p)/norm(goal-p)
            b = goal - d*lead
            a = p - d*np.clip(sz.mean()*.5+.039,.078,.109)
            if abs(a[0])>.638 or abs(a[1])>.253 or norm(b-tree)<.175:continue
            if norm(b-a)<.068:continue
            margin = .18
            for c in obstacles:
                closest = a+np.clip(d@(c-a),0,d@(goal-a))*d
                margin = min(margin,norm(closest-c))
            if margin<.103:continue
            cost = (.62*dist + .24*(1+u@d) + .002*max(0,32-abs(deg))
                    + .6*max(0,sz.max()/sz.min()-1.6)+2*max(0,.14-margin))
            yield cost,p,goal,a,b


'''+s[s.index('def choose'):];m.write_text(s)
