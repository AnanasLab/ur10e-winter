from pathlib import Path
f=Path('project/arm.py');s=Path('versions/c/arm.py').read_text()
s=s.replace('def fk(q):','def fk(q, sweep=False):').replace('    return t, np.concatenate', '''    if sweep:
        transform=np.linalg.inv(TABLE)
        joints=(np.stack(pts[2:],1)-TABLE[:3,3])@TABLE[:3,:3]*1000
        tcp=transform@t
        return tcp[:,:3,3]*1000,tcp[:,:3,:3],joints
    return t, np.concatenate''')
f.write_text(s)
f=Path('project/plan.py');s=Path('versions/c/plan.py').read_text()
s=s.replace('ik,poses,target,Guard,times','ik,poses,target,Guard,times,fk')
s=s.replace("if p.f=='hat' or p.theta>110:depth=10", "if p.f!='pompom' and (p.f=='hat' or p.theta>110):depth=10")
s=s.replace('    t,r=poses(path);ctr=', '    t,r,joints=fk(path,sweep=True);ctr=')
s=s.replace('    radius=np.tile([37,17,17,19,19,22,22,26,26,60,55,52,55,55,35,34,34],len(t))','''    # Flange does not locate the first two wrist housings: these can get
    # closer to a neighbouring tower than even the gripper at large tilts.
    radii=[37,17,17,19,19,22,22,26,26,60,55,52,55,55,35,34,34]
    for i,steps in enumerate([8,2,2]):
        for frac in np.arange(1,steps+1)/steps:
            pts.append(joints[:,i]*(1-frac)+joints[:,i+1]*frac)
            radii.append(72 if i==0 else 66)
    radius=np.tile(radii,len(t))''')
s=s.replace('        if relocate:cost+=.05*np.arccos(normal[:,2].clip(-1,1))/DEG','''        # Small support polygons: near-vertical releases are much less
        # likely to roll back into the previous pose, especially for hats.
        residual=np.arccos(normal[:,2].clip(-1,1))/DEG
        cost+=(.05 if relocate else .19 if p.f in KEYS[2:] else .08)*np.maximum(0,residual-9)''')
f.write_text(s)
f=Path('project/agent.py');s=Path('versions/c/agent.py').read_text()
s=s.replace('            parts = self.scan(cams)', '''            if self.body and not seated(check(cams, *self.body)):
                cams = await bot.fresh(.25)
                if not seated(check(cams, *self.body)):
                    print('support moved')
                    self.towers.append(self.base.xy)
                    self.base = self.body = None
            parts = self.scan(cams)''')
s=s.replace('        if self.confirmed:\n', '''                    # A part can roll at the new site after release. Avoid
                    # repeating a failed approach there with the same angle.
                    if not m.p.up:
                        self.failed.append((m.p.f, m.goal[:2]))
        if self.confirmed:
''')
f.write_text(s)
s=s.replace('                p.retry = bool(self.attempts(p))', '''                if p.up:
                    d = check(cams, p.f, p.c, p.r)
                    if d and d[1] > .73 and np.linalg.norm(d[0]) < 3.8:
                        # Upper arcs are still visible next to a shadow or specular patch.
                        p.c[:2] += d[0][:2] * (.85 if p.f in KEYS[2:] else .5)
                p.retry = bool(self.attempts(p))''')
s=s.replace('            if a and np.linalg.norm(c[:2] - a.xy) < 25:', '            if a and np.linalg.norm(c[:2] - a.xy) < 25:').replace('if not p or (p.margin < .16 and a.err < p.err + .15) or a.err < p.err - .35:', 'if not p or (not p.up and a.err < p.err + .22) or a.err < p.err - .35:')
s=s.replace("                print('stage', p)\n                if p and p.n >= 2 and p.err < 2 and p.up", """                if p and not p.up and m.p.f in KEYS[2:]:
                    # Side and top are easily confused on the round heads. Require
                    # a second, 3-D contour test before accepting the vertical fit.
                    a = fit(cams, np.r_[m.goal[:2], HEIGHT[m.p.f]], [m.p.f], upright=True)
                    if a and a.err < p.err + .35 and np.linalg.norm(a.xy - m.goal[:2]) < 16:
                        d = check(cams, a.f, a.c, a.r)
                        if d and d[1] > .82 and np.linalg.norm(d[0]) < 2.4:
                            p = a
                print('stage', p)
                if p and p.n >= 2 and p.err < 2.45 and p.up""")
s=s.replace("                    if not m.p.up:\n                        self.failed.append((m.p.f, m.goal[:2]))", """                    if not m.p.up and m.r[2,2] > .72 and p and p.theta >= m.p.theta - 8:
                        self.failed.append((m.p.f, m.goal[:2]))""")
s=s.replace("        if abs(await self.jaw(opened) - opened) > 2:","        if abs(await self.jaw(opened) - opened) > 2:")
f.write_text(s)
