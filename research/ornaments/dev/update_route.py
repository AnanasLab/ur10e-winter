from pathlib import Path
import shutil
base=Path('dev/larch');shutil.copytree('dev/arch',base,dirs_exist_ok=True)
def change(name,a,b):
 p=base/f'{name}.py';s=p.read_text();assert s.count(a)==1,(name,a,s.count(a));p.write_text(s.replace(a,b))
change('planner','from motion import Z','from sorbonne.model import fk as transforms\nfrom motion import INV, Z')
method=Path('dev/cable_cost.py').read_text().split('def slack')[1].split('src=')[0]
change('planner','def star_plan(q0, p, a, top):', 'def cable_distance'+method+'\ndef star_plan(q0, p, a, top, cups):')
change('planner','    for i in np.argsort(score):','''    if cups:
        distance = cable_distance(q[:, 2], [p for p, _ in cups])
        score += 24 * np.maximum(0.478 - distance, 0)  # 450 mm + clearance
    for i in np.argsort(score):''')
change('agent','*pose, self.top)', '*pose, self.top, self.cups)')
change('agent','        self.phase = \'starcheck\' if star else \'check\'','''        if star:
            # The wrist cable can displace an empty cup during the pick.
            # Keep only upright hangers observed again at the original seat.
            upright = sockets(views, self.top)
            self.cups = [(p, s) for p, s in self.cups
                         if any(np.linalg.norm(p - m) < 0.006 for m, _ in upright)]
        self.phase = 'starcheck' if star else 'check' '''.rstrip())
change('hang','    for i in np.flatnonzero(valid(Q).all(1)):', '''    started = time.monotonic()
    for i in np.flatnonzero(valid(Q).all(1)):
        # Many feasible pinches have no exit past the camera plate. Split
        # continuous path checks across observations while still at home.
        if time.monotonic() - started > 0.045:
            yield q0, 0.075
            started = time.monotonic()''')
change('agent','plan = grab(rest,', 'plan = yield from grab(rest,')
change('agent','if grab(rest, put, AZ, 0.013, others=others):','if (yield from grab(rest, put, AZ, 0.013, others=others)):')
change('agent','retry = grab(rest,','retry = yield from grab(rest,')
change('hang','''    if centre[1] > 0.295 - w / 2:''','''    if centre[2] < 0.125 and centre[0] > -0.02:
        # Carry over the remaining balls. Lower before reaching the cup;
        # also clear the table on departure with both pads spread apart.
        rise = max(0, 0.131 + w / 2 - centre[2])
        route[:, 2] += rise * np.array([1.0, 0.50, 0, 0, 0, 0, 0, 0.28, 0.80, 1.0])
    if centre[1] > 0.295 - w / 2:''')
change('hang','''        if path is not None:
            return pts[i], bridge, path''','''        if path is not None and not blocked(path[-1], v, back, v):
            return pts[i], bridge, path''')
change('hang','''        if blocked(start, w, h, w) or blocked(h, v, back, v):''','''        if blocked(start, w, h, w):''')
change('hang','''    # The guard covers the hand, not the payload. Over the rear wall
    # (208 mm above table), arc the loaded approach, not the withdrawal.''','''    # Guard covers the hand, not the payload. Account for both the floor
    # and the transparent rear wall (208 mm above the table).''')
for p in base.glob('*.py'):compile(p.read_text(),str(p),'exec')
change('hang','''        if blocked(q, w, q, v) or blocked(h, v, q, v):
            continue
        if blocked(start, w, h, w):''','''        # Do not screen an imaginary straight approach: the actual arch
        # around obstacles is tested segment by segment in dock().
        if blocked(q, w, q, v):''')
change('hang','        q, h = Q[:, i]', '        q = Q[0, i]')
change('hang','''    path = [*q[:6], *q[5:]]
    if safe([q0, *path], [w] * 7 + [v] * 5):''','''    path = [*q[:6], *q[5:]]
    if np.max(abs(np.diff(q, axis=0))) < 1.6 and safe([q0, *path], [w] * 7 + [v] * 5):''')
