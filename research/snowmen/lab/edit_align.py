from pathlib import Path
w=Path('work')
p=w/'plan.py';s=p.read_text().replace('def options(p, sites, z, relocate):','def options(p, sites, z, relocate, preferred):').replace('        for a in angles:', '''        twists = [0]
        if z:
            # Round pin: try facing the same way, but keep the access alternatives.
            turns = (preferred-p.yaw)/DEG
            twists = [*range(-135,181,45), (turns+180)%360-180]
        for a in angles:''').replace('for twist in [0, 45, -45, 90, -90, 135, -135, 180] if z else [0]:','for twist in twists:').replace('                            yield phi, tilt, phi + twist * DEG, -tilt, k, xy, cost + 0.026 * abs(twist)','''                            if z:
                                miss = abs((twist-turns+180)%360-180)
                                cost += 0.009*abs(twist) + min(5, 0.12*max(0,miss-6))
                            yield phi, tilt, phi + twist * DEG, -tilt, k, xy, cost''').replace('floor=2.2):','floor=2.2, preferred=0.):').replace('list(options(p, sites, z, relocate))','list(options(p, sites, z, relocate, preferred))').replace('candidates = endpoints(p, sites, z, relocate, self.floor)','candidates = endpoints(p, sites, z, relocate, self.floor, base.yaw if z else 0.)')
p.write_text(s)
p=w/'agent.py';s=p.read_text().replace('                        self.base, self.body = base, seat','''                        # The buttons are the new reference for the head.
                        base.r = m.r
                        self.base, self.body = base, seat''');p.write_text(s)
