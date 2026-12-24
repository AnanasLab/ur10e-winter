"""Generate a test-only worker in a separate scratch scene.

Use SORBONNE_SCENE set to that scene with tests/pad_roll.py.
A resistive moment b*N is applied only while a ball is on the working surface.
"""
from pathlib import Path
import sys
from pad_sweep import scratch

worker = scratch(sys.argv[1])
src=worker.read_text()
s=src.replace('            self.sim.simulate(dt,', '''            # Bench only. Resist rolling, leave spin about the normal free.
            for c in self.recent_contacts:
                if c['normal_N'] <= 0 or 'working_surface' not in (c['a'],c['b']):
                    continue
                ball=c['b'] if c['a']=='working_surface' else c['a']
                if ball not in self.field.balls:
                    continue
                w=self.last[ball]['velocity'][3:]
                unit=c['normal']
                tang=w-(unit@w)*unit
                speed=np.linalg.norm(tang)
                if speed:
                    I=mass_frame(self.items[ball])[1][0]
                    torque=-min(float(__import__('os').environ['ROLL_MM'])*.001*c['normal_N']/speed,I/dt)*tang
                    self.sim.apply_torque(self.id.ToLongInt(),self.ids[ball],carb.Float3(*torque.tolist()))
            self.sim.simulate(dt,''')
s=s.replace('        self.last = states','        self.recent_contacts = contacts\n        self.last = states')
s=s.replace('            self.elapsed += dt','''            if i+1<n:
                self.api.update_transformations(False, True, True, False)
                self.state()
            self.elapsed += dt''')
worker.write_text(s)
