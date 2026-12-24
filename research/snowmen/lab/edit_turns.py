from pathlib import Path
import os
s=Path(os.environ['S'])/'work'
f=s/'plan.py';a=f.read_text()
i=a.index('        for a in [0, 90]');j=a.index('\n\ndef endpoints',i)
a=a[:i]+'''        angles = [0, 90] if p.f == "scarf" else [0] if p.f == "earmuffs" else [0, 30, -30, 60, -60, 90]
        for a in angles:
            phi = p.yaw + np.pi * 0.5 + a * DEG
            for k in (1, -1):
                for xy in sites[:1 if z else 5]:
                    # Turn the part about its vertical axis (pin and bore are circular).
                    # Match the pickup tilt so no lateral tilt is introduced at the seat.
                    for twist in ([0, 45, -45, 90, -90, 135, -135, 180] if z else [0]):
                        for tilt in [0, 12, -12, 21, -21]:
                            cost = abs(tilt) * 0.18 + (a == 90 and p.f == "scarf")
                            yield phi, tilt, phi + twist * DEG, -tilt, k, xy, cost + 0.026 * abs(twist)
        return
    # Tilt within a plane normal to the grasp line. Inversions can rest on
    # their side between two grasps. A shallower release keeps the wrist high.
    inverted = p.theta > 155
    for phi in np.arange(0, 360, 45)*DEG if inverted else [p.phi]:
        for angle in [0, 16, 27, 36, 45, 52, 60, -12]:
            if angle > p.theta - 12 or (inverted and angle < 16):
                continue
            out = np.clip(p.theta - angle - 3, 10, 61)
            for pitch in (out, 42, 27) if inverted else [out]:
                if inverted and angle + pitch < 70:
                    continue
                for i, xy in enumerate(sites):
                    az = [30, -30, 195, 210, 345, 165, 60, -90] if i < 5 else [30, -30, 195, 210, 345]
                    for b in np.array(az)*DEG:
                        if pitch > 45 and np.cos(b) * xy[0] + np.sin(b) * xy[1] < -112:
                            continue
                        cost = 0.14*i + 0.025*abs(angle-23) + 0.03*max(0,pitch-50)
                        cost += 0.4*max(0, p.theta-angle-pitch-(81 if inverted else 9))
                        for k in [-1, 1]:
                            yield phi, angle, b, pitch, k, xy, cost
''' +a[j:]
f.write_text(a)
