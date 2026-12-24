from pathlib import Path
p=Path('code/agent.py');s=p.read_text()
s=s.replace('            return next(self.step)','''            q, width = next(self.step)
            # Encoder feedback at the mechanical stop can exceed the SDK
            # target interval by rounding; never echo it out of range.
            return q, float(np.clip(width, 0, 0.14))''')
s=s.replace('            return grab(rest, p, a if abs(a - AZ) < 0.28 else AZ, span, others=others)','''            retry = grab(rest, p, a if abs(a - AZ) < 0.28 else AZ, span, others=others)
            if retry is not None:
                return retry''')
p.write_text(s)
p=Path('code/hang.py');s=p.read_text()
s=s.replace('    q = ik(dest + dist * u + shift * (d - u) + z * Z, R)','''    # The guard covers the hand, not the payload. Over the rear wall
    # (208 mm above table), arc the loaded approach, not the withdrawal.
    route = dest + dist * u + shift * (d - u) + z * Z
    centre = route[0] + R @ (offset(w) + Z * 0.017)
    if centre[1] > 0.295 - w / 2:
        rise = max(0, 0.208 + w / 2 + 0.043 - centre[2])
        route[:2, 2] += rise * np.array([1.0, 0.45])
    q = ik(route, R)''')
p.write_text(s)
