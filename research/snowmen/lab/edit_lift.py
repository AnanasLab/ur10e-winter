from pathlib import Path
w=Path('work')
p=w/'plan.py'; s=p.read_text().replace('def clear(q, wx, parts, built):','def clear(q, wx, parts, built, pickup=None):')
s=s.replace('    for c, h, d in [(a.xy, 69, RAD[a.f] + 3) for a in parts] + [(a, 151, 43) for a in built]:\n        low = pts[pts[:, 2] < h + radius, :2] - c\n        if len(low) and np.any((low * low).sum(1) < (radius[pts[:, 2] < h + radius] + d) ** 2):', '''    # Adjacent loose parts can already touch. In a vertical lift the payload
    # starts inside its own footprint; only pads/housings sweep it. Never
    # exempt fingers, other segments of the transfer, or protected stacks.
    loose = [(a.xy, 69, RAD[a.f] + 3) for a in parts]
    for c, h, d in loose + [(a, 151, 43) for a in built]:
        mask = pts[:, 2] < h + radius
        if h == 69 and pickup is not None and np.linalg.norm(c - pickup) < 82:
            in_place = (np.linalg.norm(ctr[:, :2] - pickup, axis=1) < 6) & (v[:, 2] < -0.99)
            mask[::len(radii)] &= ~in_place
        low = pts[mask, :2] - c
        if len(low) and np.any((low * low).sum(1) < (radius[mask] + d) ** 2):''').replace('clear(q, w + 19, avoid, built)', 'clear(q, w + 19, avoid, built, p.xy)').replace('clear(path, w + 19, avoid, built)', 'clear(path, w + 19, avoid, built, p.xy)')
p.write_text(s)
p=w/'agent.py';s=p.read_text().replace('    async def verify(self, cams, m, base):','''        # A neighbour may block both the side grasp and the destination.
        # Separate close pairs by moving the accessible part first.
        if not self.base:
            for b in bases:
                if any(np.linalg.norm(p.xy - b.xy) < 100 for p in targets):
                    m = self.plan(b, parts, carry)
                    if m:
                        return m, None

    async def verify(self, cams, m, base):''');p.write_text(s)
