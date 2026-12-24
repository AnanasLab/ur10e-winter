from pathlib import Path
w=Path('work')
p=w/'vision.py';s=p.read_text();i=s.index('    d = cv.distanceTransform(');j=s.index('    candidates = []',i)
s=s[:i]+'''    def peaks(image, threshold):
        d = cv.distanceTransform((image > 0.35).astype("uint8"), cv.DIST_L2, 5)
        z = cv.GaussianBlur(d, (0, 0), 1.2) + image * 4
        iy, ix = np.where((z == cv.dilate(z, np.ones((25, 25), np.uint8))) & (z > threshold))
        return sorted(zip(iy, ix), key=lambda p: -z[p])

'''+s[j:]
s=s.replace('    for i, j in sorted(zip(iy, ix), key=lambda p: -peaks[p]):','    for i, j in peaks(b, 8.3):')
s=s.replace('    return candidates','''    # A head touching a larger neighbour can merge with its distance peak.
    # Cut out the first set of cores and check the remaining lobes separately.
    residual = b.copy()
    for c in candidates:
        residual[(x-c[0])**2 + (y-c[1])**2 < 37**2] = 0
    extra = []
    for i, j in peaks(residual, 11):
        c = pts[i, j, :2]
        if np.any(abs(c)>[642,266]) or any(np.linalg.norm(c-a)<50 for a in extra):
            continue
        if 52 < min((np.linalg.norm(c-a[:2]) for a in candidates), default=np.inf) < 85:
            extra.append(c)
    return [c[:2] for c in candidates], extra''');p.write_text(s)
p=w/'agent.py';s=p.read_text();s=s.replace('        for c in find(cams):','''        centers, extra = find(cams)
        for i, c in enumerate(centers + extra):''');s=s.replace('            # Keep the identity', '''            if i>=len(centers) and (not p or p.n<3 or p.err>2.1 or np.linalg.norm(p.xy-c)>13):
                continue
            # Keep the identity''');s=s.replace('        for b in bases:\n            for p in targets:', '''        for b in bases:
            # Keep access to neighbours: after the body is placed the full
            # column becomes a protected obstacle, even for an adjacent head.
            if not self.base and any(a is not b and np.linalg.norm(a.xy-b.xy)<92 for a in parts):
                m=self.plan(b,parts,carry)
                if m:
                    return m,None
            for p in targets:''')
i=s.index('        # A neighbour may block'); j=s.index('    async def verify',i);s=s[:i]+s[j:];p.write_text(s)
