from pathlib import Path
import shutil
base=Path('dev/frost');shutil.copytree('dev/spruce',base,dirs_exist_ok=True)
def edit(f,a,b):
 p=base/(f+'.py');s=p.read_text();assert s.count(a)==1,(f,a,s.count(a));p.write_text(s.replace(a,b))
edit('hang','if centre[2] < 0.125 and centre[0] > -0.02:', 'if centre[2] < 0.125:')
edit('vision','''        best = max(best, df[m < 0.78].mean() - 0.47 * df[(m > 1.17) & (m < 1.6)].mean())''','''        inside = m < 0.78
        ring = 0.47 * df[(m > 1.17) & (m < 1.6)].mean()
        score = df[inside].mean() - ring
        if p[2] < 0.14:
            # On the lowest tier a fallen sphere can still cover the lower
            # half. Require the upper half too, weighting oblique views.
            up = c.project(p + r * Z) - uv
            dot = (x + off[0] - uv[0]) * up[0] + (y + off[1] - uv[1]) * up[1]
            upper = inside & (dot > 0.1 * pix * np.linalg.norm(up))
            if not upper.any():
                continue
            side = np.linalg.norm((c.o - p)[:2]) / np.linalg.norm(c.o - p)
            score = min(score, df[upper].mean() - ring) * min(1.0, side / 0.76)
        best = max(best, score)''')
for p in base.glob('*.py'):compile(p.read_text(),str(p),'exec')
