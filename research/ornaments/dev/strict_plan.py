"""Private candidate for verification in Isaac with stand geometry allowances."""
from pathlib import Path
import shutil
D=Path('dev/clearance');shutil.copytree('dev/fir_ready',D,dirs_exist_ok=True)
def edit(f,a,b):
 p=D/(f+'.py');s=p.read_text();assert s.count(a)==1,(f,a,s.count(a));p.write_text(s.replace(a,b))
edit('motion','check = Guard(stand_margin=0.001)','''# Use the larger geometric margins of the stand on both executors.
check = Guard(stand_margin=0.0055, self_margin=0.0075)''')
edit('planner','if safe(plan, widths) and not blocked(plan[-1], 0.067, rest, 0.067):','''if (safe(plan, widths) and not blocked(plan[-1], 0.067, rest, 0.067)
                and not blocked(u[2], 0.064, u[2], 0.0)):''')
edit('hang','def grab(q0, p, a, span, transfer=False, others=()):','''def centre_offset(w):
    # Stay away from the table even for a missed pick with fully closed
    # fingers. Small balls use the distal end of the 65 mm pads.
    return offset(w) + Z * max(0.017, 0.026 - 0.75 * (w - 0.045))


def grab(q0, p, a, span, transfer=False, others=()):''')
edit('hang','g = offset(w) + Z * 0.017','g = centre_offset(w)')
edit('hang','(offset(w) + Z * 0.017)','centre_offset(w)')
edit('hang','''        if not safe([*q, q[-1], *q[-2::-1]], [v] * 4 + [w] * 4):''','''        if blocked(q[-1], v, q[-1], 0.0):
            continue
        if not safe([*q, q[-1], *q[-2::-1]], [v] * 4 + [w] * 4):''')
for f in D.glob('*.py'):compile(f.read_text(),str(f),'exec')
