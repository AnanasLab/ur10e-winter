"""Final source pass: measured tree clearance, diagnosis and names."""
from pathlib import Path
import ast,re,sys
for p in Path('proj').glob('*.py'):
    t=p.read_text();before=ast.dump(ast.parse(t))
    t=t.replace(',:',', :').replace('( not ', '(not ')
    t=t.replace('s:side_map','s: side_map').replace('s:changes','s: changes').replace('s:changed','s: changed').replace('{i:perch','{i: perch')
    t=t.replace('    elbow, w1, w2, w3 = [(INV @ arm[k + \'_link\'])[:, :3, 3] - np.r_[tree, 0.] for k in', '    elbow, w1, w2, w3 = [(INV @ arm[k + \'_link\'])[:, :3, 3] - np.r_[tree, 0.]\n                         for k in')
    t=t.replace('                candidates.append((.07*k + j*.009 + abs(s[i, 1])*.55 + abs(e[j, 1])*.72 + abs(s[i, 0] - .09)*.15 + .006*i, i, j, 1 - 2*k))', '''                candidates.append((.07*k + j*.009 + abs(s[i, 1])*.55 + abs(e[j, 1])*.72
                                   + abs(s[i, 0] - .09)*.15 + .006*i, i, j, 1 - 2*k))''')
    t=t.replace('n, l, st, _ = cv.connectedComponentsWithStats(cv.morphologyEx','n, l, st, _ = cv.connectedComponentsWithStats(\n            cv.morphologyEx')
    t=t.replace('axis=(0, 1)) for img, x in', 'axis=(0, 1))\n                for img, x in')
    t=t.replace("'order', [int(deg[k]) for k in order], flush=True)","'order',\n                  [int(deg[k]) for k in order], flush=True)")
    assert ast.dump(ast.parse(t))==before
    if p.stem=='motion':
        t=t.replace('    for t in (0., .3, .6, 1.):','    # 5 mm cable radius plus 12 mm for model error (not a collision certificate).\n    for t in (0., .3, .6, 1.):').replace('gap(wire, .010)','gap(wire, .017)')
    if p.stem=='agent':
        t=t.replace('from vision import look','from vision import GRID, look').replace('area*4.e-6','area*GRID**2')
        t=t.replace('    jaw = await env.gripper.target(WIDTH)', "    jaw = await env.gripper.target(WIDTH, deadline=o['time'] + 4.)")
        t=t.replace('    # Half-table. For every path', '    # Half-table. For every path')
        t=t.replace('    need = (at_source','    # Bit j means that parcel j must first vacate its starting position.\n    need = (at_source')
        t=t.replace('    for side in (-1, 1):','    for side in (-1, 1):')
        t=t.replace('    # A new obstacle where an earlier gift will finish, only unique slots.', '    # dest[i,j] is the gap for push j after placing i. Reuse identical slots.')
    compile(t, str(p), 'exec');p.write_text(t)
