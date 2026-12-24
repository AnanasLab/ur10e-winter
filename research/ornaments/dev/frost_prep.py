from pathlib import Path
s=Path('dev/assess.py').read_text().replace('from photo import check','''import sys, os
if os.getenv('TEST_CODE'):
    sys.path.insert(0, os.environ['TEST_CODE'])
from photo import check''').replace('from magnets import in_hand','from magnets import in_hand, sockets')
s=s.replace("        plan = star_plan(obs['q'], p, a, top)","""        gen = star_plan(obs['q'], p, a, top, sockets(v, top))
        while True:
            try:
                next(gen)
            except StopIteration as e:
                plan=e.value
                break""")
Path('dev/assess_release.py').write_text(s)
