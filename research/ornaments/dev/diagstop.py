"""Short regression: deliberately finish after the first checked placement."""
from pathlib import Path
s=Path('dev/compare.py').read_text().replace('        if isinstance(out,dict) or grab', '''        if phase=='check':
            break
        if isinstance(out,dict) or grab''')
assert "if phase=='check':" in s
Path('dev/check_first.py').write_text(s)
