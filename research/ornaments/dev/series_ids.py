from pathlib import Path
from typing import NamedTuple

class Series(NamedTuple):
    prefix: str
    seeds: range
    path: Path
    source: Path
    archive: Path

sets={
 'early':Series('final',range(511,516),Path('report/base'),Path('dev/arch'),Path('dev/baseline1/ornaments.zip')),
 'second':Series('trial',range(630,635),Path('report/second'),Path('dev/fir_ready'),Path('dev/baseline2/ornaments.zip')),
 'release':Series('proof',range(760,765),Path('report'),Path('code'),Path('ornaments.zip')),
}
by_prefix={s.prefix:s for s in sets.values()}
