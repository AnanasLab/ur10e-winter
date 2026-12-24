"""Keep every evaluation separate. Previous archives have their own digest and folder."""
from pathlib import Path
D=Path('dev')
P=D/'series_ids.py'
P.write_text('''from pathlib import Path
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
''')

def block(f,a,b,txt):
 p=D/f;s=p.read_text();i=s.index(a);j=s.index(b,i);s=s[:i]+txt+s[j:];p.write_text(s)
def replace(f,a,b):
 p=D/f;s=p.read_text();assert s.count(a)==1,(f,a);s=s.replace(a,b);p.write_text(s)
block('evaluation.py',"    base=series=='early'",'    episodes=[];', '''    from series_ids import sets
    prefix,_,dst,source,fname=sets[series]
    sha=audit.verify(fname,source)
    dst.mkdir(exist_ok=True,parents=True)
''')
block('evaluation.py',"    assert series in ('early'",'    combine(series,seeds', '''    from series_ids import sets
    seeds=[int(x) for x in sys.argv[2:]] or sets[series].seeds
''')
block('assemble.py',"def rows(name,base=False):",'def n(x', '''from series_ids import sets

def rows(name,base=False):
 series='release' if base is False else 'early' if base is True else base
 return list(csv.DictReader((sets[series].path/(name+'.csv')).open()))

''')
block('assemble.py',"    prefix='final' if base",'    assert [int(r[', '''    series='release' if base is False else 'early' if base is True else base
    prefix,seeds,_,source,archive=sets[series]
    sha=audit.verify(archive,source)
''')
replace('assemble.py',"base=len(sys.argv)>1 and sys.argv[1]=='early';data=checked(base)","base=sys.argv[1] if len(sys.argv)>1 else 'release';data=checked(base)")
replace('timeline.py',"    src=HERE/('base' if prefix=='final' else '.')",'    from series_ids import by_prefix\n    src=by_prefix[prefix].path')
replace('timeline.py',"sys.argv[1] if len(sys.argv)>1 else 'trial'","sys.argv[1] if len(sys.argv)>1 else 'proof'")
replace('sway.py',"np.array([(INV@q['pose'])[:3,3] for q in step['objects'].values() if q and False]) if False else ","")
replace('audit.py',"    else:collect(range(630,635))","    else:print('Use ./py dev/evaluation.py release to rebuild the report from all official episodes.')")
replace('carries.py',"    else:collect(range(630,635),True,'trial')","    else:collect(range(760,765),False,'proof')")
replace('margins.py',"        write(Path('report/base' if prefix=='final' else 'report')/'margins.csv',logs)","        from series_ids import by_prefix\n        dst=by_prefix[prefix].path; dst.mkdir(exist_ok=True)\n        write(dst/'margins.csv',logs)")
replace('port_check.py'," for x in sys.argv[1:]: describe(f'runs/trial-{x}')"," for x in sys.argv[2:]: describe(f'runs/{sys.argv[1]}-{x}')")
replace('check_diags.py',"['spruce','sync','retest']","['spruce','sync','retest']+(['strict'] if Path('logs/strict.log').exists() else [])")
for fn in ['check_diags','series_ids','evaluation','assemble','timeline','audit','carries','sway','margins','port_check']:
 p=D/(fn+'.py');compile(p.read_text(),str(p),'exec')
