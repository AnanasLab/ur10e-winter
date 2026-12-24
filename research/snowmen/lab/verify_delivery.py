"""Read-only inspection of the delivery. Requires Python stdlib only."""
import base64,csv,io,json,re,sys,hashlib,subprocess,tempfile
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path
from xml.etree import ElementTree as ET
from audit import read,S,OUT,sha
from timeline import chart
from release import collect
from report import build,dec

if not __debug__:raise SystemExit('Enable Python assertions')

class HTML(HTMLParser):
    def __init__(self):
        super().__init__();self.ids=set();self.tags=[];self.links=[];self.count=Counter();self.images=[]
    def handle_starttag(self,k,attrs):
        self.count[k]+=1
        assert k not in ('iframe','link','script','audio','video','embed','object')
        a=dict(attrs)
        if 'id' in a:
            assert a['id'] not in self.ids;self.ids.add(a['id'])
        if 'href' in a:
            assert a['href'].startswith('#');self.links.append(a['href'][1:])
        if 'src' in a:
            assert k=='img' and a.get('alt') and a['src'].startswith('data:image/jpeg;base64,')
            v=base64.b64decode(a['src'].split(',',1)[1],validate=True)
            assert v.startswith(b'\xff\xd8') and v.endswith(b'\xff\xd9');self.images.append(sha(v))
        if k not in ('meta','img','br','hr'):self.tags.append(k)
    def handle_endtag(self,k):
        assert self.tags and self.tags.pop()==k,k


def content(doc,md,html,chart_expected,a,partial):
    joined=HTML(); joined.feed(html); joined.close()
    assert not joined.tags and all(key in joined.ids for key in joined.links)
    assert joined.count['img']==4 and joined.count['svg']==2 and joined.count['section']==len(doc.nav)==7
    assert joined.count['table']>=6 and joined.count['td']>90
    assert html.count('data:image/jpeg;base64,')==4 and chart_expected in html
    for s in re.findall('<svg .*?</svg>',html,re.S):ET.fromstring(s)
    assert 'url(' not in html and 'src="http' not in html
    assert 'ПРОМЕЖУТОЧНЫЙ' in html if partial else 'ПРОМЕЖУТОЧНЫЙ' not in html
    md_imgs=re.findall(r'!\[[^]]*\]\(([^)]+)\)',md)
    assert len(md_imgs)==5
    assert [sha((S/p).read_bytes()) for p in md_imgs if p.endswith('.jpg')]==joined.images
    assert a['sha256'] in html and a['sha256'] in md
    assert md.count('```bash')==2
    for code in re.findall('```bash\n(.*?)\n```',md,re.S):
        subprocess.run(['bash','-n'],input=code,text=True,check=True)
    for r in a['results']:
        assert ('| {seed} | {score}/{maximum} |'.format(**r)) in md and dec(r['score_time_s']) in md
        assert f"№ {r['seed']}" in chart_expected
    print('Проверено: HTML без внешних ресурсов, 4 JPG, 2 SVG, навигация, таблицы и синтаксис команд.')


def csv_of(name):
    with (OUT/name).open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))


def verify(partial):
    a=read(partial); rows=a['results'];n=len(rows); assert n
    moves,rels=collect(a);graphic=chart(rows)
    total=lambda k:sum(r[k] for r in rows)
    for d in rows:
        assert not d['status'].startswith('error')
        assert abs(sum(d[k] for k in ('arm_s','gripper_s','between_s'))-d['stop_s'])<.002
        assert len(d['timeline'])==d['commands']
        assert d['score']==len([i for i in d['intervals'] if i[3]])
        for k,t,b,keep in d['intervals']:
            if keep:
                assert d['completed_s'][k]==t and b==d['stop_s']+2
        for m in moves:
            if m['seed']!=d['seed']: continue
            assert m['start_s']<=m['close_s']<=m['open_start_s']<=m['open_end_s']<=m['retreated_s']<=d['stop_s']
        for c in rels:
            if c['seed']!=d['seed']: continue
            assert c['joined_s']==d['completed_s'][c['base']]
            assert c['continued_after_retreat_s']>=2.0
            assert c['continued_after_open_s']>=c['continued_after_retreat_s']
    if not partial:
        assert len(rows)==len(a['preselected'])==5
        assert json.loads((OUT/'audit.json').read_text())==a and graphic==(OUT/'timeline.svg').read_text()
        for name,expected in [('release.csv',rels),('actions.csv',moves)]:
            assert csv_of(name)==[{k:str(v) for k,v in x.items()} for x in expected]
        scores=csv_of('results.csv'); assert len(scores)==n
        for c,r in zip(scores,rows):
            for k,v in c.items():
                assert v==(a['sha256'] if k=='sha256' else json.dumps(r[k]) if k in ('reasons','completed_s') else str(r[k]))
        assert a['sha256'] in (S/'README.md').read_text()
    doc=build(partial)
    with tempfile.TemporaryDirectory(dir=S/'runs') as tmp:
        path=Path(tmp)/'expected';doc.save(path)
        for ext in ('.md','.html'):
            assert path.with_suffix(ext).read_bytes()==(S/('runs/preview' if partial else 'REPORT')).with_suffix(ext).read_bytes()
        content(doc,path.with_suffix('.md').read_text(),path.with_suffix('.html').read_text(),graphic,a,partial)
    s=f"{total('score')}/{total('maximum')}";full=sum(r['score']==r['maximum'] for r in rows)
    print('ZIP',a['sha256']);print('Проверено:',n,'сцен,',s,'фигур,',full,'полных сцен,',total('commands'),'команд,',len(rels),'подтверждений после отвода.')
    if len(rels)<total('score'):print('Для некоторых фигур нет однозначной привязки к циклу.')
    if not partial:print('Сырые ответы судьи, CSV и отчёты согласованы. Контрольные суммы проверены.')

if __name__=='__main__':verify('--partial' in sys.argv)
