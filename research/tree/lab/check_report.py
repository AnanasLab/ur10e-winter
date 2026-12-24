"""Cross-check reports and raw evidence without starting any simulator or policy."""
from base64 import b64decode
from collections import Counter
from html.parser import HTMLParser
from io import BytesIO
from pathlib import Path
import ast, csv, hashlib, json, re, sys, zipfile
from PIL import Image

root = Path(__file__).resolve().parents[1]

def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()

def data(file):
    return json.loads(file.read_bytes())

def fmt(value, n=2):
    return f'{value:.{n}f}'.replace('.', ',')

class Read(HTMLParser):
    def __init__(self):
        super().__init__()
        self.stack, self.ids, self.nav, self.images, self.tables, self.score = [], [], [], [], [], []

    def handle_starttag(self, name, attrs):
        attr = dict(attrs)
        assert name not in {'link','script','iframe','video','audio','embed','object','form','base'}
        assert not any(k.startswith('on') or k=='srcset' for k in attr)
        if 'id' in attr:
            self.ids.append(attr['id'])
        if 'href' in attr:
            assert name == 'a' and attr['href'].startswith('#')
            self.nav.append(attr['href'][1:])
        if 'src' in attr:
            assert name=='img' and attr['alt']
            media,payload=attr['src'].split(',',1)
            b = b64decode(payload,validate=True)
            with Image.open(BytesIO(b)) as img:
                assert img.width>=500 and img.height>=200 and media=='data:image/'+img.format.lower()+';base64'
                img.verify()
            self.images.append(b)
        if name=='table':self.tables.append([])
        if name=='tr':self.tables[-1].append([])
        if name in {'td','th'}:self.tables[-1][-1].append('')
        if name not in {'img','meta','hr','br'}:self.stack.append(name)

    def handle_data(self,s):
        if not self.stack:return
        if self.stack[-1]=='style':assert not re.search(r'url\s*\(|@import',s,re.I)
        if self.stack[-1]=='b' and 'header' in self.stack:self.score.append(s)
        if 'td' in self.stack or 'th' in self.stack:self.tables[-1][-1][-1]+=s

    def handle_endtag(self,name):
        assert self.stack.pop()==name


def check(preview=False):
    name = 'lab/preview' if preview else 'REPORT'
    md = (root/(name+'.md')).read_text()
    page = (root/(name+'.html')).read_text()
    parser=Read(); parser.feed(page); parser.close()
    assert not parser.stack and len(parser.ids)==len(set(parser.ids))==6 and parser.nav==parser.ids
    pictures=re.findall(r'^!\[[^\]]+\]\((evidence/[^)]+)\)',md,re.M)
    assert len(pictures)==len(set(pictures))==len(parser.images)==5
    assert parser.images==[(root/x).read_bytes() for x in pictures]
    lines=[[x.strip() for x in row[1:-1].split('|')] for row in md.splitlines() if row.startswith('| ') and not row.startswith('| ---')]
    assert lines==[row for tab in parser.tables for row in tab] and len(parser.tables)==5
    print('Offline HTML: valid nesting, 6 local anchors, 5 embedded images match files; all 5 tables match Markdown.')
    zpath=root/'FirLane.zip'; digest=sha(zpath)
    assert digest in md and digest in page
    with zipfile.ZipFile(zpath) as z:
        names=sorted(z.namelist()); manifest=json.loads(z.read('winter.json'))
        assert not z.testzip() and names==['agent.py','motion.py','vision.py','winter.json']
        assert manifest['weights']==[] and manifest['task']=='tree' and manifest['cameras']==['wrist','left','right']
        modules=set()
        for file in names[:-1]:
            raw=z.read(file)
            assert raw==(root/'proj'/file).read_bytes()
            assert hashlib.sha256(raw).hexdigest()==manifest['files'][file]
            for i in ast.walk(ast.parse(raw)):
                if isinstance(i,ast.ImportFrom):modules.add(i.module)
                if isinstance(i,ast.Import):modules.update(a.name for a in i.names)
        assert modules==set('vision motion numpy numpy.linalg cv2 sorbonne.model sorbonne.envelope sorbonne_control.control'.split())
    print('Archive: CRC, manifest, three source hashes and imports verified.')
    seeds=[int(k)for k in (root/'holdout.txt').read_text().split()]
    official=[]; ids=[]
    for seed in seeds:
        f=root/f'runs/final_{seed}'
        if preview and not (f/'summary.json').exists():break
        r=data(f/'0/result.json');summary=data(f/'summary.json')
        assert seed==r['seed'] and summary['sha256']==digest and summary['backend']=='isaac' and summary['ranked'] is False
        assert all(r[k]==v for k,v in summary['episodes'][0].items())
        assert len(r['counted'])==r['score']==sum(not why for why in r['reasons'].values())
        assert r['maximum']==7 and set(r['reasons'])=={f'gift{i}'for i in range(1,8)}
        good=sum(c['status']=='succeeded' for c in r['commands'])
        txt=[str(seed),f"{r['score']}/7",', '.join(a[4:]for a in r['counted']) or '—',fmt(round(r['stop_tick']*.008,3)),fmt(r['max_tree_tilt_deg'])+'°',f"{good}/{len(r['commands'])}",r['status']]
        ids.extend(c['id'] for c in r['commands'])
        n=sum('ticks' in c for c in r['commands'])
        if parser.tables[0][len(official)+1][3]!='—':
            assert all(x['status']=='succeeded' for x in r['commands'])
            assert sorted(x['ticks'] for x in r['commands'] if 'ticks' in x)[:2]==[1130,1714]
            txt.insert(3,str(n-2))
        else:txt.insert(3,'—')
        official.append(txt)
    assert official==parser.tables[0][1:]
    control=[]
    for d in data(root/'evidence/diagnostics.json'):
        for i,k in enumerate(d['steps'],1):
            g=k['gift']
            control.append([str(d['seed']),f'{i} / №{g}',str(k['measured_mm'] or k['state']),fmt(k['radius_mm'],1),fmt(d['final_radius_mm'][g-1],1),'да' if g in d['counted'] else 'нет'])
    assert control==parser.tables[1][1:]
    with (root/'evidence/measurement.csv').open() as f: measurements=list(csv.DictReader(f))
    pushed=[x for x in measurements if x['role']=='pushed'];previous=[x for x in measurements if x['role']=='prior']
    assert len(pushed)==150 and len(previous)==272
    assert len({(x['seed'],x['batch'])for x in pushed})==33 and len({x['seed'] for x in pushed})==10
    assert Counter(x['status']for x in pushed)=={'TRACK':126,'RETRY':8,'UNKNOWN':16}
    assert Counter((float(x['distance_mm'])<=150,float(x['visual_distance_mm'])<=150)for x in pushed if x['status']=='TRACK')=={(True,True):98,(True,False):5,(False,True):18,(False,False):5}
    for i,tests in enumerate(([x for x in previous if float(x['actual_move_mm'])>15],[x for x in previous if float(x['actual_move_mm'])<5]),1):
        alert=sum(x['change_alert']=='True' for x in tests)
        measured=sum(x['known_before']=='True' and x['status']=='TRACK' and float(x['estimate_move_mm'])>15 for x in tests)
        assert parser.tables[2][i][1:]==[f'{v}/{len(tests)}'for v in (alert,measured)]
    with (root/'evidence/retention.csv').open()as f: radii=list(csv.DictReader(f))
    assert len(radii)==len(previous)
    for r,x in zip(radii,previous):
        assert all(r[k]==x[k] for k in ('batch','seed','snapshot','gift'))
        assert abs(float(r['after_radius_mm'])-float(x['distance_mm']))<.006
        assert r['radius_change']=='_'.join('in' if float(r[k])<=150 else 'out' for k in ('before_radius_mm','after_radius_mm'))
    for i,line in enumerate((root/'evidence/exposure.log').read_text().splitlines()[:5],1):
        hit,den,fp=line.split('det<20 ')[-1].replace(' fp ',' ').split()
        assert parser.tables[3][i][1:3]==[hit+'/'+den,fp]
    for i,item in enumerate(data(root/'evidence/calibration.json')['summary'],1):
        assert parser.tables[4][i][1:]==[str(item['detected_under20'])+'/364',*(' / '.join(fmt(v,1) for v in item[k]) for k in ['tip_p50_p95_mm','relative_p50_p95_mm']),str(item['pairs'])]
    print('Evidence: matched official rows:',len(official),'; control rows:',len(control),'; measurements:',len(measurements))
    if not preview:
        assert len(official)==8 and 'Промежуточный' not in page
        rec=data(root/'results.json');s=rec['statistics'];assert rec['sha256']==digest
        assert parser.score==[f"{s['points']} / 56",f"{fmt(s['mean'])} / 7",f"{s['falls']} / 8",fmt(s['max_tilt_deg'])+'°']
        assert [x['seed']for x in rec['episodes']]==seeds
        for x in rec['episodes']:
            for file,d in x['evidence'].items():assert sha(root/file)==d
        with (root/'results.csv').open() as f: tab=list(csv.DictReader(f))
        with (root/'evidence/commands.csv').open() as f: cmds=list(csv.DictReader(f))
        assert len(tab)==len(official) and ids==[c['id']for c in cmds]
        for row,raw in zip(tab,rec['episodes']):
            assert int(row['seed'])==raw['seed'] and int(row['score'])==raw['score']
            assert row['counted'].split()==raw['counted']
            assert all(row[k]==(' '.join(v) or 'counted')for k,v in raw['reasons'].items())
        print('CSV: verified',len(tab),'scenes and',len(cmds),'command IDs.')
        print('Final report: verified aggregate, order, and all 16 raw result hashes.')

if __name__=='__main__':check('--preview' in sys.argv)
