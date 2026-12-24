"""Collect, cross-check and export only the offline Isaac measurements of the frozen release."""
from pathlib import Path
import hashlib, json, csv, re, statistics
from audit import S,OUT,check_zip

R=S/'runs'

def lines(tag):
    p=R/('f_'+tag+'.log');return p.read_text().splitlines()

def rows(name):
    with (OUT/name).open() as f:return list(csv.DictReader(f))

def metric():
    sha,_=check_zip(); prefix=str(R/'submission/200/project')
    assert lines('validation')[-1]=='complete' and lines('feedback')[0].endswith(sha)
    assert lines('feedback')[-1].startswith('PASS: 12')
    names='scan_cases seat_geometry recheck validate_rgb calibration check_slow'.split()
    for tag in names:
        assert lines(tag)[0].split()[1:]==[prefix+'/'+k+'.py' for k in ('arm','vision','plan','agent')]
    scan=rows('scan.csv'); assert len(scan)==183 and len({x['scene'] for x in scan})==16
    def group(attr,name):
        keys=['right','pose','reverse'];use=[r for r in scan if r[attr]==name]
        return [len(use),*[sum(int(x[k]) for x in use) for k in keys]]
    post={k:group('posture',k) for k in ('up','rest','inverted')}
    near={k:group('dist_group',k) for k in ('near','far')}
    form={k:group('form',k) for k in ('base','scarf','hat','earmuffs','pompom')}
    for g in (form,post,near):assert list(map(sum,zip(*g.values())))==[183,181,168,4]
    assert post['up']==[38,38,38,0] and near['near']==[29,27,22,1]
    photo=[]
    for mode in ('normal','dim','warm','soft'):
        v,=[x for x in lines('validate_rgb') if x.startswith(mode+' {')]
        def get(f):return int(re.search("'"+f+"': (\\d+)",v)[1])
        assert get('total')==183
        cells=[mode,get('match30'),get('form30'),get('pose4'),get('reversed')]
        m=re.search(r'(\d+) correctly upright; p50,p90,max mm \[(.*?)\]',v); assert int(m[1])==38
        photo.append([*cells,*map(float,m[2].split())])
    assert photo[0][1:5]==[183,181,168,4]
    cal=[]
    for row in lines('calibration'):
        if not row.startswith('pooled '):continue
        m=re.match(r'pooled (.*?) n (\d+) p50 p90 max \[(.*?)\] pairs (\d+) \[(.*?)\]',row)
        amp=float(m[1]);count=1 if amp==0 else 4
        local=[r for r in lines('calibration') if r.startswith('offset_mm ') and float(r.split()[1])==amp]
        assert len(local)==count and sum(int(r.split(' up ')[1].split()[0]) for r in local)==int(m[2])
        cal.append([amp,int(m[2]),38*count,*map(float,m[3].split()),int(m[4]),*map(float,m[5].split()),sum(int(r.split(' false_up ')[1].split()[0]) for r in local)])
    assert len(cal)==4 and cal[0][3:6]==photo[0][5:]
    seats=json.loads((OUT/'seats.json').read_text()); assert len(seats)==74
    assert all(x['seen']==x['pin'] and (not x['head'] or x['seen']==x['judge']) for x in seats)
    assert sum(x['pin'] for x in seats)==69 and sum(x['head'] for x in seats)==37 and sum(x['head'] and x['seen'] for x in seats)==32
    dropped=[x['last'] for x in seats if x['head'] and x['judge'] and not x['final']];assert dropped==['c/20/8']
    assert "normal {'TP': 31, 'TN': 28, 'FN': 1}" in lines('seat_geometry')
    cases=[x for x in lines('check_slow') if x.startswith('case ')]
    assert len(cases)==24 and sum(x.startswith('no plan') for x in lines('check_slow'))==1
    assert all(x.endswith(' OK') for x in cases)
    med=[round(statistics.median(float(c.split()[i]) for c in cases),3) for i in [4,-2]]
    return dict(sha256=sha,usage='Development recordings only; no live data and no score.',scan_n=len(scan),scan_fields=['n','form','pose','reverse'],posture=post,neighbour=near,form=form,
           photo_fields=['mode','n_matched','form','pose','reverse','upright_mm_p50','p90','max'],photo=photo,
           calibration_fields=['mm','true_up','n_up','xy_mm_p50','p90','max','n_pairs','diff_mm_p50','p90','false_up'],calibration=cal,
           replay=dict(seats=len(seats),inside=69,outside=5,heads=37,heads_joined=32,later_lost=dropped),
           median_arm_times_s=med,scenario_logs={k:hashlib.sha256((R/('f_'+k+'.log')).read_bytes()).hexdigest() for k in [*names,'feedback']})

if __name__=='__main__':
    m=metric();(OUT/'vision.json').write_text(json.dumps(m,indent=2,ensure_ascii=False)+'\n')
    for k in ['sha256','posture','neighbour','photo','calibration','median_arm_times_s']:print(k,m[k])
