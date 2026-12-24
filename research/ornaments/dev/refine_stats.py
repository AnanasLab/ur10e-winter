from pathlib import Path
f=Path('dev/audit.py');src=f.read_text()
def replace(a,b):
 global src
 assert src.count(a)==1,a
 src=src.replace(a,b)
replace('def verify(archive):',"def verify(archive,source='code'):")
replace("Path('code').glob",'Path(source).glob');replace("Path('code')/f",'Path(source)/f')
replace("    keys=sorted", """    assert m['cameras']==['wrist','shoulder_down','left','right'] and m['camera_hz']==m['policy_hz']==15
    assert m['camera_delay_ticks']==11 and m['profile']=='ornaments-floor-v5' and not s['ranked']
    keys=sorted""")
replace('    report=dict(seed=', '''    rejected=collections.Counter(d['rejected'] for d in decisions if 'rejected' in d)
    all_ms=[1000*d['elapsed_s'] for d in decisions if 'elapsed_s' in d]
    contacts=load(base/'contacts.json')
    unexpected=[c['pair'] for c in contacts if not c['allowed']]
    assert len(unexpected)==r['unwanted_contacts']
    wires=sum(any(k.startswith('lead_') for k in pair) for pair in unexpected)
    others=collections.Counter('/'.join(p) for p in unexpected if not any(k.startswith('lead_') for k in p))
    report=dict(seed=''')
replace("rejected=sum('rejected' in d for d in decisions),image_age_p99_ms=", """rejected=sum(rejected.values()),timeouts=rejected['timeout'],
                elapsed_p99_ms=round(float(np.percentile(all_ms,99)),2),elapsed_max_ms=round(max(all_ms),2),
                wire_contacts=wires,other_unwanted_pairs=';'.join(f'{k}:{v}' for k,v in others.most_common()),image_age_p99_ms=""")
replace("def collect(seeds,archive='ornaments.zip',prefix='final'):\n    sha=verify(archive);", "def collect(seeds,archive='ornaments.zip',prefix='trial',source='code',dst='report'):\n    sha=verify(archive,source);")
replace("    dst=Path('report');dst.mkdir(exist_ok=True)","    dst=Path(dst);dst.mkdir(exist_ok=True,parents=True)")
replace("    else:collect(range(511,516))", "    else:collect(range(630,635))")
compile(src,str(f),'exec');f.write_text(src)
f=Path('dev/carries.py');src=f.read_text()
replace('def measure(seed):',"def measure(seed,prefix='final'):")
replace("p=Path(f'runs/final-{seed}/0')", "p=Path(f'runs/{prefix}-{seed}/0')")
replace('def collect(seeds,save=False):',"def collect(seeds,save=False,prefix='final',dst='report'):")
replace('rows,lamps=measure(seed);','rows,lamps=measure(seed,prefix);')
replace("    if carries and save:\n        write(Path('report/carries.csv'),carries)\n        Path('dev/lifts.json').write_text(json.dumps(spans))", """    if save:
        if carries:write(Path(dst)/'carries.csv',carries)
        Path('dev/lifts-'+prefix+'.json').write_text(json.dumps(spans))""")
replace("    collect(map(int,sys.argv[1:]) if sys.argv[1:] else range(511,516), not sys.argv[1:])", "    if sys.argv[1:]:collect(map(int,sys.argv[1:]))\n    else:collect(range(630,635),True,'trial')")
compile(src,str(f),'exec');f.write_text(src)
