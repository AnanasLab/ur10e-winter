"""Diagnostic table for observations and judge contact, not for ZIP scores."""
from pathlib import Path
from collections import Counter
from ast import literal_eval
import sys, csv

def parse(group):
    seen={};out=[];events=[]
    for line in Path('logs/'+group+'.log').read_text().splitlines():
        if line.startswith('scene '):
            scene=int(line.split()[1]);seen={};active={};vals=[];cycle=0;direction=0
        if line.startswith('cup '):direction=int(line.split()[1])
        if line.startswith('visual '):
            tag=line.split()[1];k=line.split()[2] if tag=='check' else 'star'
            scores=literal_eval(line.split('scores ')[1].split(' contact')[0]);contact=literal_eval(line.split(' contact ')[1].split(' available')[0]);assert len(scores)==2
            vals.append(dict(group=group,scene=scene,index=len(vals),object=k,site=direction if k!='star' else 'tip',first=scores[0],second=scores[1],present=int(min(scores)>.31),active=int(k in contact)))
        if line.startswith('summary '):
            com=line.split('verdicts ')[1];truth=literal_eval(com)
            assert len(vals)==len(truth)
            for v,(k,yes,contact) in zip(vals,truth):
                assert k==v['object'];v['present']=int(yes);assert v['active']==int(contact)
            shift=float(line.split('star_motion_mm_if_skipped ')[1].split()[0]);zone=line.split()[3];lifts=literal_eval(line.split('lifted ')[1].split(' verdicts')[0])
        if line.startswith('result '):
            a=line.split(' ',12); assert int(a[1])==scene
            credited=literal_eval(line.split(' ',11)[11]);stars=int('star' in credited)
            for v in vals:v['counted_final']=int(v['object'] in credited)
            events+=vals
            out.append(dict(series=group,seed=scene,score=int(a[9]),maximum=int(a[10]),time_s=float(a[5]),max_ms=round(1000*float(a[7])),star=stars,balls=len(credited)-stars,inspections=len(lifts),positive=sum(v['present'] for v in vals),negative=sum(not v['present'] for v in vals),false_positive=sum(v['present'] and not v['active'] for v in vals),false_negative=sum(not v['present'] and v['active'] for v in vals),star_shift=shift if zone!='None' else '-'))
    return out,events

def report(groups,save=False):
    summaries=[];checks=[]
    for group in groups:
        out,events=parse(group); summaries+=out;checks+=events
        for row in out:print(' '.join(str(v) for v in row.values()))
    print('checks: prediction / contact / finish',Counter((c['present'],c['active'],c['counted_final']) for c in checks))
    if save:
        for fname,data in [('diagnostics',summaries),('checks',checks)]:
            with Path('report/'+fname+'.csv').open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=data[0]);writer.writeheader();writer.writerows(data)
    return summaries,checks
if __name__=='__main__':report(sys.argv[1:] or ['spruce','sync','retest']+(['strict'] if Path('logs/strict.log').exists() else []),len(sys.argv)==1)
