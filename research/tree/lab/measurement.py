"""Measure re-observation on saved Isaac transitions. Never controls the simulator.

Order is fixed by the development logs (plans rounded to millimetres). We evaluate
only the final detector, not the score of a policy on counterfactual trajectories.
Matching a pushed object with reference data is done after the visual update.
"""
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import csv,json,sys
from data import T
from checktrack import steps
import agent as ag
import numpy as np
from numpy.linalg import norm

BATCHES='tune3 batch4 batch5 batch6 batch7 batch8 batch9 batch10 batchfinal'.split()

def percentiles(vals):
    return [float(round(x,1)) for x in np.percentile(vals,[50,90,100])] if vals else []

def evaluate(batches):
    rows=[]; previous=None; skipped=[];total=0
    for tag,reset,x,y,before,after,_,truth,source,goal in steps(batches):
        total+=1
        if tag[:2]!=previous:
            previous=tag[:2]; tracks=[]; ids=[]
            base={s:ag.side_map(reset,s) for s in (-1,1)}
        side=int(np.sign(source[0]))
        a,b=ag.treetop(x),ag.treetop(y)
        name='/'.join(map(str,tag));gifts=ag.look(x,a,side) if a is not None else []
        if a is None or b is None or not gifts:
            skipped.append((name,'no reading'));continue
        item=min(gifts,key=lambda g:norm(g[0]-source))
        if norm(item[0]-source)>.050:
            skipped.append((name,'unmatched visual source'));continue
        logs=StringIO()
        with redirect_stdout(logs):
            _,slip=ag.recheck(x,y,b,side,gifts,source,goal)
            new=ag.update(base,y,tracks,b,b-a,goal,ag.size(item),side,x,slip)
        lines=logs.getvalue().splitlines()
        # Evaluation only; no reference pose enters ag.recheck or ag.update.
        idx=int(norm(before[:-1]-source,axis=1).argmin())
        if norm(before[idx]-source)>.060:
            skipped.append((name,'unmatched reference source'));continue
        latest=ids+[idx]
        for j,gift in enumerate(latest):
            isnew=j==len(ids)
            status='RETRY' if isnew and slip is not None else 'TRACK' if new[j][-1] else 'UNKNOWN'
            p=slip if status=='RETRY' else new[j][0]
            local=truth[-1][2][:3,:3].T@(truth[gift][2][:3,3]-truth[-1][2][:3,3])
            # Count a neighbour once, even if a slipped object was pushed twice.
            if gift in latest[j+1:]:continue
            row=dict(batch=tag[0],seed=tag[1],snapshot=tag[2],role='pushed' if isnew else 'prior',gift=gift+1,
                     form=truth[gift][0],status=status,known_before=not isnew and bool(tracks[j][-1]),
                     change_alert=('NEIGHBOR under tree changed '+str(j) in lines),
                     prev_distance_mm=round(1000*norm(before[gift]-before[-1]),2),
                     distance_mm=round(1000*norm(local[:2]),2),visual_distance_mm=round(1000*norm(p-b),2),
                     xy_error_mm=round(1000*norm(p-after[gift]),2),
                     actual_move_mm=round(1000*norm(after[gift]-before[gift]),2),
                     estimate_move_mm='' if isnew else round(1000*norm(p-tracks[j][0]),2),
                     axis_shift_mm=round(1000*norm(after[-1]-before[-1]),2),
                     tip_error_mm=round(1000*norm(b-after[-1]),2))
            rows.append(row)
        ids=latest[:len(new)];tracks=new
    pushed=[r for r in rows if r['role']=='pushed'];previous=[r for r in rows if r['role']=='prior']
    active=[r for r in previous if r['known_before']]
    big=[r for r in previous if r['actual_move_mm']>15];static=[r for r in previous if r['actual_move_mm']<5]
    paired=[r for r in active if r['status']=='TRACK'];new=[r for r in pushed if r['status']=='TRACK']
    slips=[r for r in pushed if r['status']=='RETRY']
    s=dict(batches=batches,transitions=total,skipped=skipped,usable=len(pushed),
           push_status=dict(Counter(r['status'] for r in pushed)),
           tracked_xy_p50_p90_max_mm=percentiles([r['xy_error_mm'] for r in new]),
           retried_xy_p50_p90_max_mm=percentiles([r['xy_error_mm'] for r in slips]),
           tracked_over36mm=sum(r['xy_error_mm']>36 for r in new),
           edge_estimates=sum(abs(r['visual_distance_mm']-150)<24 for r in new),
           reference_xy_over150mm=sum(r['distance_mm']>150 for r in new),
           prior=len(previous),prior_known=len(active),prior_tracked_both=len(paired),
           prior_both_xy_p50_p90_max_mm=percentiles([r['xy_error_mm'] for r in paired]),
           alert_when_moved_over15mm=[sum(r['change_alert'] for r in big),len(big)],
           estimate_over15mm_when_moved_over15mm=[sum(r['known_before'] and r['status']=='TRACK' and r['estimate_move_mm']>15 for r in big),len(big)],
           alert_when_moved_under5mm=[sum(r['change_alert'] for r in static),len(static)],
           estimate_over15mm_when_moved_under5mm=[sum(r['known_before'] and r['status']=='TRACK' and r['estimate_move_mm']>15 for r in static),len(static)],
           archive_sha256=(T/'evidence/frozen.sha256').read_text().split()[0])
    print(json.dumps(s,indent=2,default=lambda v:v.item()),flush=True)
    with (T/'evidence/measurement.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
    (T/'evidence/measurement.json').write_text(json.dumps(s,indent=2,default=lambda v:v.item())+'\n')
if __name__=='__main__':evaluate(sys.argv[1:] or BATCHES)
