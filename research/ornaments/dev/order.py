"""Changing width during motion in saved Isaac commands, not importing any backends."""
from pathlib import Path
import sys, json, numpy as np
from hang import rest, EAST, INSPECT
from motion import fk

def records(folder):
    prev=None
    for s in map(json.loads,(folder/'decisions.jsonl').open()):
        c=s.get('command',{})
        if 'accepted' not in s or 'q_target' not in c:continue
        o=s['obs'];q=np.array(c['q_target']);w=c['gripper_width']
        if prev is None:prev=np.array(o['q'])
        d=abs(q-prev).max()
        if d<.0005:continue
        a=prev;prev=q
        gap=o['gripper_width']
        if abs(w-gap)<.0014 or (w==0 and gap>.02):continue
        h=fk([a,q])[0][:,2,3]
        key=lambda x:next((n for n,p in [('home',rest),('east',EAST),('look',INSPECT)] if max(abs(x-p))<.001),'path')
        yield s['accepted']/125,round(gap*1000),round(w*1000),key(a),key(q),*np.round(1000*h).astype(int).tolist()
if __name__=='__main__':
 for seed in sys.argv[1:]:
    moves=list(records(Path('runs/final-'+seed+'/0')));print('scene',seed,'moves',len(moves));
    for t,*x in moves[:8]:print(' ',t,*x)
