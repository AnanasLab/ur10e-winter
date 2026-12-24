import json,sys
from hang import *
from magnets import sites
from motion import INV
from pathlib import Path

def history(seed,path="final"):
 p=Path(f"runs/{path}-{seed}/0");ref=json.loads((p/"manifest.json").read_bytes()); first={x["name"]:INV@x["pose"] for x in ref["objects"]}
 w={x['name']:x['size'][0] for x in ref['objects'] if x['form']=='ornament'}; top=first['fir'][:3,3].copy(); top[2]=.596; cups=np.array(list(sites(top)));indices={name:int(np.linalg.norm(cups-t[:3,3],axis=1).argmin()) for name,t in first.items() if name.startswith('noel')};
 score=json.loads((p/"result.json").read_bytes());print(seed,'score',score["score"],'counted',score['counted'],'cups',sorted(indices.values()));
 T=score['stop_tick']; frames={round(t*125) for t in (12,17,50,80,120,155,190,240)}|{T};height={k:0 for k in w};
 for i,line in enumerate((p/"steps.jsonl").open(),1):
  if i not in frames:continue
  s=json.loads(line);current={k:INV@v['pose'] for k,v in s['objects'].items()};a=[(indices[k],round(1000*np.linalg.norm(current[k][:3,3]-first[k][:3,3])),round(np.rad2deg(np.arccos(current[k][2,2])))) for k in indices if np.linalg.norm(current[k][:3,3]-first[k][:3,3])>.006];print(i/125,'deviations idx mm tilt',a)
  if i==T:
   for k,r in w.items():
    z=current[k][:3,3];state='floor' if abs(z[2]-r/2)<.005 else 'hung' if k in score['counted'] else '?'; j=np.argmin([np.linalg.norm(t[:3,3]-z) for k,t in current.items() if k in indices]);hang=indices[list(indices)[j]];
    if state=='floor':
     others=[current[n][:3,3] for n in w if n!=k and current[n][2,3]<.052];s=z.copy();s[2]=r/2
     p=grab(rest,s,AZ,.013,True,others);result='ok' if p else 'no grab';
     if p:
      options=list(stations(s,others,p));result='places '+str(len(options));
      if options:
       result+=' options '+str([(int(drop(o,r,p) is not None),int(grab(rest,o,AZ,.013,others=others) is not None)) for o in options[:3]])
    else:result=f'branch {hang}'
    print(k,'d',round(1000*r),state,np.round(z*1000).astype(int).tolist(),result)
if __name__=='__main__':
 for seed in sys.argv[1:]:history(seed)
