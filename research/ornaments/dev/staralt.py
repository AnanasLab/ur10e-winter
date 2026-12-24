from starbend import *
def modify(h=.135,extra=.189,dx=0.,dy=0.,tilts=(24,18,14,30,39),high=.08):
 src1=src.replace('(.18,.070,0,.082,.22)',f'({h},.06,0,{high},{h})').replace('0,bias,.02',f'{dx},{dy},0.').replace('top+.255*Z',f'top+{extra}*Z');dt={};exec(src1,dt)
 out=[];extra=[]
 for i,s in enumerate(samples):
  p,a,t,c=s
  opts,Q,g=dt['solve'](*s,bias=0,mode=3,tilts=tilts);
  if opts:out.append((i,round(opts[0][1][1])))
 print(h,dx,dy,tilts,'pass',out,flush=True)
if __name__=='__main__':
 for h,dx,dy in [(.14,0,.08),(.12,0,0),(.16,0,.10),(.148,0,.055),(.165,-.04,.073),(.145,0,.09)]:modify(h=h,extra=.192,dx=dx,dy=dy,tilts=(24,18,14,12,16,30,39,66))
