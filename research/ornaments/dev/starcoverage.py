from stargrid import *
src=Path('dev/starspace.py').read_text().split('if __name__==')[0]
fails=json.loads(Path('dev/starfails.json').read_bytes())
samples=[(np.array([x,y,.108]),a,np.array([t,-.012,.596]),[]) for x,y,a,t in fails]+[scene(514)]
for h,bias in [(.14,0),(.125,.075),(.14,.08),(.175,.10),(.12,0)]:
 src1=src.replace('(.18,.070,0,.082,.22)',f'({h},.070,0,.082,{h})').replace('0,bias,.02','0,bias,0.')
 exec(src1)
 out=[];extra=[]
 for i,s in enumerate(samples):
  opts,Q,g=solve(*s,bias=bias,mode=3 if bias else 0);
  if opts:out.append(i);continue
  opts,Q,g=solve(*s,bias=bias,mode=3 if bias else 0,tilts=[22,28,37,48,54,60,66]);
  if opts:extra.append((i,opts[0][1].round(2).tolist()))
 print('height',h,'move',bias,'pass',out,'extra',extra,flush=True)
