from explore5 import *
import inspect

def mod(a,b,r,margin,angle=False):
 src=inspect.getsource(proposals).replace('[.648,.266]-.025', f'[{a},{b}]-{r}').replace('start>ext+.004',f'start>ext+{margin}')
 if angle:src=src.replace('97:7,-40:42:20','97:9,-60:62:20')
 space=globals().copy();exec(src,space);return space['proposals']

def find(g,item,t,s,fn):
 opts=sorted(fn([item],t,s,[],[]),key=lambda a:a[0]); n=len(opts)
 for i,(c,x,b,r,gen,deg,turn)in enumerate(opts):
    z=next(seek(g,gen,s,t),None)
    if z:
        a=gen(2)[0][0];return f'{deg}.{turn}/{mm(norm(a-x))} {mm(a)} {z[0][:2]}'
 return str(n)

if __name__=='__main__':
 g=Routes();start=perf_counter();cnt=Counter()
 fs=[mod(.634,.254,.031,.009),mod(.631,.251,.032,.001),mod(.628,.248,.037,-.007),mod(.630,.250,.034,.001,True)]
 for i,(seed,item,side,t)in enumerate(cases(('reach','wall','obstacle'))):
    if abs(item[0][0])<.525 and item[0][1]<.175:continue
    row=[find(g,item,t,side,f) for f in fs];cnt.update(k for k,a in enumerate(row)if not a.isdigit());print(seed,mm(item[0]),mm(item[1]),*row,flush=True)
 print(cnt,perf_counter()-start);g.close()
