from vis import *
from errors import entries
from agent import seated
for key in sys.argv[1:]:
 cams,l=load(key)
 _,c,r=min([v for v in l if v[0] in KEYS[2:]],key=lambda t:np.linalg.norm(t[1]-[-60,-97,26]))
 print('real',c.round(2),r.round(2))
 for xy in [[-60,-98],[-56,-92],c[:2]]:
    a=np.r_[xy,26.];pc=fit(cams,a,['pompom'],True);pt=fit(cams,a);print('full',pt,'up',pc)
    if pc:print(check(cams,'pompom',pc.c,pc.r))
