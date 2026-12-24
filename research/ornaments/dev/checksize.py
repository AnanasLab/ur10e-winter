import numpy as np
from spheres import RADII
print([(w,.005*round(w/.005)!=round(w,3)) for w in 2*RADII]);from motion import TABLE
print(TABLE)
from data import *
for src in ['sprig-18-6-seen','sprig-18-6-check']:
 o,R,_=read(src);print(src,[(k,(t[:3,3]*1e3).round(1).tolist()) for k,t in R.items() if t[0,3]<-.01])
