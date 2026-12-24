from hang import *
from magnets import sites

def test(cup,w,top):
 eye=cap(w,73,offset(w)+Z*.017)
 g=contact(INSPECT,[(cup,1)],top,w,eye);ts=[]
 while True:
  t=time.monotonic()
  try:next(g);ts.append(time.monotonic()-t)
  except StopIteration as e:
   ts.append(time.monotonic()-t);return (None if e.value is None else len(e.value[1])),len(ts),round(max(ts),3)
for i in [2,11,15,12,1,14]:
 for w in [.045,.065,.09]:
  print(i,w,end=' ')
  for x in [-.27,-.294,-.25]:
   top=np.array([x,-.012,.596]);cup=list(sites(top))[i];print(test(cup,w,top),end=' ')
  print()
