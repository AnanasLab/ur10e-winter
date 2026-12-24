from motion import *
for j in [0.85,3.8]:
 for u in np.arange(2.3,.01,-.1):
  row=""
  for v in np.arange(-.5,3.4,.08):
   q=np.array([1.,-1.6,1.8,u,v,j]);err=blocked(q,.065,q,.065)
   row+= "x" if err.startswith("forearm_link / wrist") else "o" if err.startswith("forearm_link / ") else "_" if err else "."
  print(round(u,2),row)
