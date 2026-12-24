from hang import *
for w in [.045,.055,.065,.075,.085,.095]:
  print('width',w,'x=175..550, step .025; allowed yaw offset -10,0,+10')
  for y in [.115,.145,.165,.185,.205,.225]:
    z=[]
    for x in np.arange(.175,.56,.025):
        u=[grab(rest,np.array([x,y,w/2]),AZ+np.deg2rad(az),.016) for az in [-10,0,10]]
        z.append(''.join('.' if h is None else str(int(h[3])//10) for h in u))
    print(y,' '.join(z))
