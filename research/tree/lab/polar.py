from mesh import *
def summary():
 g=Routes(); c=np.array([.0,-.065]);h=list(hulls(g.guard));
 for ang in np.arange(-180,180,15):
    u=np.array([np.cos(np.deg2rad(ang)),np.sin(np.deg2rad(ang))]);side=1 if u[0]>=0 else -1;a=c+.30*u;b=c+.195*u;print('%4d'%ang,end=' ')
    for pitch in (.50,.58,.64,.73):
        pts,r=stroke(a,b,pitch,.15);q,ok=ik(pts,r);path=np.vstack((g.look[side],q,g.look[side]));err=next((str(idx)+':'+g.fail(path[idx:idx+2])for idx in range(len(path)-1) if g.fail(path[idx:idx+2])),None) if ok.all() else 'ik:'+str(np.where(~ok)[0].tolist());
        if err:print(err.replace('forearm_link / limit_left','fL').replace('wrist_2_link / Clear_span_outside','wO').replace('wrist_1_link / Clear_span_outside','w1O'),end='; ');continue
        print(round(clear(path,c)*1000),surface(path,c,h)[0],end='; ')
    print()
 g.close()
if __name__=='__main__':summary()
