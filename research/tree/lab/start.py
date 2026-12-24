from mesh import *
from agent import mm
from collections import Counter
s0=np.linspace(-.9,.45,10)
def starts(g,side,xy):
 c=np.array([0,-.076]);x,y=xy;a=np.array([x*side,y])*.001;print('START',mm(a));opts=[];fails=Counter();dd={}
 for f in (1,-1):
    yaw=np.arange(-90,91,15);d=np.stack([-side*np.cos(np.deg2rad(yaw)),-np.sin(np.deg2rad(yaw))],1)
    rot=np.stack([tool(di,b,f)for di in d for b in s0]);pts=np.array([np.r_[a,.007+.016*np.cos(b)+.014*abs(np.sin(b))]for di in d for b in s0]);q,valid=ik(np.vstack((pts+[0,0,.135],pts)),np.vstack((rot,rot)));valid=valid.reshape(2,-1).all(0);q=q.reshape(2,-1,6).transpose(1,0,2)
    for i,angle in enumerate(yaw):
        ds=''
        for j,b in enumerate(s0):
            k=i*len(s0)+j
            if not valid[k]:ds+=' ';continue
            path=np.vstack((g.look[side],q[k]));w=g.fail(path)
            if w:fails[w.split(' / ')[0]]+=1;ds+=w[0];continue
            gap=clear(path,c)
            if gap<.006:fails['fir']+=1;ds+='t';continue
            ds+='*';opts.append((f,angle,b))
        dd[f,angle]=ds
 print(' '.join(str(x) for x in fails.most_common(3)),len(opts))
 for angle in yaw:
    if '*' in dd[1,angle]+dd[-1,angle]:print('%3d'%angle,dd[1,angle],'|',dd[-1,angle])
if __name__=='__main__':
 g=Routes()
 for s in (-1,1):
    for xy in ([590,20],[590,-160],[490,-190],[345,-222],[390,226],[580,204]):starts(g,s,xy)
 g.close()
