from bench import *
import itertools

def calc(f,p,rr,tilt1=23,tilt2=57,beta=330,xy=(130,-70),d=14,sgn=-1,drop=6,correct=True):
    z=rr[:,2]; theta=np.arccos(np.clip(z[2],-1,1))/DEG
    phi=np.arctan2(z[1],z[0])/DEG
    r=rz(phi*DEG)@ry(tilt1*DEG)@frame(sgn*Y,-Z)
    t=rz(beta*DEG)@ry(-tilt2*DEG)@frame(sgn*Y,-Z)
    c=center[f]; u=r[:,0]
    w={'base':76,'scarf':58,'hat':50,'pompom':46,'earmuffs':44}[f]
    offs=0
    if f in ['scarf','earmuffs']:
        l=29 if f=='scarf' else 22; y=-4 if f=='scarf' else 0; m=8.6 if f=='scarf' else 6.5
        ends=abs(l*(u@rr[:,0]))+m; a=y*(u@rr[:,1]); hi=max(ends+a,w/2); lo=max(ends-a,w/2);w=hi+lo;offs=(hi-lo)*.5
    cen=p+c*z
    h=cen+offs*u
    dp=d-edge(w)
    ncen=np.r_[xy,c+drop];ncen[2]=max(ncen[2],d*t[2,2]*-1+abs(t[2,1])*13.5+3)
    q=tool(h,r,dp); b=tool(ncen+offs*t[:,0],t,dp)
    return w,q,r,b,t,theta,phi

def plan(g,f,p,rr,cfg={}):
    paths=[]
    for kw in [dict(tilt1=22,tilt2=58,beta=330,xy=(140,-85)),dict(tilt1=26,tilt2=54,beta=30,xy=(45,95)),dict(tilt1=18,tilt2=60,beta=330,xy=(110,-100))]:
        for sgn in [-1,1]:
            c=kw.copy();c.update(cfg)
            w,q,r,b,t,theta,phi=calc(f,p,rr,sgn=sgn,**c)
            pts=[q+145*Z,q+38*Z,q,q+38*Z,q+145*Z,b+145*Z,b+35*Z,b,b+35*Z,b+145*Z];rs=[r]*5+[t]*5
            qs=ik(pts,rs)
            if not np.all(np.isfinite(qs)):continue
            v=[target(q,w0*.001) for q,w0 in zip([Q0,*qs[:3],*qs[2:8],*qs[7:]], [w+20]*4+[w]*6+[w+20]*3)]
            if any(g.path(a,b_) for a,b_ in zip(v,v[1:])):continue
            ttot=times(np.vstack((Q0,qs)))[-1]
            paths.append((ttot,c,sgn,w,np.array(pts),np.array(rs),theta,phi))
    return min(paths,key=lambda r:r[0]) if paths else None

def roll_test(lab,f,theta,gamma,phi=100,x=0,y=0,cfg={}):
    parts=[make(f,x,y,phi=phi,tilt=theta,roll=gamma)];lab.start(parts)
    lab.pause(.6);p,rr=lab.get(0);path=plan(lab.e.controller.guard,f,p,rr,cfg)
    print('case',f,theta,gamma,cfg)
    if not path: print('no path');lab.log('initial');return
    ttot,c,sgn,w,pts,rs,theta,phi=path
    print('plan',c,sgn,round(w,1),round(theta,1),round(phi,1),round(ttot,1)); lab.log('initial')
    lab.jaw(w+20); lab.move(pts[:3],rs[:3]);lab.log('reach');lab.jaw(w-4);lab.log('close');lab.move(pts[3:5],rs[3:5]);lab.log('lift');lab.move(pts[5:7],rs[5:7]);lab.log('carry');lab.move(pts[7],rs[7]);lab.log('place');lab.jaw(w+20);lab.log('release');lab.move(pts[8:],rs[8:]);lab.pause(.3);lab.log('done')

cases=[('base',102,0),('scarf',81.5,95.6),('hat',83.6,140.4),('earmuffs',85.5,-85.7),('pompom',83.3,-82.5),('scarf',46.7,99,100,0,0,dict(tilt1=7,tilt2=35)),('scarf',46.6,-10,100,0,0,dict(tilt1=7,tilt2=35)),('scarf',99.9,95.6),('scarf',77.7,-38.7),('scarf',79.2,-56.2),('earmuffs',84.6,-50.6),('hat',82.1,32),('earmuffs',120.2,-95.6,100,-200,-120,dict(tilt1=43,tilt2=62)),('pompom',124.5,-120,100,-200,-120,dict(tilt1=43,tilt2=62)),('base',102.3,106,100,-200,-120,dict(tilt1=35,tilt2=57))]
if __name__=='__main__':
 np.set_printoptions(precision=2,suppress=True)
 with Env(engine='isaac',quality='off') as e:
    lab=Lab(e)
    for c in cases:
        try:roll_test(lab,*c)
        except Exception as ex:print(type(ex).__name__,ex)
