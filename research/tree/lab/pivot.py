from pad import *
for batch,i,j,n,s,a,fill,w,proj,short,long,err,lead,act,drift,shift,d,approach,box,t,p,goal,u,idx in data(sys.argv[1:]):
    if n not in ('box','window','fold'): continue
    lines=(T/'runs'/(batch+'.log')).read_text().split('SEED '+i+' ')[-1].split('SEED')[0].splitlines();k=0
    for line in lines:
        if line.startswith(('SCAN','PLAN')):k+=1
        if k==j and line.startswith('PLAN'):break
    _,_,start,end,*_=[np.array(ast.literal_eval(k))*.001 for k in re.findall(r'\[[^\]]+\]',line)]
    d0=p-start;d0/=norm(d0);d1=goal-end;d1/=norm(d1);lat=np.array([-d0[1],d0[0]]);lat1=np.array([-d1[1],d1[0]])
    deg=np.deg2rad(box[2]+(90 if a[1]>a[0]else 0));axis=np.array([np.cos(deg),np.sin(deg)])
    angle=lambda x,l:round((np.rad2deg(np.arctan2(l@axis,x@axis))+90)%180-90)
    fa,fb=angle(d0,lat),angle(d1,lat1)
    print('%s/%s/%d %6s %3d x%3d :%3d x%3d @%2d angle %3d ->%3d trn%3d lat%4d tr%2d r%3d'%(batch,i,j,n,*mm(sorted(s[:2])),mm(short),mm(long),mm(err),fa,fb,round(np.rad2deg(np.arctan2(d1@lat,d0@d1))),mm(drift),mm(shift),mm(d)))
