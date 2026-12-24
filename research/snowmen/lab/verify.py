from standing_view import *
for i in range(12):
 cams,lab=load(i);print(i)
 for j,(f,c,r) in enumerate(lab):
    if f=='base':base=c[:2];continue
    if f=='scarf' and j<9:continue
    if f!='scarf':z=86
    else:z=44
    pred=np.r_[base,HEIGHT[f]+z]
    q=check(cams,f,pred,r if i%2==0 else np.eye(3))
    print(f, 'real',(c-pred).round(1),'est', (q[0].round(1),round(q[1],2),q[2]) if q is not None else 'absent')
