from v4b import *
def stats(seed):
 o,t=load(seed,('left','right'));tree=treetop(o)
 for side in (-1,1):
    z=scan(seed,side,o);im=View(z,'wrist').top();m=mask4(im,tree,side);bg=np.median(im[::5,::5][X[::5,::5]*side>=0],axis=0)
    for p,d,r,n in boxes4(m):
        if p[0]*side<0 or norm(p-tree)<.195:continue
        idx=np.argmin([norm(v[:2,3]-p)for _,_,v in t[:-1]]);k,s,h=t[idx];e=norm(p-h[:2,3]);
        if e<.02 and min(d)>.070 and abs(p[0])>.08 and k!='box':continue
        iy,ix=np.rint((p-XY[0,0])[::-1]/GRID).astype(int);sl=(slice(iy-23,iy+24),slice(ix-23,ix+24));pix=im[sl][(norm(XY[sl]-p,axis=-1)<min(.043,min(d)*.525))&(m[sl]!=0)].astype(float)
        if not len(pix):continue
        chroma=abs(pix-pix.mean(1)[:,None]*bg/bg.mean()).max(1);noise=np.mean(np.std(pix,axis=0));variation=np.mean(np.std(pix-pix.mean(1,keepdims=True),axis=0))
        print('%s %3d%8s %3d'%(('*'if e>.03 else '-' if e>.019 else '.'),seed,k,mm(e)),str(mm(p)).ljust(13),str(mm(d)).ljust(13),'fill %4.2f diff %3d var %3d chroma %3d %3d %3d'%(n*.000004/np.prod(d),noise,variation,*np.percentile(chroma,(20,50,80))))
if __name__=='__main__':
 for i in seeds:stats(i)
