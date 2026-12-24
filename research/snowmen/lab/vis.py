import sys,os,time
S=os.environ['S'];sys.path.insert(0,S+'/project')
from vision import *
from scipy.spatial.transform import Rotation

def load(i):
 u=Path(S)/('survey' if '/' not in str(i) else 'runs')/str(i);o=np.load(u/'obs.npz');lab=np.load(u/'label.npz'); cams=[]
 for k in ['wrist','shoulder_down','left','right']:
    T=o[k]; p=lab['p'].copy();p[:,:3,3]*=1000
    cams.append(View(k,cv.imread(str(u/(k+'.png')))[:,:,::-1].copy(),dict(K=o['K'+k],T_base_camera=TABLE@T)))
 return cams,[(str(k),p[:3,3]+HEIGHT[k]*p[:3,2],p[:3,:3]) for k,p in zip(lab['forms'],p)]

if __name__=='__main__':
 cams,lab=load(int(sys.argv[1]))
 y,x=np.mgrid[-275:275:2,-655:655:2];xyz=np.stack((x,y,np.full_like(x,26)),axis=2)
 ims=[]
 for v in cams:
    im=v.grid(xyz);ims.append(im)
    print(v.key, np.percentile(im.reshape(-1,3),[5,25,50,80,90,95,98,99],axis=0).round(0).astype(int).T)
    print('center',np.percentile(np.array([v.grid((c+np.stack((x[:9,:9]+647,y[:9,:9]+267,np.zeros((9,9))),axis=2))).reshape(-1,3) for _,c,r in lab]).reshape(-1,3),[5,25,50,80,95],axis=0).round().astype(int).T)
 ims.append(np.median(ims,axis=0).astype('uint8'))
 cv.imwrite(S+'/lab/mosaic.jpg',np.vstack(ims)[:,:,::-1])
