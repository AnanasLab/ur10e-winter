from pathlib import Path
v=Path('lab/v4b.py').read_text().replace('>8.0','>7.8').replace('    textured=cv.blur(abs(grey-cv.blur(grey,(7,7))),(5,5))>5.7\n','').replace('Differences in chromaticity and local variation','Differences in chromaticity and brightness').replace('    m=((fg|bright)&keep)', '    m=((fg|bright)&keep)').replace('min(d)<.106 and len(pts)*GRID**2>.735*np.prod(d)','min(d)<.114 and len(pts)*GRID**2>.718*np.prod(d)').replace('if max(d)<.154','if max(d)<.156 and min(d)<.144').replace('if core[idx]<10:break','if core[idx]<8:break').replace('.089**2','.082**2').replace('if min(d)<.039 or max(d)<.062','if min(d)<.039 or max(d)<.059').replace('def boxes4(m):','def boxes4(m,im):').replace('yield p,np.array(d),r,len(pts)','''ix=np.rint((pts-XY[0,0])/GRID).astype(int)
            col=im[ix[:,1],ix[:,0]].astype('f')
            if np.std(col-col.mean(axis=1,keepdims=True),axis=0).mean()<2.3:continue
            yield p,np.array(d),r,len(pts)''').replace('for g in boxes4(m)','for g in boxes4(m,im)')
Path('lab/v4c.py').write_text(v)
