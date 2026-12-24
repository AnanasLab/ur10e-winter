from pathlib import Path
T=Path(__file__).resolve().parents[1]
v=T/'archive/v6';d=T/'archive/v7';d.mkdir(exist_ok=True)
s=(v/'vision.py').read_text()
s=s.replace('    grey=a.mean(2)','''    # Remove exposure and white balance gain, using the visible table as a grey card.
    a *= np.clip(np.array([74,89,105])/np.maximum(bg,1),.6,1.8)**.7
    bg=np.median(a[::4,::4][X[::4,::4]*side >= 0],axis=0)
    grey=a.mean(2)''')
s=s.replace('max(d)<.20 and min(d)<.114 and len(pts)*GRID**2>.718*np.prod(d)','max(d)<.203 and min(d)<.112 and len(pts)*GRID**2>.718*np.prod(d)')
s=s.replace('        p=xy[idx];seeds.append(p)\n        core[((xy-p)**2).sum(2)<.082**2]=0','''        p=xy[idx]
        # Do not split a long ridge into two presents. Adjacent parcels usually
        # have a narrow neck between the two inscribed discs.
        for k in seeds:
            y,x = np.rint(np.linspace(k,idx,17)).astype(int).T
            if dist[y,x].min()>.72*dist[idx]:break
        else:
            seeds.append(idx)
        core[((xy-p)**2).sum(2)<.082**2]=0''')
s=s.replace('    delta=((pts[:,None]-np.array(seeds))**2).sum(2)','    seeds = [xy[k] for k in seeds]\n    delta=((pts[:,None]-np.array(seeds))**2).sum(2)')
s=s.replace('        if dist.max()>10:yield pts','''        if dist.max()>10:
            # Trim very thin protrusions (specular reflection or shadow).
            core = (dist>dist.max()*.64).astype('uint8')
            yield xy[(a>0)&(cv.distanceTransform(1-core,cv.DIST_L2,5)<.97*dist.max())]''')
s=s.replace('for p,r,_ in obstacles:', 'for p,r,*_ in obstacles:')
s=s.replace('def side_map(obs,side):','''def recheck(previous, current, tree, side, gifts, source):
    prev = View(previous,'wrist').top()
    im = View(current,'wrist').top()
    diff = cv.absdiff(prev, im).max(2)>22
    found = find_gifts(im,tree,side)
    for gift in gifts:
        p,d,*_ = gift
        if np.linalg.norm(p-source)<.055:continue
        k = np.rint((p-XY[0,0])/GRID).astype(int)
        n = round(.4*d.mean()/GRID)
        patch = diff[tuple(slice(max(0,i-n),i+n) for i in k[::-1])]
        if patch.mean()>.32:
            print('NEIGHBOR changed', np.rint(p*1000).astype(int).tolist(), flush=True)
        elif d.max()>.141:
            # A stationary long box should not split when a glint appears at one end.
            found = [g for g in found if np.linalg.norm(g[0]-p)>.48*d.max()]+[gift]
    return found


def side_map(obs,side):''')
(d/'vision.py').write_text(s)
