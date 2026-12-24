from pathlib import Path
T=Path(__file__).resolve().parents[1]
v=T/'archive/v7';out=T/'archive/shade';out.mkdir(exist_ok=True)
for name in ['motion','agent']:(out/f'{name}.py').write_text((v/f'{name}.py').read_text())
s=(v/'vision.py').read_text()
a=s.index('    bg=np.median');b=s.index('    keep &= (X*side',a)
s=s[:a]+'''    # Balance the table and find the local colour of specular highlights.
    sample = a[::3,::3][X[::3,::3]*side >= 0]
    bg = np.median(sample, axis=0)
    gain = np.clip(np.array([74,90,106])/np.maximum(bg,1),.55,1.9)
    bg *= gain
    a *= gain
    white = np.percentile(sample,99.6,axis=0)*gain
    threshold = max(1.70*bg.mean(), .70*white.mean())
    spread = np.ptp(a / np.maximum(white,1), axis=2)
    grey = a.mean(2)
    fg = np.abs(a-grey[...,None]*bg/max(bg.mean(),1)).max(2)>7.8
    bright = grey>1.26*bg.mean()
    keep = (a.max(2)>.60*bg.max()) & ((grey<threshold)|(spread>.091))
'''+s[b:]
(out/'vision.py').write_text(s)
