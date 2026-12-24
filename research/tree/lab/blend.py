from pathlib import Path
T=Path(__file__).resolve().parents[1]
v=T/'archive/shade';out=T/'archive/blend';out.mkdir(exist_ok=True)
for name in ['motion','agent']:(out/f'{name}.py').write_text((v/f'{name}.py').read_text())
s=(v/'vision.py').read_text().replace('a[::3,::3][X[::3,::3]', 'a[::4,::4][X[::4,::4]').replace('74,90,106','74,89,105').replace('1.9)','1.9)**.7')
s=s.replace('    threshold = max(1.70*bg.mean(), .70*white.mean())\n    spread = np.ptp(a / np.maximum(white,1), axis=2)', '''    # Correct for cast in specular reflections; only if a highlight is present.
    neutral = white/white.mean() if white.min()>1.45*bg.mean() else np.ones(3)
    white_spread = np.ptp(a/neutral,axis=2)''').replace('((grey<threshold)|(spread>.091))','((grey < 1.84*bg.mean())|(white_spread>15))\n    keep &= (a.min(2) < 2.32*bg.mean()) | (white_spread>20)')
(out/'vision.py').write_text(s)
