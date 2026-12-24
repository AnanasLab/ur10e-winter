"""One-frame check, not a contact or persistence measurement. Images from standing.py."""
from collections import Counter
from standing_view import *
from light import lights
from agent import seated
for mode in ('normal','dim','warm','soft'):
    n = Counter()
    for i in range(12):
        cams, lab = load(i)
        lights(cams, mode)
        for j in (2,5,8,10,12):
            g,b,t = lab[j-1]; f,c,r = lab[j]
            seat = 44 if f == 'scarf' else 42
            pin = (b-t[:,2]*HEIGHT[g]) + t[:,2]*(seat+10)
            local = r.T@(pin-c) + [0,0,HEIGHT[f]]
            inside = np.linalg.norm(local[:2]) <= 4.65 and 0 < local[2] < 11 and r[2,2] > 0
            # Nominal x/y at support axis and expected yaw; previous tilt is not provided to check().
            pred = np.r_[b[:2],HEIGHT[f]+(44 if f=='scarf' else 86)]
            d = check(cams,f,pred,rz(np.arctan2(r[1,0],r[0,0])))
            hit = bool(seated(d))
            n['TP' if inside and hit else 'FN' if inside else 'FP' if hit else 'TN'] += 1
            if hit != inside:print(mode,i,j,f,'in bore',bool(inside), 'pin local', local.round(1), 'estimate',d)
    print(mode,dict(n))
