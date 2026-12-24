from pathlib import Path
f=Path('code/hang.py');t=f.read_text().replace('pts=np.stack([x,y,z],1);end=pts-R@eye-Z*.00075','''# Large spheres have little magnetic capture range. Aim flush,
    # keeping a small standoff for the lighter, more mobile ones.
    gap=np.clip((.075-w)*.025,0,.00075)
    pts=np.stack([x,y,z],1);end=pts-R@eye-Z*gap''')
t=t.replace('cost+=np.max(abs(Q[1]-(NORTH if far else q0)),axis=1)*.34','''cost+=np.max(abs(Q[1]-(NORTH if far else q0)),axis=1)*.34
    if far:
        # Prefer shorter wrist rotations on the last leg; avoid turning
        # the hand over in the vicinity of the lower branches.
        cost+=np.maximum(0,abs(Q[1,:,5]-NORTH[5])-1.3)*1.5''')
f.write_text(t)
f=Path('code/agent.py');t=f.read_text().replace('if size!=round(self.w,3):','if abs(size-self.w)>.001:').replace('if self.o[\'time\']>370:return',"if self.o['time']>370:return").replace('if held and abs(o[\'gripper_width\']-self.w)>.006:raise Stop', '''if held and abs(o['gripper_width']-self.w)>.005:raise Stop''')
t=t.replace("        for i,q in enumerate(path):\n            self.phase=f'dock{i}'", """        for i,q in enumerate(path):
            if i==0 and bridge and abs(q[5]-bridge[-1][5])>1.55:
                yield from self.go((q+bridge[-1])*.5,0,True)
            self.phase=f'dock{i}'""")
f.write_text(t)
