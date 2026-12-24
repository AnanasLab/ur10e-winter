from pathlib import Path
f=Path('code/spheres.py');t=f.read_text()
t=t.replace('scores.append((peak-.68*lookup(im,uv+3.1*step)).mean(1))','''# Count arcs, not peak strength: a printed line inside the ball
        # should not outvote a long but lower-contrast exterior contour.
        outer=lookup(im,uv+3.1*step)
        arc=np.clip((peak-.12)*9,0,1)*np.clip((.19-outer)*9,0,1)
        scores.append(arc.mean(1))''').replace('threshold=.58','threshold=1.0').replace('s[i]<.27 or','s[i]<.48 or')
f.write_text(t)
f=Path('code/agent.py');t=f.read_text().replace('spheres(ev,.335)','spheres(ev,.79)').replace('r>.415','r>1.0').replace('if r>.26:snaps','if r>.66:snaps')
t=t.replace('from motion import blocked,fk','from motion import blocked,fk,safe')
t=t.replace('if not (yield from self.lift(plan,\'lift\')):return','''if not (yield from self.lift(plan,'lift',h)):return
                put[2]=self.w/2''')
t=t.replace('def lift(self,plan,label):','def lift(self,plan,label,landing=None):').replace('''            if i>=4 and abs(self.o['gripper_width']-self.w)>.004:
                self.failed.append(self.p)
                for back in [*u[7-i::-1],rest]:yield from self.go(back,v)
                return False''','''            if i==4:
                # Pads compress ~1 mm; adjacent catalogue sizes differ by 5.
                # Change size only for a regrasp, with the pickup and landing
                # tool parallel: an offset from the table then cancels out.
                actual=self.o['gripper_width']+.0011
                size=.005*round(actual/.005)
                ok=.044<size<.096 and abs(actual-size)<.0019
                if size!=round(self.w,3):
                    ok=ok and landing is not None and abs(size-self.w)<.0051
                    if ok:
                        ok=safe([u[-1],*u[::-1],*landing,landing[-1]],
                                [v]+[size]*8+[self.w+.025])
                if not ok:
                    self.failed.append(self.p)
                    for back in [*u[::-1],rest]:yield from self.go(back,v)
                    return False
                self.w=size''')
f.write_text(t)
f=Path('code/hang.py');t=f.read_text().replace('if confidence>0 and (outer or low): c-=2.2','''if confidence>0 and (outer or low): c-=2.2
                if confidence>0 and outer and cup[2]<.35: c-=1.''')
f.write_text(t)
