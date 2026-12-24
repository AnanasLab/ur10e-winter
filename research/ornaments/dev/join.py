from pathlib import Path
D=Path('code');p=D/'agent.py'
s=Path('dev/berries/agent.py').read_text().replace('cap,AZ,INSPECT','cap,AZ,INSPECT,drop,EAST,NORTH')
s=s.replace('snaps=[];start=views[0].time','snaps=[];start=views[0].time;hints=[]').replace('snaps.append([p for p,s in spheres(ev,.46)])','''found=spheres(ev,.335)
                hints.extend(p for p,r in found if p[1]>.08)
                snaps.append([p for p,r in found if r>.415])''')
s=s.replace('for pt in snaps[-1] if snaps else []:', '''if site is None:self.hints=hints
        seeds=[pt for frame in snaps[-4:][::-1] for pt in frame]
        for pt in seeds:
            if any(np.linalg.norm(pt[:2]-p[:2])<p[2]+pt[2]-.008 for p,_,_ in estimates):continue''')
s=s.replace('if len(ps)<3:continue','if len(ps)<(4 if site is None else 3):continue').replace('aa,ss,_=pole(views,pt)','''if span>.004:aa,ss=AZ,0.
            else:aa,ss,_=pole(views,pt)''')
s=s.replace('if clearance(p,others,direction(a) if direct else None)<.015 or p[1]<-.226:continue','if clearance(p,others,direction(a) if direct else None)<.014:continue')
s=s.replace('s,not direct)','s,not direct)').replace('                put=station(p,others)\n                if clearance(put,others,direction(AZ))<.034:continue', '''                # Low confidence detections still count as obstacles on landing.
                near=others+[q for q in self.hints if np.linalg.norm(p-q)>p[2]+q[2]-.012]
                put=station(p,near)
                if clearance(put,near,direction(AZ))<.025:continue''')
s=s[:s.index('                second=grab')]+'''                h=drop(put,w,plan)
                if h is None:continue
                self.site=put
'''+s[s.index('                if not (yield from self.lift'):]
s=s.replace('0 if i<12 else w+.022','0 if i<12 else w+.025').replace('                for p,s,a in (yield from self.scan(put)):\n                    self.p=p', '''                for p,s,a in (yield from self.scan(put)):
                    yield rest,.075
                    self.p=p''')
s=s.replace('        self.cup,path=route','''        self.cup,bridge,path=route
        self.phase='around'
        for q in bridge:yield from self.go(q,0,True)''')
s=s.replace("        self.phase='home';yield from self.go(rest,w+.025)\n        ok=yield from self.verify(self.cup-(w/2+.008)*Z,w/2,'check')", """        self.phase='home'
        for q in bridge[::-1]:yield from self.go(q,w+.025)
        if not bridge:yield from self.go(rest,w+.025)
        ok=yield from self.verify(self.cup-(w/2+.008)*Z,w/2,'check',bool(bridge))
        if bridge:yield from self.go(rest,.075)""")
s=s.replace('def verify(self,p,r,phase):','def verify(self,p,r,phase,far=False):').replace('scores.append(occupied(self.empty,views,p,r))','scores.append(occupied(self.side if far else self.empty,views,p,r))').replace('self.phase=phase;yield rest,.075','self.phase=phase;yield EAST if far else rest,.075')
s=s.replace('        for _ in range(12):\n            if self.o[\'time\']>376 or not any(p[0]-self.top[0]>.05 for p,s in self.cups):return', '''        # Observe occluded sites from the transit pose before using them.
        self.side=None
        for _ in range(13):
            if self.o['time']>370:return
            if not self.cups:
                if self.side is not None or blocked(rest,.075,EAST,.075):return
                self.phase='home';yield from self.go(EAST,.075)
                self.side=yield from self.fresh()
                self.cups=sockets(self.empty+self.side[:2],self.top,True)
                yield from self.go(rest,.075)
                if not self.cups:return''')
p.write_text(s)
p=D/'magnets.py';s=Path('dev/berries/magnets.py').read_text().replace('def sockets(views,top):','def sockets(views,top,far=False):').replace('        if pt[0]<top[0]-.01:continue','''        angle=np.rad2deg(np.arctan2(*(pt-top)[1::-1]))
        if far:
            if not (75<angle<148 and pt[2]>.18):continue
        elif angle>60:continue''')
p.write_text(s)
