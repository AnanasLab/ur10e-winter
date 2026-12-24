from pathlib import Path
f=Path("project/agent.py");s=f.read_text()
s=s.replace("self.base=self.body=None\n\n    def attempts", "self.base=self.body=None;self.confirmed=[];self.moves=0\n\n    def attempts")
a=s.index("        if bases:")
b=s.index("    async def build",a)
s=s[:a]+"""        carry=self.towers+([self.base.xy] if self.base else [])
        if bases:
            for b in bases:
                for p in targets:
                    if not p.up:continue
                    m=self.plan(p,parts,self.towers,b)
                    if m:return m,b
            for p in targets:
                if p.up:continue
                m=self.plan(p,parts,carry)
                if m:return m,None
        pool=targets if bases else [p for p in ordered if p.f==\"base\"]
        if not bases:
            for p in pool:
                m=self.plan(p,parts,carry)
                if m:return m,None
        # When a direct approach is blocked, change the grasp at a staging site.
        for p in pool:
            if p.up and abs(p.c[0])<400 and abs(p.c[1])<155:continue
            m=self.plan(p,parts,carry,relocate=True)
            if m:return m,None
        if not self.base:
            for b in bases:
                if abs(b.c[0])>400 or abs(b.c[1])>145:
                    m=self.plan(b,parts,carry)
                    if m:return m,None

"""+s[b:]
s=s.replace("while bot.o[\x27time\x27]<398:", "while bot.o[\x27time\x27]<394 and self.moves<8:")
s=s.replace("            if not bot.execute(m):", "            if not bot.execute(m):")
s=s.replace("            if not await bot.execute(m):", "            self.moves+=1\n            if not await bot.execute(m):")
s=s.replace("self.failed.append((m.p.f,m.p.xy));print(\x27no grip\x27)","self.failed.append((m.p.f,m.p.xy));print(\x27no grip\x27)\n                cams=await bot.fresh();continue")
s=s.replace("                    if m.p.f==\x27scarf\x27:self.base=b;self.body=m.p", "                    self.moves=0\n                    if m.p.f==\x27scarf\x27:self.base=b;self.body=(m.p.f,pred,m.r)")
s=s.replace("                        self.towers.append(b.xy);", "                        self.confirmed.append((m.p.f,pred,m.r))\n                        self.towers.append(b.xy);")
s=s.replace("print(\x27not seated\x27);self.failed.append((m.p.f,m.p.xy))", "print(\x27not seated\x27);self.failed.append((m.p.f,m.p.xy))\n                    if self.body:\n                        d=check(cams,*self.body)\n                        if not d or np.linalg.norm(d[0])>4.5 or d[1]<.5:\n                            self.towers.append(b.xy);self.base=self.body=None")
s=s.replace("\nasync def run(env):", """
        if self.confirmed:
            cams=await bot.fresh(.5)
            print(\"final\",[check(cams,*t) for t in self.confirmed])

async def run(env):""")
f.write_text(s)
