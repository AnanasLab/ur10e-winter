from pathlib import Path
D=Path("work")
def update(name,edits):
    p=D/f"{name}.py";s=p.read_text()
    for src,dst in edits:
        assert src in s,src;s=s.replace(src,dst)
    p.write_text(s)
update("arm",[("def times(q):","def times(q, slow=False):"),("    dt = np.maximum.reduce((2.08 * d, np.sqrt(2.4 * d), 4.15 * dist, np.full(len(d), 0.12)))", """    # Maxima for a cubic over T: 1.5 * delta / T; 6 * delta / T².
    rate, accel, tcp = (0.172, 1.76, 0.075) if slow else (1.5/2.08, 2.5, 1.5/4.15)
    dt = np.maximum.reduce((1.5*d/rate, np.sqrt(6*d/accel), 1.5*dist/tcp, np.full(len(d), 0.12)))""")])
update("plan",[("def endpoints(p, sites, z, relocate=False):","def endpoints(p, sites, z, relocate=False, floor=2.2):"),("p.c[2] - 2.2 - low","p.c[2] - floor - low"),("np.maximum(h, 3.8 + 13.5", "np.maximum(h, max(3.8,floor) + 13.5"),("def __init__(self):\n        self.guard = Guard()", """def __init__(self, slow=False):
        self.floor = 7.5 if slow else 2.2
        self.guard = Guard(tcp_limit=0.08,stand_margin=0.005,self_margin=0.007) if slow else Guard()"""),("candidates = endpoints(p, sites, z, relocate)","candidates = endpoints(p, sites, z, relocate, self.floor)")])
update("agent",[("self.env = env", "self.env = env\n        self.slow = False"),("or self.o[\"gripper_width\"] is None:","or self.o[\"gripper_width\"] is None or not np.isfinite(self.o[\"gripper_width\"]):"),("dt = times(pts)","dt = times(pts, self.slow)"),("            if not any(w in result[\"reason\"] for w in [\"Speed\", \"Stop at\"]):", """            reason = result[\"reason\"]
            if not self.slow and (reason.startswith(\"Speed\") or reason == \"Outside stand dynamics\"):
                # Nothing executed. Reobserve and replan the whole transfer with
                # stricter dynamics and clearance instead of repeating a rejected move.
                self.slow = True
                break
            if not reason.startswith((\"Speed\", \"Stop at\")):"""),("self.plan = Planner().plan", "self.planner = Planner()"),("    def attempts(self, p):", """    @property
    def plan(self):
        return self.planner.plan

    def attempts(self, p):"""),("            self.moves += 1\n            held = await bot.execute(m)\n            cams = await bot.fresh()", """            slow = bot.slow
            if slow and bot.o[\"time\"] + times(m.q, True)[-1] + 18 > 420:
                break
            self.moves += 1
            held = await bot.execute(m)
            cams = await bot.fresh()
            if slow != bot.slow:
                self.planner.guard.close()
                self.planner = Planner(bot.slow)
                continue""")])
