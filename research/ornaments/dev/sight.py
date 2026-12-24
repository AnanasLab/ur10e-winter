from pathlib import Path
f=Path('code/vision.py');s=f.read_text()
s=s.replace('    scores=[]\n    for c in views:\n        v,off=c.crop(candidates[::8],145)','''    scores={}
    for c in views:
        v,off=c.crop(candidates[::8],145)''')
s=s.replace('        scores.append((lookup(gold,uv(inside))-lookup(gold,uv(outside))+lookup(edges,uv(outline))).mean(1))\n    return candidates[np.argmax(np.sum(scores,axis=0))]', '''        colour = lookup(gold, uv(inside)) - lookup(gold, uv(outside))
        scores[c.name] = (lookup(edges, uv(outline)) + .5 * colour).mean(1)
    # The moving views may clip the leader at the frame boundary. Only
    # use them to refine a match supported by both fixed views.
    if not {'left','right'} <= scores.keys():
        return None
    total = sum(v if k in ('left','right') else .3*v for k,v in scores.items())
    j = total.argmax()
    if min(scores['left'][j], scores['right'][j]) < .48:
        return None
    return candidates[j]''')
s=s.replace('    q=x[np.argmax(s)]','    if s.max() < 1.45:\n        return None\n    q=x[np.argmax(s)]').replace('        q=poses[star_score(maps,poses,step>.003).argmax()]','        matches = star_score(maps,poses,step>.003)\n        q = poses[matches.argmax()]\n    if matches.max() < 1.7:\n        return None')
f.write_text(s)
f=Path('code/agent.py');s=f.read_text().replace("self.empty=views;self.top=crown(views);self.cups=sockets(views,self.top)","self.empty=views;self.top=crown(views)\n        if self.top is None:return\n        self.cups=sockets(views,self.top)").replace('        p,a=find_star(views)','        pose=find_star(views)\n        if pose is None:return\n        p,a=pose');f.write_text(s)
