from pathlib import Path
T=Path(__file__).resolve().parents[1]
v=T/'archive/v6';d=T/'archive/v7'
s=(v/'agent.py').read_text().replace('changes, locate','changes, locate, recheck')
s=s.replace('lead=np.clip(.031+.34*min(.117,sz.mean()),.052,.072)\n        if fill>.90 and sz.min()>.093:lead+=.006\n        if fill<.58:lead-=.006','''lead=np.clip(.5*sz.mean()+.013,.051,.073)
        lead+=.016*np.clip((fill-.8)*2,-.55,.23)
        if sz.max()>.148:lead=np.clip(.5*sz.min()+.024,.058,.071)''')
s=s.replace('-.038*max(0,.95-fill),lead-.020','-.030*max(0,.95-fill),lead-.018')
s=s.replace('+.255*(1-approach)+.003*abs(turn)','+.37*(1-approach)+.004*abs(turn)').replace('+.23*max(0,sz.max()/sz.min()-1.53)','+.32*max(0,sz.max()/sz.min()-1.53)')
s=s.replace('m > -.006','m > -.003').replace('dest>-.006','dest>-.004')
s=s.replace('if it>=94:return saved','if it>=95:return saved').replace('range(110)','range(135)').replace('if len(gifts)<3 or it>=80','if len(gifts)<3 or it>=70')
s=s.replace('            found = look(o,new,side)','            found = recheck(previous,o,new,side,gifts,p)')
s=s.replace('for i,(p,r,s) in enumerate(tracks + [(goal,radius,side)]):','for i,(p,r,s,observed) in enumerate(tracks + [(goal,radius,side,True)]):')
s=s.replace('        x = locate(mask,guess,r,revised,.036 if last else .031)','''        # Do not let an occluded hypothesis acquire a neighbour's contour later.
        x = locate(mask,guess,r,revised,.036 if last else .031) if observed else None
        seen = x is not None''').replace('revised.append((x,r,s))','revised.append((x,r,s,seen if last else observed))')
s=s.replace('for p,r,s in tracks','for p,r,*_ in tracks')
s=s.replace('            if norm(new-tree)>.034:return\n            tried.append(p)\n            gifts,tree = found,new','''            moved = norm(new-tree)
            tried.append(p)
            gifts,tree = found,new
            if moved>.024:
                # Large translation or tilt: no more pressure from this side.
                o = await fresh(env,q[-1])
                check = treetop(o) if o else None
                if check is None or moved>.055 or norm(check-tree)>.005:return
                tree = check
                break''')
(d/'agent.py').write_text(s)
m=(v/'motion.py').read_text();i=m.index('def slopes');j=m.index('def seek')
m=m[:i]+'''def slopes(point,d,side,end):
    # Sample normals around the neutral orientation and the direction toward
    # the centre of the reachable area. Angles in radians; both wrist flips.
    if end:
        x = np.array([-d[1],d[0]])
        roll = np.clip((point-[side*.455,.014])@x/.34,-.36,.36)
        nominal = [(p,r) for r in (0.,roll) for p in (.64,.76,.55)]
        grid = [(p,r) for p in (.68,.84,.57,.91,.76) for r in (.19,-.19,.33,-.33,.46,-.46)]
    else:
        p,t = bounds(point,d,side)
        nominal = [(p,t),(-.21,0.),(.12,0.),(-.43,0.),(p-.165,t),(.22,t),(-.52,t),(-.63,0.)]
        grid = [(b,r) for b in (-.38,-.55,-.71,.12) for r in (.17,-.17,.33,-.33)]
    return np.array(nominal+grid)


'''+m[j:]
(d/'motion.py').write_text(m)
