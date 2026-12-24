from pathlib import Path
D=Path('archive/v10');D.mkdir(exist_ok=True)
def get(key):return Path('archive/v9/'+key+'.py').read_text()
def put(key,t):return (D/(key+'.py')).write_text(t)
put('motion',get('motion'))
a=get('agent')
a=a.replace('        cost = (.27*dist', '''        # Narrow-end pushes of a long parcel tend to pivot at the corner.
        axial = c if sz[0]>sz[1] else s
        lever = np.clip(sz.max()/sz.min()-1.28, 0, 1)*np.clip((fill-.72)/.18, 0, 1)
        cost = (.27*dist''').replace('+ .32*edge)', '+ .50*edge + .46*lever*axial)')
a=a.replace('locate(maps[s],guess,r,revised,.034)', 'locate(maps[s],guess,r,revised,.046)')
a=a.replace("    if reply['status']=='rejected' and reply['reason'].lower()", "    if reply['status']=='rejected' and str(reply.get('reason')).lower()")
a=a.replace('''            previous = o
            try:
                o = await move(env,q)''','''            # Planning can take longer than the vision latency. Verify the starting
            # scene against the latest exposure, including the path to the trunk.
            previous = await fresh(env,q[0])
            check = treetop(previous) if previous else None
            if check is None or norm(check-tree)>.008:
                return
            try:
                if disturbed(o,previous,p,goal):
                    raise Stale
                o = await move(env,q)''')
a=a.replace('changed, patch','changed, patch, disturbed').replace('Rejected before execution, never a partial move.', 'Stale observation or rejection before execution, never a partial move.')
put('agent',a)
v=get('vision')
v=v.replace('''    others = [(p,d) for p,d,*_ in gifts if np.linalg.norm(p-source)>.055]
    for p,d in others:''','''    others = [g for g in gifts if np.linalg.norm(g[0]-source)>.055]
    for gift in others:
        p,d,*_ = gift''').replace('found.extend(g for g in gifts if g[0] is p)','found.append(gift)').replace('for q,d in others','for q,*_ in others')
v=v[:v.index('        if np.linalg.norm(p-source-t*route)')]+'''        if np.linalg.norm(p-source-t*route)>.125 or patch(diff,p,.036).mean()<.32:
            continue
        # Compare wrapping, allowing a cast from shade or a reflected light.
        a,b = [np.percentile(patch(img,x,.036),[25,50,75],axis=(0,1)) for img,x in ((prev,source),(im,p))]
        delta = a-b
        if np.mean(abs(delta-.75*delta.mean()))<28:
            candidates.append(p)
    return found, candidates[0] if len(candidates)==1 else None


def disturbed(a,b,p,goal):
    old,new = [View(o,'wrist').top() for o in (a,b)]
    diff = changed(old,new)
    return any(patch(diff,x,.066).mean()>.30 for x in np.linspace(p,goal,6))


'''+v[v.index('def side_map('):]
put('vision',v)
