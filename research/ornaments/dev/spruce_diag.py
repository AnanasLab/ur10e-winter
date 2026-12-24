from pathlib import Path
f=Path('dev/watch.py');s=f.read_text();i=s.index('    while e.tick/125')
s=s[:i]+'''    star0=R['star'][:3,3].copy(); shift=0; verify=[]; seen=[]; last=''; tested=False
'''+s[i:]
s=s.replace('            if phase in ["lift0","take0"]:', '''            if bot.corner is not None:
                shift=max(shift,np.linalg.norm(R['star'][:3,3]-star0))
            if phase in ('check','starcheck') and phase!=last:
                print('visual',phase,k,'scores',np.round(bot.scores,2).tolist(),'contact',list(task.active),'available',[(index(pt),round(score,2)) for pt,score in bot.cups],flush=True)
                verify.append((k if phase=='check' else 'star',bool(min(bot.scores)>.31), (k if phase=='check' else 'star') in task.active))
            if phase=='star0' and not tested:
                tested=True;print('star route',fmt(fk(out[0])[0][0,:,3]),flush=True)
            if phase=='seen':seen.append(k)
            last=phase
            if phase in ["lift0","take0"]:''')
s=s.replace('    print("result",arg,', '''    print('summary',arg,'corner',bot.corner,'star_motion_mm_if_skipped',round(1000*shift,2),'lifted',seen,'verdicts',verify,flush=True)
    print("result",arg,''')
s=s.replace('    for arg in sys.argv[2:]:run(e,arg,sys.argv[1])', '''    for arg in sys.argv[2:]:
        run(e,arg,sys.argv[1])''')
compile(s,'dev/compare.py','exec');Path('dev/compare.py').write_text(s)
