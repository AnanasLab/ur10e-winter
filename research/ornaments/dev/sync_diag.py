from pathlib import Path
s=Path('dev/compare.py').read_text().replace('bot.corner','bot.rear').replace("'corner'","'rear'")
s=s.replace('    while e.tick/125', '''    checks=0
    while e.tick/125''').replace('        if isinstance(out,dict) or grab', '''        if phase=='check' and len(verify)>0 and sum(k!='star' for k,v,c in verify)>=int(os.getenv('CHECKS',99)):
            break
        if isinstance(out,dict) or grab''')
s=s.replace('        e.capture_enabled=', '''        if bot.rear is not None:
            shift=max(shift,np.linalg.norm(reference(e)['star'][:3,3]-star0))
        e.capture_enabled=''')
Path('dev/sync_test.py').write_text(s)
compile(s,'dev/sync_test.py','exec')
