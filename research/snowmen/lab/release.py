"""Map sequential successful commands to Robot.execute's state machine. No simulation access."""
from audit import read,OUT, S
import csv,json

def actions(d):
    # Only complete transactions can be decoded. Avoid guessing if a command was rejected.
    seq=d['timeline']; i=0; result=[]
    if any(status!='succeeded' for _,_,_,status,_ in seq):return []
    while i<len(seq):
        # A run can end on a gripper error or at the time limit. Do not assign
        # a non-existent release to a partial cycle.
        if len(seq)-i<5 or (seq[i+3][2]=='arm' and len(seq)-i<6): break
        start=i
        def get(channel):
            nonlocal i
            assert i<len(seq) and seq[i][2]==channel,(d['seed'],i,seq[i:i+1]);v=seq[i];i+=1;return v
        opened=get('gripper'); approach=get('arm'); close=get('gripper')
        carried=seq[i][2]=='arm'; transfer=get('arm') if carried else None
        release=get('gripper'); retreat=get('arm'); idx=len(result)+1
        result.append(dict(seed=d['seed'],move=idx,cmd_first=start+1,cmd_last=i,start_s=opened[0],close_s=close[1],contact=close[-1]=='contact',carried_command=carried,open_start_s=release[0],open_end_s=release[1],retreated_s=retreat[1]))
    return result

def release(d,ms):
    rows=[]
    for key,t in sorted(d['completed_s'].items(),key=lambda x:x[1]):
        # Attribute a join to a release only if it occurs in the command period at the destination.
        options=[m for m in ms if m['carried_command'] and m['close_s']<t<=m['retreated_s']]
        if len(options)!=1:continue
        m=options[0]; ret=m['retreated_s']; op=m['open_end_s'];stop=d['stop_s'];
        rows.append(dict(seed=d['seed'],base=key,move=m['move'],joined_s=t,open_start_s=m['open_start_s'],open_end_s=op,retreated_s=ret,stop_s=stop,check_end_s=round(stop+2,3),continued_after_open_s=round(stop+2-max(op,t),3),continued_after_retreat_s=round(stop+2-ret,3),lost_before=d['breaks_by_counted'][key]))
    return rows

def collect(a,save=False):
    moves=[];rels=[]
    for d in a['results']:
        m=actions(d);moves.extend(m);rels.extend(release(d,m))
    if save:
        for name,rows in [('actions',moves),('release',rels)]:
            if not rows:
                (OUT/(name+'.csv')).write_text(''); continue
            with (OUT/(name+'.csv')).open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    return moves,rels
if __name__=='__main__':
    a=read(True);ms,r=collect(a,len(a['results'])==len(a['preselected']))
    print(len(ms),'moves',len(r),'retained stacks')
    for j in r:print(*j.values())
    for m in ms:
        if not m['carried_command']:print('no transfer',m)
