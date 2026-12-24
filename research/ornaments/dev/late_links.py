"""Independent read of completed Isaac contacts. Relate later events to verified toys."""
from pathlib import Path
import csv, json, sys, collections
from motion import LINKS
from audit import load, write
from checkpoints import moments
from carries import measure
from series_ids import sets


def events(series,ids=None):
    prefix=series.prefix
    if not ids:
        checks=list(csv.DictReader((series.path/'after-release.csv').open()))
        moves=list(csv.DictReader((series.path/'carries.csv').open()))
    else:
        moves=[item for i in ids for item in measure(i,prefix)[0]]
        checks=[row for i in ids for row in moments(prefix,i,moves)]
    rigid={x[0] for x in LINKS}
    for i in ids or series.seeds:
        p=Path(f'runs/{prefix}-{i}/0')
        assert (p.parent/'summary.json').exists()
        scored=load(p/'result.json'); c=load(p/'contacts.json')
        for r in checks:
            if int(r['seed'])!=i or not int(r['reconstructed']) or not int(r['at_read2']):continue
            k=r['object']; read=float(r['read2_s']);o=float(r['open_s'])
            cup='leader' if k=='star' else next(v['closest_hanger'] for v in moves if int(v['seed'])==i and v['ball']==k and float(v['opening_s'])==o)
            # Fixed window: starts strictly after the second check. Only while the
            # original toy remains at its target; end at first loss > .04 s.
            lost=None
            all_events=[(t/500,e) for t,e,j in scored['events_500hz'] if j==k and t/500>read]
            for j,(t,event) in enumerate(all_events):
                if event=='lost' and (j+1==len(all_events) or all_events[j+1][0]-t>.040001):
                    lost=t;break
            # tick is an 8ms packet covering four substeps; count packets
            # containing a loss even when the last substep follows it.
            end=min(scored['stop_tick'],round(lost*500+3)//4 if lost else scored['stop_tick'])
            hits=[]
            for ev in c:
                if not read*125<ev['tick']<=end:continue
                a,b=ev['pair']
                if a in (k,cup):x,y=a,b
                elif b in (k,cup):x,y=b,a
                else:continue
                tag='arm' if y in rigid else ('wire' if y.startswith('lead_') else None)
                if tag:hits.append((ev['tick'],tag,x,y,int(ev['allowed'])))
            flags=collections.Counter(h[1] for h in hits)
            yield dict(seed=i,object=k,open_s=o,second_check_s=read,target=cup,last_packet_s=end/125,
                       first_long_loss_s=lost,arm_records=flags['arm'],cable_records=flags['wire'],
                       earliest_s=min((h[0]/125 for h in hits),default=None),
                       pairs=';'.join(sorted(set(x+'/'+y for _,_,x,y,_ in hits))),
                       counted=int(r['counted']))


def note():
    from assemble import rows, add
    a=rows('late-links'); count=lambda name:sum(int(r[name])>0 for r in a)
    touched=[r for r in a if r['pairs']]
    return f'''**Касания после проверки.** Для {len(a)} установок с контактом в момент второго чтения в журнале найдено {len(touched)} случаев, когда при дальнейшей работе рука или кабель касались игрушки либо её подвеса. Со звеньями руки — {count('arm_records')}, с кабелем — {count('cable_records')}, возможны пересечения. Без зачёта из них: {len(touched)-add(touched,'counted')}. Это совпадение событий, не доказательство причины потери.

[Поздние касания](report/late-links.csv) — записи `contacts.json` после второго чтения до остановки или до первого разрыва дольше 40 мс включительно, с точностью до пакета 8 мс. Порог нужен только для анализа: судья учитывает и более короткие разрывы. Для шара рассматривается ближайшая в момент подачи чашка, для звезды — центральная ветка.'''

if __name__=='__main__':
    ids=list(map(int,sys.argv[1:])); a=list(events(sets['release'],ids))
    for r in a:
        if r['pairs'] or not r['counted']:print(*r.values())
    if not ids:
        write(Path('report/late-links.csv'),a); print(note())
