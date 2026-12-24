"""Post-run diagrams for the two diagnostic episodes only; never imported by the participant."""
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from ast import literal_eval
import re, json, pickle
import numpy as np
from sorbonne.festive import outline, COM
from vision import View,treetop

T=Path(__file__).resolve().parents[1]
E=T/'evidence'; B='batchfinal'
FONT='/usr/share/fonts/truetype/dejavu/DejaVuSans'
NIGHT='#112f36';PAPER='#fafaf5';PALE='#617476';GREEN='#116249';MINT='#89D4B2';RED='#a04020';ORANGE='#f5b355';BLUE='#226685';GREY='#96a7a7'
def font(n,bold=False): return ImageFont.truetype(FONT+('-Bold' if bold else '')+'.ttf',n)
def text(dr,xy,words,size=21,ink=NIGHT,bold=False,anchor='lm'):
    dr.text(xy,str(words),fill=ink,font=font(size,bold),anchor=anchor)
def circle(dr,p,r,color=None,line=None,w=1):
    x,y=p; dr.ellipse((x-r,y-r,x+r,y+r),fill=color,outline=line,width=w)
def saved(seed,j):
    with open(T/'tests'/B/str(seed)/(str(j)+'.pkl'),'rb') as f:return pickle.load(f)
def dists(a):
    origin=a['eval'][-1][-1]
    local=np.array([origin[:3,:3].T@(m[:3,3]-origin[:3,3]) for k,s,m in a['eval'][:-1]])
    return np.hypot(*local[:,:2].T)*1000,(local[:,2]+COM)*1000

def diagnostics(seed):
    event=(T/'runs'/(B+'.log')).read_text().split(f'SEED {seed} ')[-1].split('SEED ')[0]
    end=re.search(r"RESULT (\d+) (\d+) (\w+) ([.\d]+) (\[.*\]) sim ([.\d]+)",event)
    if not end:raise ValueError('unfinished '+str(seed))
    _,score,status,tilt,items,time=end.groups();numbered=[int(q[4:]) for q in literal_eval(items)]
    steps=[];j=0;plans=[]
    for line in event.splitlines():
        if line.startswith(('SCAN','PLAN')):j+=1
        if line.startswith('PLAN'):plans.append((j,line,[]))
        elif plans and line.startswith(('TRACK','NEIGHBOR','UNKNOWN','RETRY','EVENTS')):plans[-1][2].append(line)
    for j,line,msg in plans:
        before=saved(seed,j-1);after=saved(seed,j);uv=np.array(literal_eval(re.findall(r'\[[^]]+\]',line)[0]))
        pa,pb=[np.array([t[:2,3] for k,d,t in a['eval']])*1000 for a in (before,after)]
        g=int(np.argmin(np.linalg.norm(pa[:-1]-uv,axis=1)));dist,z=dists(after)
        radial=float(dist[g]);move=np.linalg.norm(pb-pa,axis=1);last=next((x for x in reversed(msg) if x.startswith(('RETRY','TRACK','UNKNOWN'))),'')
        seen=re.match(r'(TRACK|RETRY) \d+ \[.*?\] (\d+)',last)
        step=dict(snapshot=j,sim_time=round(after['obs']['time'],2),gift=g+1,form=after['eval'][g][0],radius_mm=round(radial,1),height_mm=round(float(z[g]),1),
              measured_mm=int(seen[2]) if seen else None,state=last.split()[0] if last else '—',other_shift_mm={str(k+1):round(float(m),1) for k,m in enumerate(move[:-1]) if k!=g and m>=2},
              base_shift_mm=round(float(move[-1]),1),estimate_xy_mm=np.round(treetop(after['obs'])*1000,1).tolist(),events=msg)
        steps.append(step)
    print(seed,score,numbered,tilt,[(r['gift'],r['radius_mm'],r['measured_mm'],r['other_shift_mm'])for r in steps])
    final=saved(seed,j);rad,h=dists(final)
    return dict(seed=seed,counted=numbered,score=int(score),max_tilt_deg=float(tilt),stop_s=float(time),status=status,steps=steps,
                last_snapshot=j,final_radius_mm=rad.round(1).tolist(),height_mm=h.round(1).tolist())

def table(image,position,a,offset,heading,counted=None,initial=None):
    # The XY axes follow the wrist view. Draw only the actual final footprints,
    # not a guessed trajectory, and mark centres separately from their edges.
    left,top=position; w,h=1440,564; dr=ImageDraw.Draw(image)
    def screen(v):return (np.round(np.array([left+w/2,top+h/2])+np.array(v)*1000)).astype(int)
    dr.rounded_rectangle((left,top,left+w,top+h),radius=20,fill='#edf1ec',outline='#cbd8d3',width=2)
    for x in range(-600,601,100):dr.line((left+w/2+x,top+18,left+w/2+x,top+h-18),fill='#dee7e1',width=1)
    for y in range(-200,201,100):dr.line((left+18,top+h/2+y,left+w-18,top+h/2+y),fill='#dee7e1',width=1)
    t=screen(a['eval'][-1][-1][:2,3]);circle(dr,t,150,'#d7e9dc')
    if initial is not None:
        for (f,d,b),(_,_,v) in zip(initial['eval'][:-1],a['eval'][:-1]):
            c=screen(b[:2,3]);q=screen(v[:2,3]);l=np.linalg.norm(q-c)
            if l<38:continue
            for u in np.arange(0,l-20,14):
                k=c+(q-c)*u/l;dr.line((tuple(k),tuple(k+(q-c)*7/l)),fill='#88a299',width=3)
            circle(dr,c,7,PAPER,'#688680',3)
    for i,(k,d,v) in enumerate(a['eval'][:-1],1):
        pts=outline(k,tuple(d))@v[:2,:2].T+v[:2,3]
        ok=counted and i in counted
        col,ink=('#8dcfae',GREEN) if ok else (('#f9d99d',RED) if counted is not None else ('#cbdfe8',BLUE))
        dr.polygon(list(map(tuple,screen(pts))),fill=col,outline=ink,width=3)
    for u in np.arange(0,359,9):dr.arc((t[0]-150,t[1]-150,t[0]+150,t[1]+150),u,u+6,fill=GREEN,width=3)
    circle(dr,t,74,NIGHT);text(dr,t,'ствол',20,PAPER,True,'mm')
    for i,(k,d,v) in enumerate(a['eval'][:-1],1):
        c=screen(v[:2,3]);ink=GREEN if counted and i in counted else RED if counted is not None else BLUE
        circle(dr,c,16,ink);text(dr,c,i,20,'white',True,'mm')
    text(dr,(left,top-34),heading,26,NIGHT,True)
    text(dr,(left+w,top-34),offset,22,PALE,False,'rm')

def plate(result):
    seed=result['seed'];first=saved(seed,0);last=saved(seed,result['last_snapshot']);n=result['score']
    img=Image.new('RGB',(1520,1460),PAPER);dr=ImageDraw.Draw(img)
    table(img,(40,80),first,f'Контрольная сцена {seed}   /   исходные центры','До первого хода')
    table(img,(40,734),last,'Физика Isaac   /   вид сверху   /   сетка 100 мм',f'После отхода   ·   итог контроля {n}/7',result['counted'],first)
    y=1343
    for x,c,l in [(40,GREEN,'зачтено'),(295,RED,'не зачтено'),(580,GREY,'исходный центр')]:
        circle(dr,(x+13,y),10,c);text(dr,(x+38,y),l,22)
    text(dr,(1480,y),'Зелёный пунктир — радиус 150 мм',22,GREEN,True,'rm')
    text(dr,(40,1410),'Расстояние до оси, мм:',21,PALE)
    for i,v in enumerate(result['final_radius_mm'],1):
        text(dr,(355+(i-1)*164,1410),f'№{i}   {v:.0f}',21,GREEN if i in result['counted'] else RED,True)
    img.save(E/f'layout-{seed}.png',optimize=True)

def photos():
    a,b=[saved(125,j) for j in (3,4)];old,new=a['obs'],b['obs'];img=Image.new('RGB',(1504,1235),PAPER);dr=ImageDraw.Draw(img)
    for i,o in enumerate([old,new]):
        x=36+i*724
        text(dr,(x,47),'До сдвига' if not i else 'После отхода',30,NIGHT,True)
        text(dr,(x+708,47),f"{o['time']:.1f} с",23,PALE,False,'rm')
        top=View(o,'wrist').top();pos=(x,85)
        img.paste(Image.fromarray(top[:,302:]).resize((708,550),Image.Resampling.LANCZOS),pos)
        v=View(o,'left');im=Image.fromarray(v.im).crop((462,305,922,619)).resize((708,483),Image.Resampling.LANCZOS)
        img.paste(im,(x,693))
        for yy,l in [(85,'wrist   /   над столом'),(693,'left   /   у основания')]:
            dr.rectangle((x,yy,x+260,yy+40),fill=NIGHT);text(dr,(x+14,yy+20),l,19,PAPER,True)
    text(dr,(36,665),'Камера кисти: красная коробка №7 с золотой лентой скрылась под кроной.',22,NIGHT,True)
    text(dr,(36,1204),'Боковая камера: коробка остаётся видна. Оценка агента — 151 мм; проверка по физике — 154 мм.',22,NIGHT,True)
    img.save(E/'recheck.jpg',quality=93,subsampling=0,optimize=True)

if __name__=='__main__':
    import sys
    photos()
    results=[diagnostics(i) for i in list(map(int,sys.argv[1:])) or [125,122]]
    for x in results:plate(x)
    if len(results)==2:(E/'diagnostics.json').write_text(json.dumps(results,ensure_ascii=False,indent=2)+'\n')
