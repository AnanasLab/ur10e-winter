"""Side-by-side time traces from *completed* Isaac scores, not inputs to the agent."""
from pathlib import Path
from audit import verify, load, write
from motion import INV
from PIL import Image,ImageDraw,ImageFont
import numpy as np
import json
from functools import lru_cache


def detail(seed,ball,cup,start,end,origin):
    p=Path(f'runs/proof-{seed}')
    assert load(p/'summary.json')['sha256']==verify('ornaments.zip')
    r=load(p/'0/result.json'); m=load(p/'0/manifest.json')
    assert r['status']=='finished' and ball not in r['counted']
    width=next(x['size'][0] for x in m['objects'] if x['name']==ball)
    results=[]; step={}
    for row in map(json.loads,(p/'0/steps.jsonl').open()):
        x=8*row['tick']-origin
        if x<start:continue
        if x>end:break
        body=INV@row['objects'][ball]['pose'];socket=INV@row['objects'][cup]['pose']
        delta=body[:3,3]+body[:3,2]*(width/2+.00788)-socket[:3,3]
        touching=lambda a,b:any(a in c and b in c for c in row['contacts'])
        step[x]=dict(delta_mm=round(1e3*float(np.linalg.norm(delta)),4),
                     sample_contact=int(touching(cup,ball)),forearm=int(touching('forearm_link',cup)),
                     cable=int(any(ball in c and any(k.startswith('lead_') for k in c) for c in row['contacts'])),
                     fir=int(touching('fir',ball)))
    ev={t*2-origin:action for t,action,name in r['events_500hz'] if name==ball};active=ev[max(k for k in ev if k<start)]=='joined'
    for x in range(start,end+1,2):
        if x in ev: active=ev[x]=='joined'
        d=dict(seed=seed,ball=ball,cup=cup,diameter_mm=round(1e3*width),t_ms=x+origin,local_ms=x,judge_contact=int(active),event=ev.get(x,''))
        d.update(step.get(x,dict.fromkeys(['delta_mm','sample_contact','forearm','cable','fir'],None)))
        results.append(d)
    return results


@lru_cache(None)
def font(s,b):return ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans'+('-Bold' if b else '')+'.ttf',s)

def figure():
    origin=load(Path('runs/proof-760/0/result.json'))['stop_tick']*8
    left=detail(760,'ball2','noel6',464,512,origin)
    right=detail(761,'ball3','noel0',-60,60,87700)
    write(Path('report/ruptures.csv'),left+right)
    assert [r['local_ms'] for r in left if not r['judge_contact']]==[484,486,490]
    assert all(r['sample_contact'] for r in left if r['sample_contact'] is not None)
    assert next(r['local_ms'] for r in right if r['event']=='lost')==0
    assert next(r['local_ms'] for r in right if r['forearm'])==4
    canvas=Image.new('RGB',(1744,724),'#f8fbfa');dr=ImageDraw.Draw(canvas)
    dark='#10292f'; ink='#203840';muted='#536d72';grey='#d6e3e3';blue='#2c62a0';green='#15836a';red='#ca4d30';gold='#fff1de'
    def label(x,y,msg,s=22,color=ink,b=False,anchor='lm',room=None):
        ft=font(s,b);w=dr.textlength(msg,font=ft)
        if room is not None:assert w<room,(msg,w)
        dr.text((x,y),msg,font=ft,anchor=anchor,fill=color)
    dr.rectangle((0,0,1744,86),fill=dark)
    label(30,43,'FIR   /   ИТОГОВЫЙ ZIP     •     Две причины потери очка',30,'#f5fff9',True,room=1130)
    label(1705,43,'Шаг судьи 2 мс  ·  шаг записи поз 8 мс',22,'#bbd2d3',False,'rm',room=560)
    for i,rs in enumerate([left,right]):
        off=864*i; l=off+181;h=off+818;ts=rs[0]['local_ms'];te=rs[-1]['local_ms']
        if i:dr.line((872,117,872,635),fill=grey,width=2)
        convert=lambda x:l+(h-l)*(x-ts)/(te-ts)
        xx=lambda r:convert(r['local_ms']); interval=8 if not i else 20
        s1='760    /    Шар 90 мм · два коротких разрыва' if not i else '761    /    Шар 65 мм · отрыв при новом подходе'
        s2='Время после финиша, мс' if not i else 'Время от отрыва на 87,700 с, мс'
        label(off+32,128,s1,25,ink,True,room=825)
        label(off+32,174,s2,21,muted)
        maximum=.40 if not i else 120
        vv=lambda y:474-170*y/maximum
        if i:dr.rectangle((convert(4),289,h,474),fill=gold)
        for x in range(ts,te+1,interval):
            v=convert(x);dr.line((v,210,v,475),fill=grey,width=2)
            label(v,506,str(x).replace('-','−'),20,muted,False,'mm')
        label(off+32,231,'Судья',21,ink,True);label(off+32,270,'125 Гц',20,muted)
        for r in rs[:-1]:
            a=xx(r);b=convert(r['local_ms']+2);dr.rectangle((a,218,b,243),fill=green if r['judge_contact'] else red)
        points=[]
        for r in rs:
            if r['delta_mm'] is None:continue
            v=xx(r);y=vv(r['delta_mm']);points.append((v,y))
            dr.ellipse((v-7,262,v+7,276),fill=green if r['sample_contact'] else red)
        label(off+32,324,'Δ, мм',20,blue,True)
        for n in range(5):
            y=n*maximum/4;z=vv(y);dr.line((l,z,h,z),fill=grey,width=2)
            label(l-12,z,str(int(y)) if i else f'{y:.1f}'.replace('.',','),19,blue,False,'rm')
        dr.line(points,fill=blue,width=4)
        for x,y in points:dr.ellipse((x-5,y-5,x+5,y+5),fill=blue)
        for j,t in enumerate((['На 484-й мс пропали 4 мс контакта, затем ещё 2 мс.',
                      'На всех отсчётах 125 Гц чашка касается шара.',
                      'Разрыв внутри проверки уже отменил зачёт.'] if not i else
                    ['В +4 мс записано касание предплечья и чашки.',
                     'На жёлтом участке расстояние быстро растёт.',
                     'В +44 мс до той же чашки уже 60 мм.'])):
            label(off+32,554+34*j,t,22,ink,j==0,room=823)
    dr.rectangle((0,653,1744,724),fill=dark)
    for j,(color,s) in enumerate([('#61dfbf','контакт'),('#ff9579','нет контакта')]):
        u=30+185*j;dr.rounded_rectangle((u,681,u+25,697),radius=4,fill=color)
        label(u+36,690,s,21,'#e1efef')
    label(489,690,'Δ — от торца крепления до центра указанной чашки, не зазор между поверхностями.',21,'#d4e4e6',room=1225)
    canvas.save('report/ruptures.png',optimize=True)
    print('ruptures.png',canvas.size,'at 125Hz',[(r['local_ms'], r['delta_mm']) for r in left+right if r['delta_mm'] is not None])

if __name__=='__main__':figure()
