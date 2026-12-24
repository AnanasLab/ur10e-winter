"""Summarise the individual object contact intervals of a completed run."""
from pathlib import Path
from collections import defaultdict
from itertools import groupby
from html import escape
import json, csv, sys
from PIL import Image,ImageDraw,ImageFont

HERE=Path('report')
PHASES={'counted':('зачёт','#13725f'), 'interrupted':('разрыв','#b84f33'), 'no_joint':('без чашки','#9a6314'), 'no_lift':('нет подъёма','#687b82')}

def numbers(x):return str(x).replace('.',',')

def intervals(r):
    start={}; lines=defaultdict(list)
    t=r['stop_tick']/125
    for k,event,name in r['events_500hz']:
        if event=='joined':start[name]=k/500
        else:lines[name].append((start.pop(name),k/500))
    for key,v in start.items():lines[key].append((v,t+2))
    return lines

def chart(prefix):
    from series_ids import by_prefix
    src=by_prefix[prefix].path
    scenes=list(csv.DictReader((src/'episodes.csv').open()))
    toys=list(csv.DictReader((src/'balls.csv').open()))
    lifts=defaultdict(list)
    for seed,k,x,y in json.loads(Path('dev/lifts-'+prefix+'.json').read_bytes()):lifts[seed,k].append((x,y))
    w=1744; header=166;row=38;sep=67
    height=header+len(scenes)*(sep+row)+len(toys)*row+74
    img=Image.new('RGB',(w,height),'#f8fbfa');d=ImageDraw.Draw(img)
    root=Path('/usr/share/fonts/truetype/dejavu')
    fonts={}
    def text(x,y,msg,z=22,color='#203840',bold=False,anchor='lm'):
        key=(z,bold)
        if key not in fonts:fonts[key]=ImageFont.truetype(str(root/('DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf')),z)
        d.text((x,y),msg,font=fonts[key],fill=color,anchor=anchor)
    left=248;right=1368; xx=lambda t:round(left+(right-left)*t/420)
    d.rectangle((0,0,w,123),fill='#10292f');text(34,39,'FIR    /    ИСПЫТАНИЯ ZIP     •     Удержание игрушек в Isaac Sim',29,'#f5fff9',True)
    text(1698,39,'секунды от начала',22,'#bbd2d3',False,'rm')
    for start,color,desc in [(34,'#82b2f3','подъём двумя накладками'),(474,'#f7af8e','прерванный контакт'),(838,'#5de3bd','непрерывный зачёт'),(1208,'#d7dcff','финиш + 2 с проверки')]:
        d.rounded_rectangle((start,79,start+35,95),5,fill=color);text(start+47,87,desc,22,'#dbe9eb')
    for i in range(0,421,60):text(xx(i),145,str(i),21,'#45666a',False,'mm')
    text(1500,145,'Результат',21,'#45666a',False,'mm');text(1697,145,'Секунды¹',21,'#45666a',False,'rm')
    y=header
    for a in scenes:
        seed=int(a['seed']);stop=float(a['stop_s']);r=json.loads((Path(f'runs/{prefix}-{seed}/0/result.json')).read_bytes());events=intervals(r)
        rows=[('star','counted' if int(a['star']) else 'interrupted' if events.get('star') else 'no_lift')]+[(b['ball'],b['stage']) for b in toys if int(b['seed'])==seed]
        d.rectangle((0,y,w,y+45),fill='#e1eeec');text(32,y+22,f"Сцена  {seed}",24,'#0d4f4b',True)
        text(left,y+23,f"{a['score']} из {a['maximum']}   •   звезда {3*int(a['star'])}   •   шары {a['balls']}/{a['total_balls']}",22,'#0d4f4b',True)
        text(1697,y+23,'Финиш  '+numbers(round(stop,2))+' с',22,'#0d4f4b',True,'rm')
        y+=51
        for i,(k,state) in enumerate(rows):
            yy=y+row//2;status,c=PHASES[state]
            if k=='star' and state!='counted':status='нет зачёта'
            if i%2:d.rectangle((0,y,w,y+row),fill='#eff5f5')
            text(32,yy,'Звезда' if k=='star' else k,21,'#223b44',k=='star')
            if k!='star':
                b=next(b for b in toys if b['ball']==k and int(b['seed'])==seed)
                if int(b['joins'])>1:text(210,yy,b['joins']+'×',18,'#9b5335',False,'rm')
            for i2 in range(0,421,60):d.line((xx(i2),y,xx(i2),y+row),fill='#d5e0e0',width=2)
            d.line((left,yy,xx(stop),yy),fill='#ccd8da',width=2)
            d.rectangle((xx(stop),y,xx(stop+2),y+row),fill='#c0c6e4')
            for start,end in lifts[seed,k]:d.rectangle((xx(start),yy-11,max(xx(start)+2,xx(end)),yy-4),fill='#3978cd')
            for start,end in events.get(k,[]):
                color='#15836a' if k in r['counted'] and start==r['completed_s'][k] else '#d16442'
                d.rectangle((xx(start),yy+1,max(xx(start)+3,xx(end)),yy+11),fill=color)
            text(1500,yy,status,20,c,False,'mm')
            text(1697,yy,numbers(r['completed_s'][k]) if k in r['counted'] else '—',21,c,True,'rm')
            y+=row
        y+=16
    text(34,y+19,'¹ Начало засчитанного интервала.  × — число входов в контакт, если их было несколько. Очень короткие интервалы расширены.',20,'#415966')
    text(34,y+50,'Синим отмечены шары выше стола на 50 мм сверх радиуса при контакте с обеими накладками. Для звезды — только судья.',20,'#415966')
    assert height-y==74
    img.save(src/'timeline.png',optimize=True)
    print(src/'timeline.png',img.size,(src/'timeline.png').stat().st_size)
if __name__=='__main__':chart(sys.argv[1] if len(sys.argv)>1 else 'proof')
