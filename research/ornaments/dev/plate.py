"""Illustrations from Isaac diagnostic captures only, not project code."""
from PIL import Image,ImageDraw,ImageFont
from data import read, np
from vision import cameras
from magnets import in_hand
from motion import offset, Z, fk
from hang import cap
from pathlib import Path
D=Path('/usr/share/fonts/truetype/dejavu')
font=lambda size,bold=False: ImageFont.truetype(str(D/('DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf')),size)
white='#f6faf8'; muted='#aac7c9'; sea='#71ebca'; bg='#10292f'; gold='#ffdc87'
out=Image.new('RGB',(1744,518),bg); d=ImageDraw.Draw(out)

def text(p,s,f=23,col=white,b=False):
    d.text(p,s,font=font(f,b),fill=col,anchor='lt')

def panel(i, frame, cam, box,title,caption,mark=False):
    obs,_,u=read('arch-30-'+frame)
    views=cameras(obs);c=views[cam];im=Image.fromarray(c.rgb)
    x=24+344*i; y=83
    rect=im.crop(box);assert rect.width==rect.height
    out.paste(rect.resize((320,320),Image.Resampling.LANCZOS),(x,y))
    if mark:
        k,w,b,_,_=u;g=offset(w)+Z*.017;v=cap(w,b,g);f=fk(obs['q'])[0][0];m=in_hand(views,f,g,v)
        for h,color in [(v,gold),(m,sea)]:
            X,Y=(c.project(f[:,3]+f[:,:3]@h)-box[:2])*320/rect.width+[x,y]
            for z,t in [('#09232a',5),(color,3)]:
                d.ellipse((X-8,Y-8,X+8,Y+8),outline=z,width=t)
    text((x+1,428),title,25,white,True);text((x+1,469),caption,20,muted)
    print(i,frame,c.name,obs['time'])
text((24,26),'FIR    /    ISAAC SIM     •     30',23,sea,True)
text((449,26),'Крепление в пальцах',22,white)
for x,col,s in [(764,gold,'план'),(895,sea,'измерение')]:
    d.ellipse((x,26,x+15,41),outline=col,width=3);text((x+29,25),s,21,col)
text((1208,26),'Одна ветка  /  правая камера',22,white)
panel(0,'0-starcheck',3,(495,51,733,289),'01   Звезда','13,9 с   ·   после отхода')
panel(1,'2-seen',1,(1362,832,1608,1078),'02   Шар 65 мм','86,9 с   ·   плечо',True)
panel(2,'1-check',3,(381,326,551,496),'03   До подачи','51,1 с   ·   пустая чашка')
panel(3,'2-dock2',3,(381,326,551,496),'04   Подход','98,5 с   ·   в захвате')
panel(4,'2-check',3,(381,326,551,496),'05   Проверка','108,1 с   ·   после отхода')
out.save('report/transfer.jpg',quality=96,subsampling=0)
