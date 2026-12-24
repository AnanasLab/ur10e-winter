"""One fixed view and corresponding diagnostics at three times in Isaac."""
from PIL import Image,ImageDraw,ImageFont
from data import read, np
from vision import cameras
from pathlib import Path
D=Path('/usr/share/fonts/truetype/dejavu')
font=lambda size,bold=False: ImageFont.truetype(str(D/('DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf')),size)
white='#f6faf8'; muted='#aac7c9'; sea='#71ebca'; bg='#10292f'; gold='#ffdc87'; coral='#ff997f'
out=Image.new('RGB',(1744,536),bg); d=ImageDraw.Draw(out)

def text(x,y,s,f=23,col=white,b=False):
    assert x+d.textlength(s,font=font(f,b))<1734
    d.text((x,y),s,font=font(f,b),fill=col,anchor='lt')

def num(x):return f'{x:.1f}'.replace('.',',')

def panel(i, frame,title):
    obs,R,_=read('arch-31-'+frame)
    cam=next(c for c in cameras(obs) if c.name=='left');im=Image.fromarray(cam.rgb)
    T=R['ball1'];ctr=T[:3,3];axis=T[:3,2];pole=ctr+axis*(.0225+.00788)
    angle=np.rad2deg(np.arccos(axis[2]));dist=1000*min(np.linalg.norm(t[:3,3]-pole) for k,t in R.items() if k.startswith('noel'))
    x=24+345*i; y=83
    box=(552,141,704,293)
    rect=im.crop(box);out.paste(rect.resize((320,320),Image.Resampling.LANCZOS),(x,y))
    col=[sea,gold,coral][i]
    text(x,432,title,23,col,True);text(x,473,f'кадр   {num(cam.time)} с',21,muted)
    zz=118+62*i
    for u,s in [(1087,num(obs['time'])),(1233,num(1000*ctr[2])),(1385,num(angle)+'°'),(1577,num(dist))]:text(u,zz,s,28,col,True)
    print(i,frame,cam.name,round(obs['time'],3),round(cam.time,3),round(angle,1),round(dist,1))

text(24,26,'FIR    /    ISAAC SIM     •     31',23,sea,True)
text(425,26,'Шар 45 мм     /     левая камера',23)
for x,s in [(1087,'t, с'),(1233,'z, мм'),(1385,'Наклон'),(1577,'Δ, мм')]:text(x,50,s,23,muted,True)
d.line((1087,91,1705,91),fill='#456269',width=2)
panel(0,'1-check','После отхода');panel(1,'5-check','Раскачивание');panel(2,'6-seen','После отрыва')
for j,s in enumerate(['z — высота центра шара над столом.', 'Δ — от торца крепления до ближайшего', 'подвеса, не зазор между поверхностями.', 'Кадр получен раньше замера. Последний', 'кадр показывает освободившуюся чашку,', 'а не новое положение шара в хвое.']):text(1087,305+33*j,s,22,muted)
out.save('report/loss.jpg',quality=95,subsampling=0)
