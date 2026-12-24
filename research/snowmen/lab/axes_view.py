"""Illustrate reconstruction errors by projecting the participant's estimate and the reference on real Isaac RGB."""
from pose_examples import *
import math
OUT=Path(S,'evidence');w,h=1536,799
with open(OUT/'scan.csv') as f:labels={(int(r['scene']),int(r['idx'])):r for r in csv.DictReader(f)}
bg='#081729';mid='#112840';mist='#b2c7d9';white='#f3fcff';teal='#4ee1c3';amber='#ffbd68';warn='#ff9f91'
panel=Image.new('RGB',(w,h),bg); d=ImageDraw.Draw(panel)
def text(x,y,title,size=24,color=white,b=False,maxw=w):
    font=ImageFont.truetype('DejaVuSans'+('-Bold' if b else '')+'.ttf',size)
    width=d.textlength(title,font=font);assert width < maxw and width+x<w-8,(title,width)
    d.text((x,y),title,font=font,fill=color)
def n(value,k=1):return f'{value:.{k}f}'.replace('.',',')
text(36,25,'Центр и направление оси',38,white,True)
text(38,85,'Четыре фрагмента RGB   /   shoulder_down   /   отладочные раскладки Isaac Sim',22,mist)
text(36,146,'Оценка политики',22,teal,True)
text(293,146,'Эталон для проверки',22,amber,True)
text(655,145,'Стрелки показывают проекцию оси детали, не захват.',22,mist)

def draw_arrow(pts,col,width):
    p,q=pts
    e=(q-p)/np.linalg.norm(q-p);orth=np.array([-e[1],e[0]])
    assert np.linalg.norm(q-p)>32
    for a,c in [(2,bg),(0,col)]:
        u=width+2*a;v=q+e*a*1.4;t=q-e*width*2.7
        d.line([tuple(p),tuple(t+e*1.25)],c,width=u)
        z=t-1.6*e*a
        d.polygon([tuple(v),tuple(z+(1.15*width+1.4*a)*orth),tuple(z-(1.15*width+1.4*a)*orth)],c)
        radius=width*.875+a
        d.ellipse((p[0]-radius,p[1]-radius,p[0]+radius,p[1]+radius),fill=c)

NAMES={'base':'основание','scarf':'туловище','earmuffs':'наушники','hat':'шляпа','pompom':'помпон'}
for j,(i,k,title) in enumerate([(0,1,'На боку'),(1,3,'Вверх дном'),(6,0,'Ось наоборот'),(2,10,'Вплотную к соседу')]):
    _,(f,c,r),p,dist,ang,vs=next(item for item in sample(i) if item[0]==k)
    ref=labels[(i,k)]
    assert abs(float(ref['xy_mm'])-dist)<.0001 and abs(float(ref['axis_deg'])-ang)<.001 and p.f==ref['est']
    v=vs[1];assert v.key=='shoulder_down'
    x=36+371*j;y=202;side=351;u,t=np.rint(v.uv(c)).astype(int);radius=82 if j!=3 else 92
    box=(u-radius,t-radius,u+radius,t+radius)
    roi=Image.fromarray(v.im).crop(box).resize((side,side),Image.Resampling.LANCZOS)
    d.rounded_rectangle((x,y,x+side-1,731),radius=10,fill=mid)
    panel.paste(roi,(x,y))
    def proj(points):return (v.uv(np.array(points))+.5-np.array(box[:2]))*(side/(radius*2))+[x,y]
    draw_arrow(proj([c,c+r[:,2]*48]),amber,10)
    draw_arrow(proj([p.c,p.c+p.r[:,2]*34]),teal,6)
    text(x+13,566,title,24,white,True,side-20)
    text(x+13,605,'Модель: '+NAMES[p.f],20,teal,maxw=side-20)
    text(x+13,636,'Эталон: '+NAMES[f],20,amber,maxw=side-20)
    text(x+13,684,f'XY {n(dist,2)} мм  ·  ось {n(ang)}°',21,white if ang<20 else warn,True,side-20)
    text(x+13,751,f'Сцена {i}  /  деталь {k}',19,mist,maxw=side-20)
    print(i,k,p.f,f,n(dist,2),n(ang))
panel.save(OUT/'axes.jpg',quality=94,subsampling=0)
