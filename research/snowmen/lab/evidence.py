"""Illustrate the development run, not the blind benchmark. No live cameras."""
import os
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
s=Path(os.environ['S']); run=s/'runs/d/28'; out=s/'evidence'
navy='#102339'; mint='#4EE1C3'; white='#FEFEFF'; muted='#B2C7D9'; bg='#081729'
def text(x,y,title,size=24,color=white,b=True):
    font=ImageFont.truetype('DejaVuSans'+('-Bold' if b else '')+'.ttf',size)
    assert d.textlength(title,font=font) + x < w-8, title
    d.text((x,y),title,font=font,fill=color)
def insert(i,cam,box,x,y,width,height):
    img=Image.open(run/str(i)/(cam+'.png')).crop(box).convert('RGB')
    assert abs(img.width/img.height-width/height)<.01
    panel.paste(img.resize((width,height),Image.Resampling.LANCZOS),(x,y))
w=1536;panel=Image.new('RGB',(w,1120),bg); d=ImageDraw.Draw(panel)
text(36,26,'Сборка четырёх снеговиков',40)
text(37,89,'Isaac Sim   /   отладка D   /   раскладка 28   /   кадры после остановки руки',23,muted,False)
text(40,152,'01    Двенадцать деталей · wrist',26,mint)
text(786,152,'02    Четыре сборки · shoulder_down',26,mint)
insert(0,'wrist',(144,220,1144,720),36,202,720,360)
insert(38,'shoulder_down',(490,510,1630,1080),780,202,720,360)
text(36,612,'Последняя голова: проверка захвата и смена угла',30)
labels=[('У борта','30 · right'),('Перенос','31 · right'),('Осталась лежать','32 · right'),('Новый захват','33 · right'),('На шипе','38 · shoulder_down')]
for j,(i,cam,u,v) in enumerate([(30,'right',495,481),(31,'right',543,575),(32,'right',542,575),(33,'right',545,487),(38,'shoulder_down',741,856)]):
    x=36+296*j
    b=92 if j==4 else 58
    d.rounded_rectangle((x,676,x+280,1040),radius=10,fill=navy)
    insert(i,cam,(u-b,v-b,u+b,v+b),x,676,280,280)
    text(x+13,969,labels[j][0],21,mint if j!=2 else '#FFBE6A')
    text(x+13,1003,'Кадр '+labels[j][1],17,muted,False)
text(36,1064,'Увеличенные фрагменты RGB. Штатный счёт ZIP приведён отдельно в отчёте.',22,muted,False)
panel.save(out/'regrasp.jpg',quality=94,subsampling=0)
