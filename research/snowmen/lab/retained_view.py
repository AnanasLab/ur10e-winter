"""Illustrate one real loss in an old development simulation. Never access a live scene."""
from vis import *
from agent import seated
from arm import Q0
import csv,json
from PIL import Image,ImageDraw,ImageFont
u=Path(S); run=u/'runs/c/20'; out=u/'evidence'
q=[]
for j in csv.DictReader(open(out/'retained.csv')):
    q.append(np.max(abs(np.load(u/'runs'/j['end']/'obs.npz')['q']-Q0)))
assert len(q)==32 and max(q)<.00001
res=json.loads((run/'result.json').read_text()); events=[x for x in res['events_500hz'] if x[2]=='base2']
assert events==[[24703,'joined','base2'],[45423,'lost','base2'],[45425,'joined','base2'],[45426,'lost','base2']]
assert res['stop_tick']==46655 and 'base2' not in res['counted']
bg='#081729';mid='#112840';mist='#b2c7d9';white='#f3fcff';teal='#4ee1c3';warn='#ffb08d';w=1536
panel=Image.new('RGB',(w,690),bg); d=ImageDraw.Draw(panel)
def text(x,y,title,size=24,color=white,b=False,maxw=w):
    font=ImageFont.truetype('DejaVuSans'+('-Bold' if b else '')+'.ttf',size)
    width=d.textlength(title,font=font);assert width < maxw and width+x<w-8,(title,width)
    d.text((x,y),title,font=font,fill=color)
text(36,25,'После посадки и перед финишем',38,white,True)
text(38,85,'Isaac Sim   /   отладка C   /   раскладка 20   /   основание № 2   /   одна и та же область кадра shoulder_down',22,mist)
box=(1564,686,1914,1036)
for i,(k,t,ok) in enumerate([(8,'54,98',True),(12,'82,06',True),(13,'95,10',False),(46,'373,24',False)]):
    views,lab=load(f'c/20/{k}'); v=views[1];assert v.key=='shoulder_down'
    fit=check(views,'earmuffs',np.r_[-400.6,-97.5,HEIGHT['earmuffs']+86],rz(166*DEG));assert bool(seated(fit))==ok
    x=36+i*371; y=200; side=350
    text(x+5,142,t+' с',30,white,True)
    text(x+207,153,'Кадр '+str(k),21,mist,False,140)
    d.rounded_rectangle((x,y,x+side-1,618),radius=10,fill=mid)
    panel.paste(Image.fromarray(v.im).crop(box),(x,y))
    text(x+12,570,'Сборка видна' if ok else 'Сборки нет',23,teal if ok else warn,True,side-18)
text(36,641,'В 90,852 с судья последний раз потерял соединение. К финишу фигура на этом основании не восстановилась.',22,mist)
panel.save(out/'retained.jpg',quality=95,subsampling=0)
