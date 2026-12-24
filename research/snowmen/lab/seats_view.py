"""Illustrate the isolated 3-D displacement check; diagnostic overlays are never observations."""
from standing_view import *
from agent import seated
from PIL import Image,ImageDraw,ImageFont
from pathlib import Path
w=1536; bg='#081729';lin='#294055'; navy='#102339'; mint='#4EE1C3'; white='#FEFEFF'; muted='#B2C7D9';amber='#FFBE6A'
panel=Image.new('RGB',(w,804),bg); d=ImageDraw.Draw(panel)
def text(x,y,title,size=24,color=white,b=True,maxw=1500):
    font=ImageFont.truetype('DejaVuSans'+('-Bold' if b else '')+'.ttf',size)
    width=d.textlength(title,font=font);assert width < maxw and width+x<w-8,(title,width)
    d.text((x,y),title,font=font,fill=color)
text(36,26,'Вставлен ли шип?',40)
text(37,87,'Контрольные сцены Isaac Sim   /   отдельный тест одного кадра   /   исходные RGB без разметки',23,muted,False)
for ix,(i,j,name) in enumerate([(0,5,'Вертикально'),(3,5,'Голова наклонена'),(1,10,'Опора на край')]):
    cams,lab=load(i);g,b,t=lab[j-1];f,c,r=lab[j];seat=44 if f=='scarf' else 42
    L=(b-t[:,2]*HEIGHT[g])+t[:,2]*(seat+10);local=r.T@(L-c)+[0,0,HEIGHT[f]]
    inside=np.linalg.norm(local[:2]) <= 4.65 and 0 < local[2] < 11 and r[2,2] > 0
    T=np.r_[b[:2],HEIGHT[f]+(44 if f=='scarf' else 86)];D=check(cams,f,T,rz(np.arctan2(r[1,0],r[0,0])))
    v=next(x for x in cams if x.key=='right'); img=Image.fromarray(v.im); shift=np.array([0,0,72 if f=='earmuffs' else 57]);cen=T*[1,1,0]+shift
    scale=Patch(v,cen).scale;u,y=v.uv(cen).round().astype(int);b0=int(round(96*scale));box=(u-b0,y-b0,u+b0,y+b0)
    print(i,j,box,img.size,D[0],local)
    x=36+492*ix
    d.rounded_rectangle((x,155,x+478,716),radius=10,fill=navy)
    roi=img.crop((box[0],y-int(.775*b0),box[2],y+int(.775*b0))).resize((478,370),Image.Resampling.LANCZOS)
    panel.paste(roi,(x,153)); text(x+18,543,name,25,white,True,430)
    text(x+18,591,('Зрение: да' if seated(D) else 'Зрение: нет')+f'    |    Δ = {np.linalg.norm(D[0]):.1f} мм'.replace('.',','),21,mint if seated(D) else amber,True,435)
    text(x+18,634,('Вход шипа: '+f'{local[2]:.2f}'.replace('.',',')+' мм' if inside else 'Шип вне отверстия'),21,muted,False,430)
    text(x+18,670,f'Камера right    /    {i} · деталь {j}',18,muted,False,435)
text(37,747,'Δ — оценка смещения центра от ожидаемой позы. Глубина измерена отдельно по геометрии, не по кадру.',22,muted,False)
panel.save(Path(S)/'evidence'/'fit.jpg',quality=94,subsampling=0)
