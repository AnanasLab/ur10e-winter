"""Explanatory figures from development data only. No robot or simulator API."""
from gallery import E,T,font,circle,text,NIGHT,PAPER,PALE,GREEN,MINT,RED,ORANGE,BLUE,GREY
from PIL import Image,ImageDraw
import csv,json,pickle
import numpy as np
from vision import View


def boundary(rows):
    seen=[r for r in rows if r['role']=='pushed' and r['status']=='TRACK']
    points=[(float(r['visual_distance_mm']),float(r['distance_mm'])) for r in seen]
    a,b=np.array(points).T
    assert len(points)==126 and ((a<=150)&(b>150)).sum()==18
    assert min(min(a),min(b))>110 and max(max(a),max(b))<220
    w=1480;h=920
    img=Image.new('RGB',(w,h),PAPER);dr=ImageDraw.Draw(img)
    text(dr,(34,52),'После отхода: оценка расстояния до оси и положение в Isaac',34,NIGHT,True)
    text(dr,(35,106),'Контрольные записи  /  только новые отметки TRACK, 126 наблюдений  /  единица — мм',23,PALE)
    x0=106;y0=788;span=610
    def px(x):return x0+(x-110)*span/110
    def py(y):return y0-(y-110)*span/110
    def coord(x,y):return (round(px(x)),round(py(y)))
    text(dr,(x0,146),'Расстояние по физике ↑',22,NIGHT,True)
    dr.rectangle((*coord(110,220),*coord(220,110)),fill='#ffffff')
    dr.rectangle((*coord(110,220),*coord(150,150)),fill='#fff0e2')
    dr.rectangle((*coord(150,150),*coord(220,110)),fill='#e8f0fa')
    dr.rectangle((*coord(110,150),*coord(150,110)),fill='#e4f3e8')
    for x in range(110,221,10):
        c=NIGHT if x==150 else '#d8e2dd'; width=3 if x==150 else 1
        dr.line([coord(x,110),coord(x,220)],fill=c,width=width)
        dr.line([coord(110,x),coord(220,x)],fill=c,width=width)
        if x%20==0 or x==150:
            text(dr,(px(x),y0+27),x,20,NIGHT,x==150,'mm')
            text(dr,(x0-18,py(x)),x,20,NIGHT,x==150,'rm')
    text(dr,(x0+span,y0+74),'Оценка агента →',23,NIGHT,True,'rm')
    for z in range(110,220,3):dr.line([coord(z,z),coord(z+1,z+1)],fill=GREY,width=3)
    palette={(1,1):GREEN,(1,0):RED,(0,1):BLUE,(0,0):'#755673'}
    for x,y in points:
        col=palette[(x<=150,y<=150)];circle(dr,coord(x,y),6,col,'white',1)
    text(dr,(807,211),'Если провести границу по 150 мм',29,NIGHT,True)
    text(dr,(807,254),'Сравнение радиуса, а не итоговый балл',23,PALE)
    groups=[(1,1,'обе оценки внутри'),(1,0,'агент внутри, физика снаружи'),(0,1,'агент снаружи, физика внутри'),(0,0,'обе оценки снаружи')]
    for j,(u,v,name) in enumerate(groups):
        n=int(np.sum(((a<=150)==u)&((b<=150)==v)))
        y=338+j*73
        circle(dr,(825,y),11,palette[(u,v)])
        text(dr,(903,y),n,34,palette[(u,v)],True,'rm');text(dr,(933,y),name,25,NIGHT)
    dr.line((807,628,1438,628),fill='#bdccc6',width=2)
    text(dr,(807,687),'Почему нет дожима вслепую',28,NIGHT,True)
    for j,line in enumerate(['У 118 оценок до границы меньше 24 мм.', 'Агент учитывает место как занятое,', 'но не считает подарок точно зачтённым.']):
        text(dr,(807,742+40*j),line,25,PALE)
    img.save(E/'boundary.png',optimize=True)


def slip(rows):
    # The original run found the contour again after UNKNOWN. Final detector
    # replay on this pair returns RETRY instead. Do not equate the two policies.
    seq=[r for r in rows if r['role']=='pushed' and r['batch']=='batch10' and r['seed']=='47' and r['gift']=='4']
    assert [r['status'] for r in seq]==['RETRY','TRACK']
    diag=[];im=Image.new('RGB',(1624,728),PAPER);d=ImageDraw.Draw(im)
    text(d,(30,45),'Повторный заход: подарок в форме сердца, №4',32,NIGHT,True)
    text(d,(1590,45),'Контроль 47   /   ранняя версия',22,PALE,False,'rm')
    for i,head in enumerate(['Исходная позиция','Уход вбок','После нового захода']):
        path=T/'tests'/'batch10'/'47'/f'{i+1}.pkl'
        with open(path,'rb') as f:record=pickle.load(f)
        v=View(record['obs'],'wrist'); ortho=v.top()
        B=record['eval'][3][2];O=record['eval'][-1][2]
        point=O[:3,:3].T@(B[:3,3]-O[:3,3]);rad=np.linalg.norm(point[:2])*1000
        diag.append(round(float(rad),1))
        x=32+526*i; y=167
        text(d,(x,117),head,25,NIGHT,True)
        im.paste(Image.fromarray(ortho[:,:340]).resize((506,409),Image.Resampling.LANCZOS),(x,y))
        cx=x+(B[0,3]+.656)/.680*506;cy=y+(B[1,3]+.276)/.550*409
        circle(d,(cx,cy),16,None,'#132f38',6);circle(d,(cx,cy),16,None,'#ffe088',3)
        d.line((cx-6,cy,cx+6,cy),fill='#ffe088',width=2);d.line((cx,cy-6,cx,cy+6),fill='#ffe088',width=2)
        text(d,(x,620),f'{rad:.1f}'.replace('.',',')+' мм до оси',24,RED if rad>150 else GREEN,True)
    text(d,(32,688),'Проекция wrist. Жёлтая метка — центр из физики, нанесён после прогона и недоступен агенту.',23,PALE)
    im.save(E/'slip.jpg',quality=93,subsampling=0,optimize=True)
    print('Seed 47, #4, local radius in mm:',diag)

if __name__=='__main__':
    with (E/'measurement.csv').open() as f:rows=list(csv.DictReader(f))
    boundary(rows);slip(rows)
