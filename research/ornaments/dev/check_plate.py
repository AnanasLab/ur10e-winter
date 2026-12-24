"""Visual confirmation using recorded RGB of the stricter Isaac checks; not imported by the participant."""
from PIL import Image, ImageDraw, ImageFont
from pathlib import Path
from data import read, np
from vision import cameras, occupied, Z
from hang import centre_offset, cap
from magnets import in_hand
from motion import fk
from audit import write

ink='#10292f';light='#e8f3f1';mint='#81f4d0';soft='#c4d7da';gold='#ffdc87'
out=Image.new('RGB',(1744,938),ink); d=ImageDraw.Draw(out)

def fmt(x,digits=2):return f'{x:.{digits}f}'.replace('.',',')

def text(x,y,s,size=23,colour=light,bold=False,width=320):
    p=Path('/usr/share/fonts/truetype/dejavu')/('DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf')
    font=ImageFont.truetype(str(p),size);w=d.textlength(s,font)
    assert w<=width,(s,w,width)
    d.text((x,y),s,font=font,fill=colour,anchor='lt')

def view(vs,name):return next(c for c in vs if c.name==name)

def crop(c,x,y,uv,side,marks=()):
    a,b=(np.round(uv).astype(int)-side//2)
    assert 0<=a<=c.w-side and 0<=b<=c.h-side
    out.paste(Image.fromarray(c.rgb[b:b+side,a:a+side]).resize((320,320),Image.Resampling.LANCZOS),(x,y))
    for pos,col in marks:
        u,v=(pos-[a,b]+.5)*320/side+[x,y]
        if marks and col==gold:
            for k,t in [(ink,4),(gold,2)]:d.rectangle((u-6,v-6,u+6,v+6),outline=k,width=t)
        else:
            for k,t in [(ink,5),(mint,3)]:d.ellipse((u-6,v-6,u+6,v+6),outline=k,width=t)

def record(file):
    _,seed,attempt,mode=file.stem.split('-')
    o,truth,(k,w,b,_,robot)=read(file.stem);vs=cameras(o)
    g=centre_offset(w);initial=cap(w,b,g);arm=fk(o['q'])[0][0]
    assert np.allclose(arm,robot[:3])
    fit=in_hand(vs,arm,g,initial)
    end=truth[k][:3,3]+truth[k][:3,2]*(w/2+.00788)
    err=lambda p:round(1000*np.linalg.norm(arm[:,:3]@p+arm[:,3]-end),3) if p is not None else None
    row=dict(seed=int(seed),attempt=int(attempt),object=k,diameter_mm=round(w*1000),width_mm=round(o['gripper_width']*1000,3),inspect_s=o['time'],capture_s=vs[0].time,prior_mm=err(initial),adjusted_mm=err(fit))
    after=Path('data')/f'strict-{seed}-{attempt}-check.pkl'
    row.update(after_s=None,after_capture_s=None,ref_s=None)
    for cam in vs:row['score_after_'+cam.name]=None
    if not after.is_file():return row
    observed,_,(label,diameter,_,cup,_)=read(after.stem);assert label==k and np.isclose(diameter,w)
    ref=cameras(read(f'strict-{seed}-0-starcheck')[0]);post=cameras(observed)
    row.update(after_s=observed['time'],after_capture_s=post[0].time,ref_s=ref[0].time)
    p=cup-(w/2+.008)*Z
    for c in post:
        old=view(ref,c.name)
        if not np.allclose(c.o,old.o,atol=.0002) or not np.allclose(c.R,old.R,atol=.0002):continue
        row['score_after_'+c.name]=round(occupied([old],[c],p,w/2),3)
    if int(seed) not in [31,630]:return row
    y=128 if int(seed)==31 else 533
    text(28,y+20,'Сцена  '+seed,27,mint,True)
    text(28,y+75,'Шар  '+str(row['diameter_mm'])+' мм',29,light,True)
    text(28,y+125,'В захвате  '+fmt(row['width_mm'])+' мм',22,soft)
    text(28,y+183,'Ошибка полюса',22,soft)
    text(28,y+220,fmt(row['prior_mm'])+' → '+fmt(row['adjusted_mm'])+' мм',26,light,True)
    text(28,y+282,'Зачёт  +1',23,mint,True)
    cam=view(vs,'shoulder_down');marks=[(cam.project(arm[:,:3]@h+arm[:,3]),colour) for h,colour in [(initial,gold),(fit,mint)]]
    crop(cam,368,y,np.array([1513,960]),224,marks)
    text(368,y+340,'Осмотр · '+fmt(vs[0].time,1)+' с',22,soft)
    for j,(c,name) in enumerate([(view(ref,'left'),'До подачи'),(view(post,'left'),'Слева'),(view(post,'right'),'Справа')]):
        x=712+344*j;r=c.K[0,0]*(w/2)/np.linalg.norm(c.o-p);s=2*int(np.ceil(r*3.8))
        crop(c,x,y,c.project(p+.014*Z),s)
        info=fmt(c.time,1)+' с' if j==0 else 'отклик '+fmt(row['score_after_'+c.name])
        text(x,y+340,name+' · '+info,21,soft)
    return row

if __name__=='__main__':
    text(26,26,'FIR   /   Проверка малых шаров в Isaac Sim',28,mint,True,800)
    text(1000,28,'Осмотр:',22,soft)
    d.rectangle((1130,29,1146,45),outline=gold,width=3);text(1161,27,'расчёт',22,gold)
    d.ellipse((1300,29,1316,45),outline=mint,width=3);text(1331,27,'после уточнения',22,mint)
    for i,h in enumerate(['Проба','Плечо','Слева · опорный кадр','После отхода','Тот же момент']):text(24+344*i,82,h,22,light,True)
    rows=[record(f) for f in sorted(Path('data').glob('strict-*-seen.pkl'))]
    assert all(sum(r['seed']==s and r['after_s'] is not None for r in rows)==1 for s in [630,31])
    d.line((24,513,1718,513),fill='#486268',width=2)
    out.save('report/verification.jpg',quality=96,subsampling=0)
    write(Path('report/inspection.csv'),rows)
    for row in rows:print(*row.values())
