from PIL import Image,ImageDraw,ImageFont
from pathlib import Path
D=Path('dev/fir-side');im=Image.open(D/'table.jpg');out=Image.new('RGB',(1260,560),'#0c2529');d=ImageDraw.Draw(out)
white='#eff8f6';mint='#72ffcc';gold='#ffcc65'
def label(x,y,t,col=white,sz=23):d.text((x,y),t,font=ImageFont.truetype('/usr/share/fonts/truetype/ubuntu/Ubuntu-M.ttf',sz),fill=col,anchor='lm')
label(24,32,'FIR   /   Проверка верхушки',white,28);label(510,32,'□   Ожидаемый конус',gold);label(900,32,'○   Верхняя ветка',mint)
for i,(l,r,u,v) in enumerate([(376,19,410,101),(385,91,419,124)]):
 x=24+i*616;y=69;crop=im.crop((280,i*500,578,i*500+206)).resize((596,412),Image.Resampling.LANCZOS);out.paste(crop,(x,y));cx=x+2*(l-280);cy=y+2*r;px=x+2*(u-280);py=y+2*v
 for w,c in [(5,'#18262d'),(3,gold)]:d.rectangle((cx-18,cy-26,cx+18,cy+26),outline=c,width=w)
 for w,c in [(5,'#18262d'),(3,mint)]:d.ellipse((px-25,py-25,px+25,py+25),outline=c,width=w)
 label(x,518,['Левая камера','Правая камера'][i])
out.save(D/'compare.jpg',quality=95)
