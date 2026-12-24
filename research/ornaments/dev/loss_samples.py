from PIL import Image,ImageDraw
from data import read,np
from vision import cameras
out=Image.new('RGB',(1260,6*208),'#143a39');d=ImageDraw.Draw(out)
for i,t in enumerate(['1-check','4-check','5-seen','5-check','6-seen','6-check']):
 o,R,_=read('arch-31-'+t);m=R['ball1'][:3,3]
 for j,c in enumerate(cameras(o)):
  x,y=315*j+38,208*i; p=c.project(m);u,v=np.round(p).astype(int);z=np.linalg.norm(m-c.o);r=int(c.K[0,0]*.0225/z)
  if not (r<u<c.w-r and r<v<c.h-r):continue
  q=int(3.2*r)
  patch=Image.fromarray(c.rgb).crop((u-q,v-q,u+q,v+q));out.paste(patch.resize((190,190)),(x,y));d.text((x+3,y+3),t+' '+c.name,fill='white',stroke_fill='black',stroke_width=1)
  for t0 in [0,90,180,270]:d.arc((x+56,y+56,x+134,y+134),t0-17,t0+17,fill='#fac66a',width=2)
out.save('dev/loss-samples.jpg',quality=93)
