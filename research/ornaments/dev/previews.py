from data import *
from vision import cameras
from magnets import in_hand
from motion import offset, Z, fk
from hang import cap
from PIL import Image,ImageDraw
L=Image.new('RGB',(1408,7*220),'#1c3133');d=ImageDraw.Draw(L)
for i,t in enumerate(['arch-30-0-starcheck','arch-30-1-seen','arch-30-1-check','arch-30-2-seen','arch-30-2-dock2','arch-30-2-check','holly-29-10-check']):
 o,R,U=read(t);k,w,b,cup,tcp=U
 for j,c in enumerate(cameras(o)):
  iw=352;ih=round(iw*c.h/c.w);L.paste(Image.fromarray(c.rgb).resize((iw,ih)),(j*352,i*220))
  d.text((j*352+2,i*220+201),str(i)+' '+t+' '+c.name,fill='white',stroke_width=2,stroke_fill='#1c3133')
 if t.endswith('seen'):
  g=offset(w)+Z*.017;v=cap(w,b,g);f=fk(o['q'])[0][0];m=in_hand(cameras(o),f,g,v);print('correction',t,((m-v)*1e3).round(2))
  for c in cameras(o):
   print(c.name, 'centre', c.project(f[:,3]+f[:,:3]@g).round(1),'pole', c.project(f[:,3]+f[:,:3]@m).round(1),'before', c.project(f[:,3]+f[:,:3]@v).round(1))
L.save('dev/preview-arch.jpg',quality=84)
