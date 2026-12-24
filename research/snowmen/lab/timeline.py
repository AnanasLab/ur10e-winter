"""Shared 0..422 s time scale: commands and the last continuous contacts from the actual judge."""
from audit import read, OUT
from xml.sax.saxutils import escape
from xml.etree import ElementTree as ET

def chart(rows):
    n=len(rows);W=1270;H=140+n*112+24; bx=158;span=924; K=span/422;top=124
    x=lambda t:round(bx+t*K,3)
    out=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img" aria-labelledby="ts td"><title id="ts">Штатные эпизоды: время команд и зачёта</title><desc id="td">Сверху — полосы движения, снизу — отметки начала непрерывных сборок. Числа справа — время остановки политики в секундах.</desc>']
    out.append('<g font-family="Inter,DejaVu Sans,Arial,sans-serif">')
    def rect(xx,y,w,h,fill,tip=None,r=0):
        a=(f'<title>{escape(tip)}</title>' if tip else '')
        out.append(f'<rect x="{xx}" y="{y}" width="{max(.2,w):.3f}" height="{h}" rx="{r}" fill="{fill}">{a}</rect>')
    def line(xx,a,b,col,sw=1,dash=''):
        out.append(f'<path d="M{xx} {a} V{b}" stroke="{col}" stroke-width="{sw}" stroke-dasharray="{dash or "none"}"/>')
    def text(xx,y,s,fs=16,fill='#ccd8e4',weight=400,anchor='start'):
        out.append(f'<text x="{xx}" y="{y}" font-size="{fs}" fill="{fill}" font-weight="{weight}" text-anchor="{anchor}">{escape(s)}</text>')
    dark='#081729';mid='#112840';mist='#abc3d8';white='#f3fcff';teal='#4ee1c3';arm='#69adee';jaw='#ffbd68';hold='#da9af4';grid='#2a435b';red='#ff7684'
    rect(0,0,W,H,dark,r=15)
    text(32,42,'Модельное время, с',21,white,650)
    for dx,col,what in [(322,arm,'Рука'),(446,jaw,'Захват'),(587,teal,'Сохранённые сборки'),(901,hold,'Проверка +2 с')]:
        rect(dx,28,21,14,col,r=3);text(dx+31,42,what,17,white)
    text(32,97,'Сцена',16,mist);text(W-38,97,'Стоп, с',16,mist,400,'end')
    for j in range(n): rect(16,top-5+112*j,W-32,100,mid,r=8)
    for t in range(0,421,60):
        text(x(t),97,str(t),16,mist,400,'middle');line(x(t),110,H-28,grid,1.3,'4 4')
    for j,d in enumerate(rows):
        yy=top+j*112;stop=d['stop_s'];seed=d['seed']
        text(32,yy+33,'№ '+str(seed),22,white,670)
        text(32,yy+71,str(d['score'])+' / '+str(d['maximum']),19,teal if d['score']==d['maximum'] else jaw,600)
        text(W-38,yy+35,('%.3f'%stop).replace('.',','),20,white,550,'end')
        text(W-38,yy+70,str(d['commands'])+' ком.',16,mist,400,'end')
        rect(bx,yy+12,stop*K,20,grid)
        for a,b,ch,status,reason in d['timeline']:
            col=(arm if ch=='arm' else jaw) if status=='succeeded' else red
            name={'arm':'рука','gripper':'захват','other':'команда'}[ch]
            rect(x(a),yy+12,(b-a)*K,20,col,f'{a:.3f}–{b:.3f} с: {name}, {status} {reason}')
        rect(x(stop),yy+4,2*K,83,hold,f'Проверка после финиша: 2 с')
        line(x(stop),yy+4,yy+87,white,1.25)
        # One lane per physical base. The last continued tuple gets a bright marker.
        for key,a,b,keep in sorted(d['intervals'],key=lambda item:item[1]):
            dy=yy+43+int(key[4:])*9; col=teal if keep else '#a67265'
            tip=f'{key} · {a:.3f}–{b:.3f} с, '+('зачёт' if keep else 'непродолжительный контакт')
            rect(x(a),dy,(b-a)*K,5,col,tip,r=1.5)
            if keep:out.append(f'<circle cx="{x(a)}" cy="{dy+2.5}" r="4.2" fill="{col}"><title>{escape(tip)}</title></circle>')
    out.append('</g></svg>');s=''.join(out);ET.fromstring(s);return s

if __name__=='__main__':
    a=read(True);rows=a['results'];(OUT/'timeline.svg').write_text(chart(rows));print('timeline',len(rows),'rows',sum(d['commands'] for d in rows),'commands')
