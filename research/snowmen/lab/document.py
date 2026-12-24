"""One content tree for an offline, script-free HTML report and a Markdown equivalent."""
from pathlib import Path
from html import escape
import re,base64
from audit import S,OUT
LAB=S/'lab'

def span(s):
    v = escape(str(s),quote=False)
    v = re.sub(r'`([^`]+)`',r'<code>\1</code>',v)
    return re.sub(r'\*\*(.+?)\*\*',r'<strong>\1</strong>',v)

class Document:
    def __init__(self,title,cards,sha,partial):
        self.parts=[];self.md=[];self.nav=[]
        self.title=title
        self.head='''<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light"><title>'''+escape(title)+' · UR10e Winter</title>\n<style>\n'+(LAB/'report.css').read_text()+'</style></head>\n<body id="top">\n<header><div class="hero">'+(LAB/'snowmark.svg').read_text()
        self.head+='<div class="eyebrow">UR10e Winter &nbsp; / &nbsp; Isaac Sim &nbsp; <span class="seal">·&nbsp; 19.12.2026</span></div>'
        self.head+='<h1>'+escape(title)+'</h1>'
        sub='Белые детали Guide v3 · 4 камеры · 420 с на попытку. Только симуляция, без физической руки и Unreal.'
        if partial:sub='ПРОМЕЖУТОЧНЫЙ РЕЗУЛЬТАТ. '+sub
        self.head+='<p class="subtitle">'+escape(sub)+'</p><div class="cards">'+''.join(f'<div><b>{escape(v)}</b><span>{escape(n)}</span></div>' for v,n in cards)+'</div>'
        self.head+='<div class="file"><b>Snowmen.zip</b> &nbsp;·&nbsp; SHA-256 &nbsp;'+sha+'</div></div></header>'
        self.md.extend(['# '+title+' · UR10e Winter','Isaac Sim · 19.12.2026 · '+sub,'  \n'.join('**'+v+'** — '+n for v,n in cards),'`Snowmen.zip` · SHA-256 `'+sha+'`'])
    def add(self,h,m):self.parts.append(h);self.md.append(m)
    def section(self,anchor,label,title):
        n=len(self.nav)+1
        self.nav.append(f'<a href="#{anchor}">{n:02d} · {escape(label)}</a>')
        self.add(('</section>\n' if n>1 else '')+f'<section id="{anchor}"><span class="sec">{n:02d} &nbsp; / &nbsp; {escape(label)}</span><h2>{span(title)}</h2>',f'## {n:02d}. '+title)
    def h(self,s):self.add('<h3>'+span(s)+'</h3>','### '+s)
    def p(self,s,cls=''):
        self.add('<p'+(f' class="{cls}"' if cls else '')+'>'+span(s)+'</p>',('> ' if cls in ('warn','note') else '')+s)
    def items(self,points,numbered=False):
        k='ol' if numbered else 'ul'
        self.add('<'+k+'>'+''.join('<li>'+span(s)+'</li>' for s in points)+'</'+k+'>','\n'.join((str(i+1)+'. ' if numbered else '- ')+s for i,s in enumerate(points)))
    def table(self,caption,cols,rows,cls=''):
        rows=list(rows);assert cols and rows and all(len(r)==len(cols) for r in rows)
        def line(cells):return '| '+' | '.join(str(t).replace('|','\\|') for t in cells)+' |'
        m=[line(cols),line(['---' if not i or cls=='text' else '---:' for i in range(len(cols))])]
        html='<div class="tablebox '+cls+'" tabindex="0" role="region" aria-label="'+escape(caption)+'"><table><thead><tr>'+''.join('<th scope="col">'+span(c)+'</th>' for c in cols)+'</tr></thead><tbody>'
        for row in rows:
            html+='<tr>'
            for i,s in enumerate(row):
                atr=''
                if cls=='results' and i==1:
                    good=len(set(str(s).split('/')))==1;atr=' class="'+('score' if good else 'miss')+'"'
                html+='<td'+atr+'>'+span(s)+'</td>'
            html+='</tr>';m.append(line(row))
        self.add(html+'</tbody></table></div>','\n'.join(m))
    def figure(self,name,title,caption,chart=None):
        if chart is None:
            raw=(OUT/name).read_bytes();assert raw[:2]==b'\xff\xd8'
            embed='<img alt="'+escape(title)+'" src="data:image/jpeg;base64,'+base64.b64encode(raw).decode()+'">'
        else: embed=chart
        self.add('<figure><div class="scroll" tabindex="0" role="group" aria-label="'+escape(title)+'">'+embed+'</div><figcaption>'+span(caption)+'</figcaption></figure>',f'![{title}](evidence/{name})\n\n'+caption)
    def code(self,text,lang='bash'):
        self.add('<pre tabindex="0"><code>'+escape(text)+'</code></pre>','```'+lang+'\n'+text+'\n```')
    def save(self,path):
        h=self.head+'\n<nav aria-label="Разделы">'+''.join(self.nav)+'</nav>\n<article>\n'+'\n'.join(self.parts)+'\n</section>\n</article>\n<footer><span>UR10e Winter · Снеговики · Isaac Sim · robot-lab</span><a href="#top">К началу ↑</a></footer></body></html>\n'
        path.with_suffix('.html').write_text(h)
        path.with_suffix('.md').write_text('\n\n'.join(self.md)+'\n')
