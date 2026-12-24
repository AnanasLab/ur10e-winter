"""Small renderer for the report's own markdown subset. All graphics embedded."""
from html import escape as e
from html.parser import HTMLParser
from pathlib import Path
import base64,re

def inline(s):
    out=[];pos=0
    for m in re.finditer(r'`([^`]+)`|\*\*([^*]+)\*\*|\[([^\]]+)\]\(([^)]+)\)',s):
        out.append(e(s[pos:m.start()]));pos=m.end()
        code,b,label,url=m.groups()
        if code:out.append('<code>'+e(code)+'</code>')
        elif b:out.append('<strong>'+e(b)+'</strong>')
        else:out.append('<a href="'+e(url)+'">'+e(label)+'</a>')
    return ''.join(out)+e(s[pos:])

def img(s):
    alt,path=re.fullmatch(r'!\[(.*)\]\(([^)]+)\)',s).groups()
    mime={'.jpg':'image/jpeg','.png':'image/png'}[Path(path).suffix]
    data=base64.b64encode(Path(path).read_bytes()).decode('ascii')
    return f'<figure><img alt="{e(alt)}" loading="lazy" src="data:{mime};base64,{data}"><figcaption>{e(alt)}</figcaption></figure>'

def block(p):
    if p.startswith('```bash\n'):
        assert p.endswith('\n```');return '<pre><code>'+e(p[8:-4])+'</code></pre>'
    if p.startswith('!['):return img(p)
    if p.startswith('|'):
        a=[[inline(c.strip()) for c in r.strip('|').split('|')] for r in p.splitlines()]
        assert len(a)>2 and len({len(r) for r in a})==1
        def cells(row,tag):return '<tr>'+''.join(f'<{tag}>{v}</{tag}>' for v in row)+'</tr>'
        return '<div class="scroll"><table><thead>'+cells(a[0],'th')+'</thead><tbody>'+''.join(cells(r,'td') for r in a[2:])+'</tbody></table></div>'
    if re.match(r'^([0-9]+\.|-) ',p):
        tag='ul' if p.startswith('-') else 'ol'
        return f'<{tag}>'+''.join('<li>'+inline(re.sub(r'^([0-9]+\.|-) ','',r))+'</li>' for r in p.splitlines())+f'</{tag}>'
    return '<p>'+inline(p)+'</p>'

def render(md):
    parts=[s.strip() for s in re.split('\n\n+',md.strip()) if s.strip()];out=[];nav=[];j=0;opened=False
    for p in parts:
        if p.startswith('# '):out.append('<h1>'+e(p[2:])+'</h1>')
        elif p.startswith('## '):
            j+=1
            title=e(p[3:]);assert '\n' not in title
            if opened:out.append('</section>')
            out.append(f'<section id="s{j}"><h2><span>{j:02}</span>{title}</h2>')
            nav.append(f'<a href="#s{j}">{title}</a>');opened=True
        else:out.append(block(p))
    if opened:out.append('</section>')
    return '\n'.join(out),''.join(nav)

def webpage(md,stats,css):
    body,nav=render(md)
    badges=''.join(f'<div><b>{e(str(x))}</b><small>{e(label)}</small></div>' for x,label in stats)
    return f'''<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Fir · Игрушки на ёлку — UR10e Winter</title><style>{css}</style></head>
<body id="top"><header><div class="wrap"><div class="eyebrow">UR10e Winter <i></i> robot-lab <i></i> 19 декабря 2026</div><div class="headline">Fir <span>Игрушки на ёлку</span></div><div class="stats">{badges}</div><div class="controls"><div>Isaac Sim · service.dispatch · вне рейтинга</div><a href="ornaments.zip" download>Скачать ZIP ↓</a></div></div></header>
<div class="wrap columns"><aside><nav><b>Отчёт</b>{nav}<a href="REPORT.md">Версия Markdown ↗</a></nav></aside><main>{body}</main></div><footer><div class="wrap">Fir &nbsp; / &nbsp; UR10e Winter · Проверено только в Isaac Sim <a href="#top">К началу ↑</a></div></footer></body></html>'''

class Check(HTMLParser):
    def __init__(self):
        super().__init__();self.ids=set();self.links=set();self.stack=[];self.images=0
    def handle_starttag(self,tag,attributes):
        a=dict(attributes)
        if 'id' in a:assert a['id'] not in self.ids;self.ids.add(a['id'])
        if 'href' in a:self.links.add(a['href'])
        if tag=='img':
            imagestr=a['src'];assert imagestr.startswith('data:image/');assert len(base64.b64decode(imagestr.split(',')[1],validate=True))>100
            self.images+=1
        if tag not in {'meta','i-void','img','br','hr','input'}:self.stack.append(tag)
    def handle_endtag(self,tag):assert self.stack.pop()==tag
    def verify(self,html):
        self.feed(html);self.close();assert not self.stack
        for x in self.links:
            if x.startswith('#'):assert x[1:] in self.ids,x
            else:assert Path(x).exists(),x
        print('HTML valid: images',self.images,'relative links',len(self.links),'sections and ids',len(self.ids))
