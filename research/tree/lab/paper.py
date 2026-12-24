"""Minimal dual HTML/Markdown typesetter. All pictures are embedded in the HTML."""
from base64 import b64encode
from pathlib import Path
from html import escape as esc
import re

ROOT=Path(__file__).resolve().parents[1]
CSS='''
:root{color-scheme:light;--text:#142f36;--muted:#425d60;--green:#116249;--pale:#e2f1e7;--rule:#d6e1d9;--cream:#fcfbf6;--rust:#8c3d20}
*{box-sizing:border-box}body{margin:0;background:var(--cream);font:17px/1.53 -apple-system,BlinkMacSystemFont,"Segoe UI",system-ui,sans-serif;color:var(--text);-webkit-font-smoothing:antialiased}
header{background:#102e36;color:var(--cream);border-bottom:5px solid #8ccfad}main,header>div,footer{max-width:1070px;margin:auto;padding:0 40px}header>div{padding-top:38px;padding-bottom:32px}
.badge{font-size:.77rem;letter-spacing:.13em;color:#93ddb2;font-weight:700;text-transform:uppercase;display:flex;flex-wrap:wrap;justify-content:space-between;gap:12px}
h1,h2,h3,p,pre{margin:0}h1{font-size:clamp(35px,5vw,57px);font-weight:770;line-height:1.04;letter-spacing:-.043em;margin:28px 0 15px}header p{max-width:820px;color:#e6f4ea;font-size:1.06rem}
.kpi{display:grid;grid-template-columns:repeat(4,1fr);gap:20px;margin-top:30px;font-variant-numeric:tabular-nums}.kpi div{border-top:1px solid #658384;padding:13px 0 0}.kpi b{font-size:clamp(25px,3vw,34px);line-height:1.3}.kpi span{display:block;color:#a6d9cd;font-size:.9rem}
nav{display:flex;gap:8px 26px;flex-wrap:wrap;padding:16px 0 14px;border-bottom:1px solid var(--rule);font-size:.9rem;font-weight:650}nav a{text-decoration:none}a{color:var(--green);text-underline-offset:.2em}a:focus,a:hover{text-decoration:underline}
section{padding:34px 0 31px;border-bottom:1px solid var(--rule);scroll-margin-top:14px}h2,h3{letter-spacing:-.025em;line-height:1.22;break-after:avoid-page}h2{font-size:clamp(23px,3.8vw,32px);margin-bottom:19px}h2 span{color:var(--green);font-weight:550;font-size:70%;margin-right:15px;letter-spacing:.01em}h3{margin:22px 0 10px;font-size:1.24rem}
p{margin:11px 0;max-width:90ch;text-wrap:pretty}p:first-child{margin-top:0}p:last-child{margin-bottom:0}li{margin:8px 0}ul,ol{padding-left:24px;margin:9px 0 0}li::marker{font-weight:bold;color:var(--green)}strong{font-weight:720}code,pre{font: .9em/1.48 ui-monospace,"SF Mono",Menlo,Consolas,monospace;font-variant-ligatures:none}code{color:#154758;background:#e6eeed;padding:.1em .30em;border-radius:.2em;overflow-wrap:anywhere}pre{background:#102e36;color:#e5fff4;padding:18px;border-radius:10px;font-size:.82rem;overflow:auto;tab-size:2;margin:16px 0;break-inside:avoid}aside{background:var(--pale);border-left:4px solid var(--green);padding:17px 22px;margin-top:20px;max-width:97ch;break-inside:avoid}
.tablebox{overflow-x:auto;margin:18px 0;border-radius:9px;border:1px solid var(--rule);background:white;break-inside:avoid-page}table{width:100%;border-collapse:collapse;font-size:.93rem;line-height:1.4;font-variant-numeric:tabular-nums}th,td{text-align:left;padding:10px 12px;vertical-align:middle;border-bottom:1px solid #e6ebe7}th{background:#e8f0ea;color:#2b5044;font-weight:640;font-size:.9rem}tr:last-child td{border-bottom:none}th.n,td.n{text-align:right;white-space:nowrap}td:first-child{font-weight:620}tr:hover td{background:#f4f9f4}.sc{font-weight:760;color:var(--green);white-space:nowrap}.dots{margin-left:10px;display:inline-grid;grid-template-columns:repeat(7,8px);gap:3px;vertical-align:middle}.dots i{display:block;width:8px;height:13px;background:#dfe9e3;border-radius:3px}.dots .on{background:#268260}
figure{margin:22px auto 15px;max-width:920px;break-inside:avoid}figure img{display:block;max-width:100%;height:auto;margin:auto;border:1px solid var(--rule);border-radius:8px}figure.small{max-width:780px}figcaption{color:var(--muted);font-size:.9rem;margin:10px 0}footer{padding-top:20px;padding-bottom:40px;font-size:.83rem;color:var(--muted);overflow-wrap:anywhere}
@media(max-width:680px){body{font-size:16px}main,header>div,footer{padding-left:19px;padding-right:19px}.kpi{grid-template-columns:1fr 1fr}.badge{gap:4px;letter-spacing:.07em}nav{gap:8px 17px}td,th{padding:8px}section{padding:26px 0}aside{padding:13px}.dots{display:none}}
@page{size:A4;margin:13mm 15mm 15mm} @media print{body{font-size:10pt;background:white}main,header>div,footer{margin:0;padding:0;max-width:none}header{color:var(--text);background:white;padding-bottom:10pt}header p,.kpi span,.badge{color:var(--muted)}nav{display:none}h1{font-size:25pt;margin:12pt 0 8pt}h2{font-size:17pt}h3{font-size:12pt}.kpi{margin-top:10pt}.kpi b{font-size:16pt}.kpi span,figcaption{font-size:9pt}section{padding:14pt 0}aside{padding:7pt}p{orphans:3;widows:3}.tablebox{overflow:visible}table,th,td{font-size:8.5pt}th,td{padding:4pt 5pt}.dots{display:none}figure,figure.small{max-width:100%}figure img{max-height:136mm}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#eef5f1;color:var(--text);font-size:8pt}footer{padding-top:10pt}}
'''


def rich(s):
    s=esc(str(s));s=re.sub(r'`([^`]+)`',r'<code>\1</code>',s)
    return re.sub(r'\*\*(.+?)\*\*',r'<strong>\1</strong>',s)


class Paper:
    def __init__(self,title,kicker,blurb,metrics):
        self.title=title;self.sections=[];self.cards=[];self.content=[]
        self.head='<div class="badge"><span>FirLane &nbsp; / &nbsp; UR10e Winter</span><span>'+esc(kicker)+'</span></div><h1>'+esc(title)+'</h1><p>'+esc(blurb)+'</p>'
        self.head+='<div class="kpi">'+''.join('<div><b>'+esc(x)+'</b><span>'+esc(label)+'</span></div>' for x,label in metrics)+'</div>'
        self.md=['# FirLane · '+title,'UR10e Winter · '+kicker,blurb,' · '.join('**'+v+'** '+k for v,k in metrics)]
    def section(self,anchor,title,short):
        if self.sections:self.content.append('</section>')
        self.sections.append((anchor,short));n=len(self.sections)
        self.content.append(f'<section id="{esc(anchor)}"><h2><span>{n:02d}</span>{esc(title)}</h2>')
        self.md.append('## '+title)
    def h(self,s):self.md.append('### '+s);self.content.append('<h3>'+esc(s)+'</h3>')
    def p(self,s):self.md.append(s);self.content.append('<p>'+rich(s)+'</p>')
    def note(self,s):self.md.append('> '+s);self.content.append('<aside>'+rich(s)+'</aside>')
    def code(self,s):self.md.append('```bash\n'+s+'\n```');self.content.append('<pre>'+esc(s)+'</pre>')
    def items(self,points,numbered=False):
        self.md.append('\n'.join((f'{j+1}. ' if numbered else '- ')+s for j,s in enumerate(points)))
        k='ol' if numbered else 'ul';self.content.append('<'+k+'>'+''.join('<li>'+rich(s)+'</li>'for s in points)+'</'+k+'>')
    def figure(self,name,alt,caption,small=False):
        file=ROOT/'evidence'/name; data=b64encode(file.read_bytes()).decode('ascii');ext={'jpg':'jpeg','png':'png'}[file.suffix[1:]]
        self.md.append(f'![{alt}](evidence/{name})\n\n'+caption)
        css=' class="small"' if small else ''
        self.content.append(f'<figure{css}><img src="data:image/{ext};base64,{data}" alt="{esc(alt)}"><figcaption>{rich(caption)}</figcaption></figure>')
    def table(self,fields,rows,right=(),meter=None):
        def line(cells):return '| '+' | '.join(str(t).replace('|','\\|') for t in cells)+' |'
        self.md.append('\n'.join([line(fields),line(['---:' if i in right else '---' for i in range(len(fields))])]+[line(row) for row in rows]))
        def cell(i,v,th=False):
            tag='th' if th else 'td';c=' class="n"' if i in right else '';val=rich(v)
            if i==meter and not th:
                count=int(str(v).split('/')[0]);vis='<i class="on"></i>'*count+'<i></i>'*(7-count)
                val=f'<span class="sc">{val}</span><span class="dots" aria-hidden="true">{vis}</span>'
            return f'<{tag}{c}>'+val+f'</{tag}>'
        hdr=''.join(cell(i,f,True) for i,f in enumerate(fields));body=''.join('<tr>'+''.join(cell(i,t) for i,t in enumerate(row))+'</tr>' for row in rows)
        self.content.append('<div class="tablebox"><table><thead><tr>'+hdr+'</tr></thead><tbody>'+body+'</tbody></table></div>')
    def save(self,stem,foot):
        nav='<nav aria-label="Разделы">'+''.join(f'<a href="#{esc(x)}">{esc(t)}</a>'for x,t in self.sections)+'</nav>'
        body='\n'.join(self.content)+'\n</section>'
        page=f'''<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>FirLane · {esc(self.title)}</title><style>{CSS}</style></head>
<body><header><div>{self.head}</div></header><main>{nav}{body}</main><footer>{esc(foot)}</footer></body></html>\n'''
        (ROOT/(stem+'.html')).write_text(page);(ROOT/(stem+'.md')).write_text('\n\n'.join(self.md+['---',foot])+'\n')
