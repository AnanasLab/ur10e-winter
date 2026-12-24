"""Lightweight source tidy; insist the syntax tree stays unchanged."""
from pathlib import Path
import io, ast, tokenize as tok, re


def clean(text):
    out=[]; prev=None; stack=[]
    for line in text.splitlines():
        start=' '*(len(line)-len(line.lstrip()));line=line.strip()
        if line.startswith('#') or not line:
            out.append(start+line if line else '');continue
        depth=len(stack)
        t=tok.generate_tokens(io.StringIO(line).readline)
        parts=[]
        try:
            for k, s, a, b, raw in t:
                if k in (tok.NEWLINE,tok.ENDMARKER,tok.NL,tok.INDENT,tok.DEDENT):continue
                if k==tok.NUMBER and s.startswith('.'):s='0'+s
                if k==tok.NUMBER and s.endswith('.'):s+='0'
                sep=' '
                if not parts or prev in ['.','(','[','{','**','~','unary','kwarg',':'] or s in ['.',',',')',']','}',':',';','**']:sep=''
                if s in ['(','['] and parts and (prev in [']',')'] or re.match('[a-zA-Z_]',prev)) and prev not in ['if','for','from','in','return','yield','else','not','or','and','elif','while','assert','is','as','import','lambda']:sep=''
                if s=='=' and stack and stack[-1]=='(':sidx='kwarg';sep=''
                elif s in ('+','-','*','**') and prev in ['(','[','{',':',',','return','+','-','*','**','/','@','==','!=','<','>','<=','>=','=','kwarg','yield','else',None,'unary']:sidx='unary'
                elif s=='*' and prev in ['import']:sidx='unary'
                else:sidx=s
                if s in ['(','[','{']:stack.append(s)
                if s in [')',']','}']:stack.pop()
                if s==';' or (not stack and s==':' and line.split(' ',1)[0] in ('if','else:','elif','while','for','try','except','with')):
                    if s==':':parts.append(s);more=True
                    else:more=False
                    out.append(start+''.join(parts));parts=[];prev=None
                    if more:start+='    '
                    continue
                if prev==':' and (not stack or stack[-1]!='['):sep=' '
                if k==tok.COMMENT:sep='  '
                if s=='@' and not parts:sidx='unary'
                if s=='@' and not parts:sep=''
                parts.append(sep+s);prev=sidx
        except tok.TokenError:pass
        if parts:
            if not start and line.startswith(('def ','class ','@')) and out and not out[-1].startswith('@'):
                while out and not out[-1]:out.pop()
                out.extend(['',''])
            out.append(start+''.join(parts))
        prev=None
    return '\n'.join(out)+'\n'

for p in Path('code').glob('*.py'):
    if p.name=='agent.py':continue
    s=p.read_text();q=clean(s)
    try:
        assert ast.dump(ast.parse(s))==ast.dump(ast.parse(q)), p
    except Exception:
        Path('dev/unfmt.txt').write_text(q);raise
    p.write_text(q)
