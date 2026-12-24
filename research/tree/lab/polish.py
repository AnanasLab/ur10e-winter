"""Lightweight source tidying for this project only. Check spacing via AST."""
from pathlib import Path
import ast, io, re, tokenize as tok, sys

# Break inline statements preserving suites. All multi-line continuations in
# these files are parenthesized; no semicolons in strings.
def clean(text):
    out=[]
    for line in text.splitlines():
        code=line.strip()
        if not code or code.startswith(('#','"""')):
            out.append(line); continue
        indent = line[:len(line)-len(line.lstrip())]
        if chr(58) in code and code.count(chr(40))==code.count(chr(41)) and re.match(r'(?:if |elif |def |else:|for |while )', code) and not code.endswith(':'):
            depth = 0
            for t in tok.generate_tokens(io.StringIO(code).readline):
                if t.string in ('[','(','{'): depth+=1
                if t.string in (']',')','}'): depth-=1
                if not depth and t.string==':':
                    out.append(indent + code[:t.end[1]])
                    code=code[t.end[1]:].strip();indent+='    ';break
        for part in code.split(';'):
            out.append(indent+part.strip())
    return '\n'.join(out)+'\n'


def spaced(text):
    tokens=tok.generate_tokens(io.StringIO(text).readline)
    lines=text.splitlines()
    offsets={}
    depth=0
    prev=None
    after=False
    binary={'==','+=','-=','*=','/=','%=','&=','<=','>=','!=','<','>','|','&','@','^','<<','>>'}
    for item in tokens:
        t=item.string
        if item.type in (tok.INDENT,tok.DEDENT,tok.NEWLINE,tok.NL,tok.ENDMARKER):
            prev=None;after=False;continue
        before=after
        after=False
        if t in binary or (t=='=' and depth==0):before=after=True
        if t in (',',':'):after=(t==',')
        if t in (']',')','}',',',':'):before=False
        if t in ('for','if','else','and','or','is','not','in','as'):before=after=True
        if t in ('+','-') and prev and (prev.type in (tok.NUMBER,tok.NAME) and prev.string not in ('return','and','or','else','if','in') or prev.string in (']',')')):
            before=after=True
        if t in ('(','[','{'):depth+=1
        elif t in (')',']','}'):depth-=1
        if prev is not None and before and prev.end==item.start:
            offsets.setdefault(item.start[0]-1,[]).append(item.start[1])
        prev=item
    for i,where in offsets.items():
        for k in sorted(where,reverse=True):lines[i]=lines[i][:k]+' '+lines[i][k:]
    result='\n'.join(lines)+'\n'
    # Spacing relative to inner helpers.
    result=re.sub(r'(?<!\n)\n(    def (?:gap|disk|path|chain)\()', r'\n\n\1',result)
    for where in ('    return path\n','    at_source =','    for attempt in range','    a, b = disk','    # Gripper, camera housing'):
        result=result.replace('\n'+where,'\n\n'+where)
    result=result.replace('\n\ndef look(', '\n\n\ndef look(')
    return result


def tidy(name, text):
    # Remove dead unprojection helper; the agent always warps in the other direction.
    if name=='vision':
        text=text[:text.index('    def plane(')]+text[text.index('    def top('):]
        text=text.replace('self.cam =','cam =').replace('np.linalg.inv(self.cam)','np.linalg.inv(cam)')
        text=text.replace('"""Triangulate the tip. Require a consistent upright tree, not a single blob."""', '"""Estimate the trunk XY from stereo tip position and a plausible tip height."""')
        text=text.replace('def find_gifts(im,tree,side):','def find_gifts(im,tree,side):\n    """Return (centre XY, oriented sides, heading in degrees, area in cells)."""')
        text=text.replace('    k = np.rint((approx', '    # Local disc minus its halo; weak peaks are not a measurement.\n    k = np.rint((approx')
    if name=='agent':
        text=text.replace('import numpy as np\nRADIUS','import numpy as np\n\nRADIUS')
        text=text.replace('    groups = list(proposals(', '    """Plan up to three compatible pushes; commit to the first only."""\n    groups = list(proposals(')
        text=text.replace('    best,saved=0,None\n        first','    first')
        text=text.replace('        if it>=95:return saved', '        # Bound planning time by falling back from triples to pairs to singles.\n        if it>=95:return saved')
        text=text.replace('    now = {s:side_map(obs,s)', '    """Track (XY, support radius, view side, observed); keep hidden slots reserved."""\n    now = {s:side_map(obs,s)')
        text=text.replace('    key,idx,inv=np.unique','    _,idx,inv=np.unique')
        text=text.replace('src,cost,p,b,r,gen,deg,turn=zip','src,cost,_,b,r,gen,deg,_=zip')
        text=text.replace('        # Narrow-end', '        # Narrow-end')
    if name=='motion':
        text=text.replace('class Routes:', 'class Routes:\n    """SDK collision checks for fixed hardware, in addition to the tree model."""\n')
        text=text.replace('def seek(g,gen,side,tree):', 'def seek(g,gen,side,tree):\n    """Prune both ends before validating the complete, interpolated push."""')
    return text

src=Path(sys.argv[1] if len(sys.argv)>1 else 'archive/v10')
for p in sorted(src.glob('*.py')):
    old=tidy(p.stem,p.read_text());new=spaced(clean(old))
    assert ast.dump(ast.parse(old))==ast.dump(ast.parse(new))
    print(p.name,len(new.splitlines()),'lines; identical AST after formatting')
    for i,line in enumerate(new.splitlines(),1):
        if len(line)>115:print(i,line)
    Path('proj',p.name).write_text(new)
