"""Portable project + pinned Winter worker. Never import team code in this process."""
from pathlib import Path,PurePosixPath
import json,io,zipfile,hashlib,stat
LOCK={'numpy':'2.5.5','scipy':'1.18.1','opencv-python-headless':'5.1.0.95','pillow':'13.0.0','mujoco':'4.1.0'}
LIMIT=128*1024**2
TASKS={'ornaments','snowmen','gifts','ring','tree'}
CAMS=['wrist','shoulder_down','left','right']
def sha(b):return hashlib.sha256(b).hexdigest()

def validate(blob,dst=None):
    if not 0<len(blob)<=LIMIT:raise ValueError('128 MiB compressed limit')
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        entries=z.infolist()
        if len(entries)>1500 or sum(i.file_size for i in entries)>2*LIMIT:raise ValueError('project size')
        data={}
        for i in entries:
            name=i.filename
            p=PurePosixPath(name)
            if (not name or not p.parts or name!=i.orig_filename or not name.isprintable()
                or len(name.encode('utf8'))>1024 or any(len(part.encode('utf8'))>255 for part in p.parts)
                or p.is_absolute() or '..' in p.parts or name!=p.as_posix() or
                '\\' in name or name in data or i.is_dir() or stat.S_ISLNK(i.external_attr>>16) or
                i.compress_type not in (0,8) or i.flag_bits&1):raise ValueError('invalid project path')
            if name=='winter.json' and i.file_size>2*1024**2:raise ValueError('manifest size')
            data[name]=z.read(i)
        if 'winter.json' not in data:raise ValueError('winter.json')
        if any(str(parent) in data for name in data for parent in PurePosixPath(name).parents):
            raise ValueError('file and directory conflict')
        meta=json.loads(data.pop('winter.json'))
        if not isinstance(meta,dict) or meta.get('format')!='winter-project-v2':raise ValueError('format')
        if not isinstance(meta['team'],str) or not meta['team'].strip() or not meta['team'].isprintable() or len(meta['team'])>64:raise ValueError('team')
        if meta['task'] not in TASKS:raise ValueError('task')
        if not isinstance(meta['entry'],str) or meta['entry'].count(':')!=1:raise ValueError('entry')
        code,symbol=meta['entry'].split(':')
        if code not in data or not code.endswith('.py') or not symbol.isidentifier():raise ValueError('entry')
        if meta['mode'] not in ['gym','policy'] or meta['resources']!={'profile':'cpu-v1','memory_mib':3072}:raise ValueError('runtime')
        streams=meta['cameras']
        if not isinstance(streams,list) or not set(streams)<=set(CAMS) or len(set(streams))!=len(streams):raise ValueError('cameras')
        if meta['lock']!=LOCK:raise ValueError('dependency lock')
        if meta['files']!={k:sha(v) for k,v in data.items()}:raise ValueError('checksum')
        if meta['weights']!=sorted(k for k in data if k.endswith(('.onnx','.npz','.safetensors','.pt','.pth'))):raise ValueError('weights')
        if dst is not None:
            dst.mkdir(mode=0o700,parents=True,exist_ok=False)
            for k,v in data.items():
                target=dst/k
                target.parent.mkdir(parents=True,exist_ok=True)
                with target.open('xb') as f:f.write(v)
            (dst/'winter.json').write_text(json.dumps(meta))
    return meta

def pack(root,destination,task,team,entry,mode,cameras):
    if root.is_symlink() or not root.is_dir():raise ValueError('project directory')
    if root.resolve() in destination.resolve().parents:raise ValueError('write archive outside project')
    blob=project_bytes(root,task,team,entry,mode,cameras)
    with destination.open('xb') as f:f.write(blob)
    print(destination,len(blob),sha(blob))

def project_bytes(root,task,team,entry,mode,cameras):
    if root.is_symlink() or not root.is_dir():raise ValueError('project directory')
    data={}
    for p in sorted(root.rglob('*')):
        if p.is_symlink():raise ValueError('project symlink')
        name=p.relative_to(root)
        if not p.is_file() or any(x.startswith('.') or x=='__pycache__' for x in name.parts) or p.suffix=='.pyc' or name.as_posix()=='winter.json':continue
        data[name.as_posix()]=p.read_bytes()
    meta=dict(format='winter-project-v2',task=task,team=team,entry=entry,mode=mode,lock=LOCK,
              resources=dict(profile='cpu-v1',memory_mib=3072),cameras=cameras,
              weights=sorted(k for k in data if k.endswith(('.onnx','.npz','.safetensors','.pt','.pth'))),
              files={k:sha(v) for k,v in data.items()})
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,'w') as z:
        for name,value in dict(data,**{'winter.json':json.dumps(meta).encode()}).items():
            z.writestr(zipfile.ZipInfo(name),value,compress_type=8)
    blob=buf.getvalue()
    validate(blob)
    return blob
if __name__=='__main__':
    import argparse
    a=argparse.ArgumentParser()
    a.add_argument('folder',type=Path);a.add_argument('output',type=Path)
    a.add_argument('--team',required=True);a.add_argument('--task',required=True,choices=sorted(TASKS))
    a.add_argument('--entry',default='agent.py:run')
    a.add_argument('--mode',choices=['gym','policy'],default='gym')
    a.add_argument('--cameras',nargs='*',default=CAMS)
    p=a.parse_args()
    pack(p.folder,p.output,p.task,p.team,p.entry,p.mode,p.cameras)
