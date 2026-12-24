"""Offline video export. No hardware and no modifications to Winter or its archive."""
import argparse
import concurrent.futures
import json
import math
import os
import sys
from pathlib import Path
import sqlite3
import subprocess as sp
import time
from contextlib import closing

SIM_CAMERAS = ('wrist','left','right','shoulder_down')
STAND_CAMERAS = (*SIM_CAMERAS,'shoulder_up')

def schedule(db, attempt, run):
    """Called once by the archive writer after the result or abort is durable."""
    import threading
    with (attempt/'video.log').open('x') as log:
        try:
            worker=sp.Popen([sys.executable, str(Path(__file__).resolve()), str(db.resolve()),
                             str(attempt.resolve()/'video'), '--run='+run, '--background'],
                            stdin=sp.DEVNULL, stdout=log, stderr=sp.STDOUT,
                            start_new_session=True, close_fds=True)
        except OSError as exc:
            print('Failed to launch export:',exc,file=log)
            raise
    # Reap workers in a long-lived session without holding up a one-shot dispatch.
    threading.Thread(target=worker.wait,daemon=True).start()

def encoder():
    # A listed encoder can still be unusable if the driver or device is missing.
    probe=sp.run(['ffmpeg','-nostdin','-v','error','-f','lavfi','-i','color=s=256x256',
                  '-frames:v','1','-c:v','h264_nvenc','-f','null','-'],stderr=sp.PIPE)
    if not probe.returncode:return 'h264_nvenc'
    print('NVENC unavailable, using libx264:',probe.stderr.decode(errors='replace'),file=sys.stderr)
    return 'libx264'

def is_sim(db):
    return bool(db.execute("SELECT 1 FROM samples WHERE stream='episode' LIMIT 1").fetchone())

def present(db,lo,hi):
    keys=SIM_CAMERAS if is_sim(db) else STAND_CAMERAS
    return [k for k in keys if db.execute(
        'SELECT 1 FROM samples WHERE stream=? AND t>=? AND t<? AND rgb IS NOT NULL LIMIT 1',
        (k,lo,hi)).fetchone()]

def connect(path):
    return sqlite3.connect(path.resolve(strict=True).as_uri()+'?mode=ro', uri=True)

def window(db,run):
    if is_sim(db):
        if run is not None: raise ValueError('Isaac stores one episode per file. Omit --run.')
        row=db.execute("SELECT t FROM samples WHERE stream='result' ORDER BY t LIMIT 1").fetchone()
        if not row:raise ValueError('Episode has not finished')
        return 0.,row[0]
    starts={}
    ends={}
    for stream,t,meta in db.execute("SELECT stream,t,meta FROM samples WHERE stream IN ('attempt','result','abort') ORDER BY t,rowid"):
        name=str(json.loads(meta)['run'])
        store=starts if stream=='attempt' else ends
        if name in store: raise ValueError('Ambiguous run ID')
        store[name]=t
    if run is None and len(starts)==1: run=next(iter(starts))
    if run not in starts or run not in ends:
        raise ValueError('Select a finished run with --run. Available: '+', '.join(k for k in starts if k in ends))
    return starts[run],ends[run]

def pngs(db,k,lo,hi):
    # Release the SQLite read snapshot often when another attempt is being written.
    after=math.nextafter(lo,-math.inf)
    while True:
        with closing(db.execute('SELECT t,meta,rgb FROM samples WHERE stream=? AND t>? AND t<? ORDER BY t LIMIT 30',(k,after,hi))) as batch:
            count=0
            for t,meta,rgb in batch:
                if t<=after or not rgb: raise ValueError('Non-monotone frame clock or empty RGB')
                after=t
                yield t,meta,rgb
                count+=1
        if count<30:return

def export_camera(k,args,start,end):
    begin=time.monotonic()
    video=args.out/(k+'.mp4')
    times=args.out/(k+'.jsonl')
    opts=['-c:v',args.encoder]
    if args.encoder=='h264_nvenc':
        opts+=['-preset','p4','-rc','vbr','-cq',str(args.quality),'-b:v','0']
    else:
        opts+=['-preset','veryfast','-crf',str(args.quality),'-threads',str(args.threads)]
    cmd=['ffmpeg','-nostdin','-v','error','-xerror','-f','image2pipe','-c:v','png',
         '-threads',str(args.threads),'-framerate','15','-i','pipe:0','-an','-filter_threads','1',
         '-vf','scale=out_color_matrix=bt709:out_range=tv,format=yuv420p','-colorspace','bt709',
         '-color_range','tv',*opts,'-g','30','-movflags','+faststart',str(video)]
    n=total=0
    with closing(connect(args.db)) as db, times.open('x') as out, sp.Popen(cmd,stdin=sp.PIPE) as p:
        with p.stdin:
            for t,meta,rgb in pngs(db,k,start,end):
                if not n: first=t
                seq=json.loads(meta)['seq']
                out.write(json.dumps(dict(frame=n,t=t,seq=seq),separators=(',',':'))+'\n')
                p.stdin.write(rgb)
                total+=len(rgb)
                n+=1
        if p.wait() or not n:raise RuntimeError('Encoding failed for '+k)
    info=json.loads(sp.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries',
        'stream=codec_name,nb_frames,width,height,duration','-of','json',str(video)]))['streams'][0]
    if info['codec_name']!='h264' or int(info['nb_frames'])!=n: raise RuntimeError('Frame count mismatch for '+k)
    return dict(camera=k,frames=n,first=first,last=t,png_bytes=total,mp4_bytes=video.stat().st_size,
                elapsed=time.monotonic()-begin,**info)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('db',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--run',help='Stand attempt ID from the attempt event')
    parser.add_argument('--encoder',choices=('h264_nvenc','libx264'),help='Default: NVENC if available, else libx264')
    parser.add_argument('--quality',type=int,default=28,help='H.264 CQ (NVENC) or CRF (x264), default 28.')
    parser.add_argument('--background',action='store_true',help='Serialize automatic exports at low priority')
    parser.add_argument('--jobs',type=int,default=2)
    parser.add_argument('--threads',type=int,default=2)
    parser.add_argument('--seconds',type=float,help='Optional interval from the beginning of an attempt')
    args=parser.parse_args()
    if not 1<=args.quality<=51:parser.error('Use a quality value from 1 through 51')
    if args.jobs<1 or args.threads<1:parser.error('Positive jobs and threads required')
    if args.seconds is not None and not (0<args.seconds<math.inf):parser.error('Invalid duration')
    if not args.background:
        export(args)
        return
    import fcntl,tempfile
    try:
        os.nice(10)
    except PermissionError:
        print('Cannot lower priority on this host',file=sys.stderr)
    queue=Path(tempfile.gettempdir())/('winter-video-'+str(os.getuid()))
    queue.mkdir(mode=0o700,exist_ok=True)
    print('Queued',args.run,flush=True)
    with (queue/'export.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        print('Encoding',args.run,flush=True)
        try:
            export(args)
        except Exception as exc:
            # Absence of a completed summary must be distinguishable from queued work.
            if not (args.out/'summary.json').exists():
                args.out.mkdir(mode=0o700,parents=True,exist_ok=True)
                publish(args.out,dict(run=args.run,status='failed',error=str(exc)))
            raise

def export(args):
    start=time.monotonic()
    with closing(connect(args.db)) as db:
        lo,hi=window(db,args.run)
        if args.seconds is not None:hi=min(hi,lo+args.seconds)
        keys=present(db,lo,hi)
        sim=is_sim(db)
        missing=[] if sim else [k for k in STAND_CAMERAS if k not in keys]
    if missing:
        print('Incomplete stand video. Missing streams: '+', '.join(missing),file=sys.stderr)
    args.out.mkdir(mode=0o700,parents=True,exist_ok=False)
    items=[]
    if keys:
        args.encoder=args.encoder or encoder()
        with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
            items=list(pool.map(lambda k:export_camera(k,args,lo,hi),keys))
    result=dict(start=lo,end=hi,run=args.run,elapsed_s=time.monotonic()-start,encoder=args.encoder,
                status='empty' if not keys else 'incomplete' if missing else 'complete',
                quality=args.quality,source='simulation' if sim else 'stand',missing_cameras=missing,
                jobs=args.jobs,threads=args.threads,nominal_fps=15,streams=items)
    publish(args.out,result)

def publish(out,result):
    temp=out/'summary.tmp'
    temp.write_text(json.dumps(result,indent=2))
    temp.rename(out/'summary.json')
    print(json.dumps(result),flush=True)

if __name__=='__main__':main()
