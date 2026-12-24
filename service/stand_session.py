"""One organizer-owned session for idle intervals and manually authorized runs."""
import argparse
import shlex
import threading
from pathlib import Path
from service.dispatch import dispatch
from service.observer import Server


def session(root, source, limit, read=input):
    with Server(root/'observe.sock',source) as server:
        listener=threading.Thread(target=server.serve_forever,daemon=True)
        listener.start()
        try:
            while True:
                line=read('Winter • путь к проекту ZIP или exit > ').strip()
                if line=='exit':return
                if not line:continue
                args=shlex.split(line)
                if len(args)!=1:raise ValueError('Expected one project path')
                import time
                job=argparse.Namespace(project=Path(args[0]),out=root/str(time.time_ns()),
                        backend='real',recording=None,limit=limit)
                # dispatch still verifies the ZIP and requires per-attempt confirmation.
                dispatch(job,observer=source)
        finally:
            server.shutdown()
            listener.join()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--limit',type=float,default=420)
    args=parser.parse_args()
    from backends.real import Observer
    args.out.mkdir(mode=0o700,parents=True,exist_ok=False)
    with Observer(recording=args.out/'session.sqlite') as source:
        session(args.out,source,args.limit)


if __name__=='__main__':main()
