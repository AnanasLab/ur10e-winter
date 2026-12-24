"""Exercise the same stdio protocol as Sorbonne Winter.app, using only the simulator."""
import json, struct, subprocess
import cv2, numpy as np

def send(cmd):
    proc.stdin.write(json.dumps(cmd).encode()+b'\n')
    proc.stdin.flush()

with subprocess.Popen(['./run','-m','sorbonne_control.manual'],stdin=subprocess.PIPE,stdout=subprocess.PIPE) as proc:
    try:
        send(['start','snowmen',0,False])
        playing = finishing = False
        for _ in range(250):
            size,n = struct.unpack('!II',proc.stdout.read(8))
            meta=json.loads(proc.stdout.read(size))
            if n:
                frame=cv2.imdecode(np.frombuffer(proc.stdout.read(n),np.uint8),1)
                assert frame.shape[1]==1024 and frame.std()>5
                send(['ack'])
            assert not meta['blocked'],meta['why']
            if meta['state']=='ready' and not playing:
                assert n and meta['tick']==0
                print('ready', frame.shape, flush=True)
                send(['play'])
                send(['keys','q'])
                playing=True
            if playing and not finishing and meta['tick']>=30:
                send(['finish'])
                finishing=True
            if meta['state']=='end' and n:
                assert finishing and meta['result']['status']=='finished'
                print('panel OK',meta['mode'],meta['tick'],frame.shape,flush=True)
                break
        else: raise TimeoutError('no final image')
    finally:
        if proc.poll() is None:send(['exit'])
        assert proc.wait(40)==0
