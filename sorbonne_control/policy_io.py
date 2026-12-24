"""Participant side, inside a disposable CPU-only process."""

import json, sys, os, resource

sys.path.insert(0, "/packages")
resource.setrlimit(resource.RLIMIT_AS, (3 << 30, 3 << 30))
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
resource.setrlimit(resource.RLIMIT_NOFILE, (128, 128))
resource.setrlimit(resource.RLIMIT_CPU, (600, 605))
import numpy as np

source = sys.stdin.buffer
dest = sys.stdout
sys.stdout = sys.stderr


def emit(**msg):
    print(json.dumps(msg, allow_nan=False), file=dest, flush=True)


try:
    import runpy

    fn = runpy.run_path("/policy.py")["policy"]
    emit(ready=True)
    while True:
        header = source.readline()
        if not header:
            break
        obs = json.loads(header)
        for k in ("q", "dq", "q_image"):
            if obs[k] is not None:
                obs[k] = np.array(obs[k], dtype=float)
        ims = {}
        for name, shape in obs.pop("sizes").items():
            ims[name] = np.frombuffer(
                source.read(int(np.prod(shape))), dtype=np.uint8
            ).reshape(shape)
        obs.update(images=ims, image=next(iter(ims.values()), None))
        if "depth_sizes" in obs:
            obs["depth"] = {}
            for name, shape in obs.pop("depth_sizes").items():
                count = int(np.prod(shape))
                obs["depth"][name] = np.frombuffer(
                    source.read(count * 4), dtype=np.float32
                ).reshape(shape)
        out = fn(obs)
        if type(out) is dict and out == {"finish": True}:
            emit(finish=True)
        else:
            q, w = out
            emit(q_target=np.asarray(q, dtype=float).tolist(), gripper_width=float(w))
except BaseException as e:
    emit(error=(type(e).__name__ + ": " + str(e))[:320])
