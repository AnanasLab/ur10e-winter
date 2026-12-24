"""One private process per episode. The policy sees only serialized observations."""

import importlib.util
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from .control import target


def _worker(conn, path):
    def send(data):
        conn.send_bytes(json.dumps(data, allow_nan=False).encode())

    try:
        sys.path.insert(0, str(path.parent))
        spec = importlib.util.spec_from_file_location("participant_policy", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        policy = module.policy
        send(dict(ready=True))
        while True:
            obs = conn.recv()
            if obs is None:
                return
            result = policy(obs)
            if type(result) is dict:
                if set(result) != {"finish"} or result["finish"] is not True:
                    raise ValueError("Expected a joint target or finish=True")
                send({"finish": True})
                continue
            q, w = result
            target(q, w)
            send(dict(q_target=np.asarray(q, float).tolist(), gripper_width=float(w)))
    except (EOFError, BrokenPipeError):
        return
    except BaseException as e:
        send(dict(error=f"{type(e).__name__}: {e}"[:500]))
    finally:
        conn.close()


class Participant:
    def __init__(self, path, startup=30.0, allow_finish=False):
        self.allow_finish = allow_finish
        ctx = mp.get_context("spawn")
        self.conn, remote = ctx.Pipe()
        self.process = ctx.Process(target=_worker, args=(remote, Path(path).resolve()))
        self.pool = ThreadPoolExecutor(1)
        self.process.start()
        remote.close()
        try:
            if not self.conn.poll(startup):
                raise TimeoutError("Policy initialization timed out")
            if not self.read().get("ready"):
                raise ValueError("Invalid startup response")
        except BaseException:
            self.close()
            raise

    def read(self):
        try:
            reply = json.loads(self.conn.recv_bytes(4096))
        except (EOFError, OSError) as exc:
            raise RuntimeError("Participant disconnected") from exc
        if "error" in reply:
            raise RuntimeError(reply["error"])
        return reply

    def _infer(self, obs):
        self.conn.send(obs)
        reply = self.read()
        if reply.get("finish") is True and self.allow_finish:
            return reply
        target(reply["q_target"], reply["gripper_width"])
        return reply

    def decide(self, obs, timeout):
        start = time.monotonic()
        result = self.pool.submit(self._infer, obs).result(timeout=timeout)
        elapsed = time.monotonic() - start
        if elapsed > timeout:
            raise TimeoutError("Late result")
        return result, elapsed

    def close(self):
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(1)
            if self.process.is_alive():
                self.process.kill()
        self.process.join()
        self.conn.close()
        self.pool.shutdown()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
