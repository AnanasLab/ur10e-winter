"""Physical observer. No arm inputs. Frame times are arrival minus measured delays."""
import fcntl,sys,time,os,threading,contextlib,socket
from pathlib import Path
import numpy as np
from collections import deque
from runtime.history import History
from sorbonne_control.readout import rtde
from sorbonne_control.station import hermite,DELAYS
from rig import profile,extrinsics
from sorbonne_control.environment import POLICY_HZ as OBSERVATION_HZ

OBSERVATION_PERIOD = 1.0 / OBSERVATION_HZ

def rgb_driver(root):
    """Use the versioned upright V4L2 feed with the station's USB wiring."""
    from importlib.util import module_from_spec, spec_from_file_location
    path = (Path(__file__).resolve().parents[2] /
            "scene/source/video/chess-white-1210/live/cameras.py")
    spec = spec_from_file_location("winter_rgb_driver", path)
    driver = module_from_spec(spec)
    sys.path.insert(0, str(root))
    try:
        import camera_rig
        spec.loader.exec_module(driver)
    finally:
        sys.path.pop(0)
    return driver, camera_rig


def exposure_pose(samples, stamp):
    """Match a host exposure to RTDE acquisition times, without extrapolation."""
    if len(samples) < 2:
        return None
    # Received packets can queue behind a camera worker. The least delayed
    # arrival in the recent window estimates the local clock offset. Leave
    # the original arrival timestamps untouched for the telemetry watchdog.
    offset = min(s['t'] - s['controller_s'] for s in samples)
    target = stamp - offset
    after = None
    for before in reversed(samples):
        t0 = before['controller_s']
        if t0 <= target:
            if after is None or not before['normal'] or not after['normal']:
                return None
            t1 = after['controller_s']
            if not 0 < t1 - t0 < .02:
                return None
            return hermite((t0, before['q'], before['v']),
                           (t1, after['q'], after['v']), target)
        after = before
    return None

class Observer(History):
    def __init__(self,root=Path.home()/'chess-play/current/live',*,recording=None):
        super().__init__()
        self.root=root
        self.calibration=profile()
        self.feeds={}
        self.devices={}
        self.reopened={}
        self.recording=recording
        self.stack=contextlib.ExitStack()
        self.states=[]
        self._state_samples = deque()
        self._next_public_state = None
        self.telemetry_epoch = 0

    def _packets(self):
        """Retry only the output subscription, including a late controller boot."""
        while not self.stopped:
            try:
                with rtde() as reader:
                    previous = None
                    while not self.stopped:
                        d = reader.read()
                        if previous is not None and d['controller_s'] <= previous:
                            raise RuntimeError("RTDE controller time is not increasing")
                        previous = d['controller_s']
                        yield d
            except Exception as exc:
                with self.condition:
                    if self.stopped:
                        return
                    self.errors['state'] = str(exc) or type(exc).__name__
                    self.telemetry_epoch += 1
                    # Preserve recorded history, but never interpolate a pose
                    # across two connections or reuse the old clock offset.
                    self._state_samples.clear()
                    self._next_public_state = None
                    self.condition.wait_for(lambda: self.stopped, timeout=1.)

    def telemetry(self):
        try:
            for d in self._packets():
                stamp = float(d.pop('received_s'))
                sample = dict(t=stamp, **d)
                with self.condition:
                    self._state_samples.append(sample)
                    cutoff = stamp - 1.0
                    while self._state_samples and self._state_samples[0]['t'] < cutoff:
                        self._state_samples.popleft()
                    publish = self._next_public_state is None or stamp >= self._next_public_state
                    if publish:
                        self._next_public_state = stamp + OBSERVATION_PERIOD
                # Never decimate the recorded stand's 40 ms watchdog feed.
                # Archive errors must remain fatal, outside the retry loop.
                if publish or self.recording is not None:
                    self.push('state', stamp, **d)
                    self.errors.pop('state', None)
        except Exception as e:self.errors['state']=str(e)
    def image(self,i,key,t,rgb,depth=None,*,upright=False):
        # Right and left are mounted upside down. Apply the same transform to
        # aligned color and depth so pixel correspondence is preserved.
        if not upright and key in ("left", "right"):
            rgb = np.flip(rgb, axis=(0, 1))
            if depth is not None: depth = np.flip(depth, axis=(0, 1))
        if list(rgb.shape[1::-1])!=self.calibration[key]['size'] or (depth is not None and depth.shape != rgb.shape[:2]):
            self.errors[key]='unexpected aligned RGB-D size';return
        rgb=np.ascontiguousarray(rgb)
        rgb.flags.writeable=False
        extra = {}
        if depth is not None:
            depth=np.ascontiguousarray(depth,dtype=np.float32)
            depth.flags.writeable=False
            extra["depth"] = depth
        stamp=t-DELAYS.get(key,0.)
        q=None
        if key in DELAYS:
            with self.condition:
                samples = tuple(self._state_samples)
            q = exposure_pose(samples, stamp)
        T=extrinsics(q,key) if q is not None else None
        self.push(key,stamp,arrival=t,q_image=q,T_base_camera=T,rgb=rgb,estimated=key in DELAYS,**extra)
    def observe_live(self):
        if self.feeds:return self
        try:
            lock=self.stack.enter_context((Path.home()/'basketball/.policy.lock').open('a'))
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            self.station_lock = lock
            from backends.real.realsense import Feed as RealSenseFeed
            driver, rig = rgb_driver(self.root)
            DEVICES, BY_SERIAL, NATIVE_SIZES = rig.DEVICES, rig.BY_SERIAL, rig.NATIVE_SIZES
            Feed, video_path, camera_service_idle = driver.Feed, driver.video_path, driver.camera_service_idle
            sock=Path('/run/user')/str(os.getuid())/'sorbonne-camera.sock'
            if sock.exists() and not camera_service_idle():raise RuntimeError('Rig busy')
            specs = {}
            # Four RGB-D cameras belong to the policy observation.
            # The fifth is RGB only for the web preview and review.
            for i in ([1,0,2,3,4] if self.recording is not None else [1,0,2,3]):
                serial = DEVICES[i]["serial"]
                key = "shoulder_up" if i == 4 else BY_SERIAL[serial]
                size = NATIVE_SIZES.get(i,(1280,720))
                specs[key] = (i,size)
                self.calibration.setdefault(key,dict(size=list(size),pose=None,delay=None))
                self.calibration[key]["serial"] = serial
            if self.recording is not None:
                from runtime.archive import Archive
                self.archive=self.stack.enter_context(Archive(self.recording,self.calibration))
            self.thread=threading.Thread(target=self.telemetry,daemon=True)
            self.thread.start()
            self._start_cameras(specs, Feed, video_path, rgbd_factory=RealSenseFeed)
            return self
        except BaseException:
            self.close()
            raise

    def _start_cameras(self, specs, factory, video_path, *, rgbd_factory=None):
        """One retry before hardware admission, never during a motion."""
        def start(key):
            i, size = specs[key]
            self.errors.pop(key, None)
            self.devices.pop(key, None)
            try:
                if rgbd_factory is not None and key != "shoulder_up":
                    serial = self.calibration[key]["serial"]
                    self.devices[key] = str(serial)
                    def receive_rgbd(t, rgb, depth):
                        self.image(i, key, t, rgb, depth)
                    sink = type("Sink", (), {"push": staticmethod(receive_rgbd)})()
                    self.feeds[key] = rgbd_factory(key, serial, sink)
                    return
                self.devices[key] = str(video_path(i))
                feed = self.feeds[key] = factory(i, size, 15)
                def receive(t, im):
                    self.image(i, key, t, im[:, :, ::-1], upright=True)
                feed.sink = type("Sink", (), {"push": staticmethod(receive)})()
            except Exception as exc:
                self.errors[key] = str(exc)

        def ready(key):
            feed = self.feeds.get(key)
            return (feed is not None and feed.thread.is_alive()
                    and key not in self.errors and self.rows.get(key)
                    and self.clock() - self.rows[key][-1]["t"] <= .35)

        for key in specs:
            start(key)
        # Allow normal exposure warmup and the driver's own V4L2 read retry.
        # Hardware still checks telemetry, exposure pose and freshness afterwards.
        with self.condition:
            self.condition.wait_for(lambda: all(ready(k) for k in specs), timeout=5.)
            missing = [k for k in specs if not ready(k)]
        for key in missing:
            with self.condition:
                if ready(key):
                    continue
            feed = self.feeds.get(key)
            reason = self.errors.get(key) or getattr(feed, "error", None) or "no fresh frame"
            self.reopened[key] = reason
            print(f"Winter: reopening {key} ({reason})", file=sys.stderr, flush=True)
            if feed is not None:
                feed.close()
                if feed.thread.is_alive():
                    self.errors[key] = "previous capture worker still running"
                    continue
                del self.feeds[key]
            # Frames from the old worker cannot satisfy the new admission check.
            with self.condition:
                self.rows.pop(key, None)
            start(key)

    def feed_status(self):
        return {key:dict(device=self.devices.get(key), frames=self.seq.get(key, 0),
                         profile=f.profile, error=f.error, alive=f.thread.is_alive())
                for key,f in self.feeds.items()}

    def close(self):
        # Capture worker errors before normal shutdown changes thread status.
        status=self.feed_status()
        super().close()
        for f in self.feeds.values():f.stop.set()
        for f in self.feeds.values():f.close()
        if hasattr(self,'thread'):self.thread.join(4)
        try:
            if self.archive and not self.archive.closed:
                self.archive.put('end',time.monotonic(),dict(calibration=self.calibration,errors=self.errors,feeds=status,reopened=self.reopened))
        finally:self.stack.close()
    def __enter__(self):return self.observe_live()
    def __exit__(self,*args):self.close()
