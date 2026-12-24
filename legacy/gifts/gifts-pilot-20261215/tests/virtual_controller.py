"""End-to-end test in the network namespace of a new isolated URSim only.

No address or script parameter exists. The Robotiq daemon is a deterministic
protocol double. This checks programme execution, not physical grasping.
"""

from pathlib import Path
import socket, sys, time, threading, socketserver, json
import numpy as np


def loopback():
    if {name for _, name in socket.if_nameindex()} != {"lo"} or not Path("/.dockerenv").exists():
        raise RuntimeError("This test runs only inside the isolated URSim namespace.")


def connect(port):
    loopback()
    return socket.create_connection(("127.0.0.1", port), 2)


def dashboard(cmd):
    with connect(29999) as s, s.makefile("rb") as f:
        f.readline()
        s.sendall((cmd + "\n").encode())
        return f.readline().decode().strip()


def startup():
    until = time.monotonic() + 120
    prev = ""
    while time.monotonic() < until:
        try:
            mode = dashboard("robotmode").split(":")[-1].strip()
            if mode != prev:
                print("Simulator", mode, flush=True)
                prev = mode
                if mode == "POWER_OFF":
                    dashboard("power on")
                if mode == "IDLE":
                    dashboard("brake release")
            if mode == "RUNNING":
                return dashboard("get robot model")
        except OSError:
            pass
        time.sleep(0.6)
    raise TimeoutError("URSim")


class Fingers(socketserver.StreamRequestHandler):
    state = dict(ACT=1, STA=3, FLT=0, GTO=1, OBJ=3, POS=110, PRE=110, COU=0, SPE=12, FOR=0)
    object_at = 255
    wrong = 0
    positions = 0
    activations = 0
    feedback = None
    respond = None
    drop_after = 0
    blink = False
    settle_to = None
    reads = 0
    log = Path("/report/robotiq.log")

    def handle(self):
        st = self.state
        for line in self.rfile:
            words = line.decode("ascii", "replace").strip().split()
            with self.log.open("a") as f:
                f.write(repr(words) + "\n")
            if len(words) < 2:
                continue
            op, name = words[:2]
            if op == "GET":
                if Fingers.feedback:
                    Fingers.feedback(st)
                # Complete the contact transaction, then simulate a slip during
                # the first transfer block. Position reaches the former target.
                if name == "OBJ" and st["OBJ"] == 2 and Fingers.drop_after:
                    Fingers.reads += 1
                    if Fingers.reads == Fingers.drop_after:
                        if Fingers.blink:
                            if Fingers.settle_to is not None:
                                first = st["POS"]
                                st.update(POS=Fingers.settle_to)
                                print("Seated", first, st["POS"], flush=True)
                            print("Injected transient", Fingers.reads, flush=True)
                            self.wfile.write(b"OBJ 0\n")
                            self.wfile.flush()
                            continue
                        st.update(OBJ=3, POS=st["PRE"], COU=0)
                        print("Injected loss", Fingers.reads, flush=True)
                value = st.get(name, -1)
                if name == "SPE" and Fingers.wrong:
                    Fingers.wrong -= 1
                    value = 0
                    print("Injected bad readback", flush=True)
                self.wfile.write(f"{name} {value}\n".encode("ascii"))
            elif op == "SET":
                n = int(words[2])
                if name == "POS":
                    Fingers.positions += 1
                    st["PRE"] = n
                    if Fingers.respond:
                        st.update(Fingers.respond(n))
                    elif n > st["POS"] and n >= self.object_at:
                        st.update(POS=self.object_at, OBJ=2, COU=5)
                    else:
                        st.update(POS=n, OBJ=3, COU=0)
                elif name == "ACT" and n == 1:
                    Fingers.activations += 1
                    st.update(ACT=1, STA=3, GTO=0, POS=0, PRE=0, OBJ=0, COU=0)
                else:
                    st[name] = n
                self.wfile.write(b"ack")
            self.wfile.flush()


def at_home(api):
    from arm import HOME

    q = HOME.tolist()
    offset = api.home["offset"]
    with connect(30002) as s:
        s.sendall(
            (f"def setup_sim():\n  set_tcp(p{offset})\n  movej({q},a=1.5,v=1.2,r=0)\nend\n").encode(
                "ascii"
            )
        )
    end = time.monotonic() + 25
    while time.monotonic() < end:
        time.sleep(0.4)
        try:
            r = api.driver.state(idle=False)
        except (RuntimeError, TimeoutError) as exc:
            print("Waiting for initial RTDE", str(exc)[:130], flush=True)
            continue
        if np.max(abs(r["q"] - HOME)) < 0.002 and not r["running"]:
            return r
    raise TimeoutError("simulator home")


def nominal(api):
    # URSim contains nominal DH parameters, not the measured DH of the UR10e.
    # Change only the pose calculator of the test client. Same joint commands,
    # same RTDE tracking checks, same controller programme as on the stand.
    from basketball_policy import model
    from stand import schedule
    from scipy.spatial.transform import Rotation

    api.driver.fk = model.nominal

    def poses(q):
        return model.nominal(q)[0] @ model.pose(np.array(api.home["offset"]))

    def tcp_pose(q):
        T = poses(q)
        return np.r_[T[:3, 3], Rotation.from_matrix(T[:3, :3]).as_rotvec()]

    schedule.tcp_pose = tcp_pose
    schedule.positions = lambda qs: np.stack([poses(q)[:3, 3] for q in qs])
    return poses


def replay_session(api):
    """The real session loop with recorded RGB and a protocol double.

    A recording is not a dynamic environment. Compare actual plans to the
    actions which produced the frames and report deviations explicitly.
    """
    loopback()
    from arm import HOME
    from station import session, Session, Pilot, Actor, folder_observation
    from types import SimpleNamespace

    root = Path("/capture")
    files = iter(sorted(root.glob("view-*/frame.json")))
    archive = [json.loads(row) for row in (root / "journal.jsonl").read_text().splitlines()]
    expected = [r for r in archive if r["event"] == "plan"]
    count = len([r for r in archive if r["event"] in ("released", "miss")])
    if not count:
        raise ValueError("The recording has no movements")

    # URSim exposes local mode. This check applies only inside this simulator.
    def ready():
        loopback()
        if "RUNNING" not in dashboard("robotmode").upper():
            raise RuntimeError("Simulator not running")

    api.driver.ready = ready
    motion = []
    positions = []

    def exposure(cameras, stamp):
        path = next(files, None)
        if path is None:
            raise RuntimeError("Sequence ended before the session")
        images, q, _ = folder_observation(path.parent)
        # The pose passed to vision is from URSim, not this recording.
        positions.append(float(np.abs(api.driver.state()["q"] - q).max()))
        return images, dict.fromkeys(images, time.monotonic())

    class Trial(Session):
        def log(self, event, **data):
            if event == "plan":
                Fingers.object_at = actor.register(data["aperture"])
                j = len(motion)
                motion.append(
                    (
                        np.linalg.norm(data["src"] - expected[j]["src"]),
                        np.linalg.norm(data["dest"] - expected[j]["dest"]),
                    )
                    if j < len(expected)
                    else (1.0, 1.0)
                )
            super().log(event, **data)

        def frames(self, *a):
            pass

    job = Trial(Path("/report/session"))
    pilot = Pilot(threaded=False)
    pilot.planner.arm.guard.stand_margin = 0.003
    actor = Actor(pilot.planner.arm, job.log, devices=api)
    cameras = SimpleNamespace(
        rings=dict.fromkeys(("left", "right", "wrist", "shoulder_down")), errors={}
    )
    try:
        cfg = SimpleNamespace(moves=count, seconds=420.0)
        session(cfg, job, pilot, actor, cameras, exposure=exposure)
        delta = np.max(np.abs(actor.position() - HOME))
        result = dict(
            attempts=pilot.world.moves,
            expected=count,
            recording_pose_error=max(positions),
            endpoint_error=float(delta),
            wall_seconds=time.monotonic() - job.t0,
            deviations_mm=np.round(1000 * np.asarray(motion), 2).tolist(),
        )
        print("URSim replay", json.dumps(result), flush=True)
        job.log("replayed", **result)
        if pilot.world.moves != count or delta > 0.002:
            raise RuntimeError("Incomplete controller test")
    finally:
        pilot.close()


def main(modes):
    loopback()
    if not modes or (
        modes not in (["replay"], ["measured"])
        and any(
            m not in ("ring", "tree", "miss", "lost", "blink", "seated", "settings", "cold")
            for m in modes
        )
    ):
        raise ValueError(
            "expected ring, tree, miss, lost, blink, seated, settings, cold, replay or measured"
        )
    from station import folder_observation, FIXTURES, dependencies, World, Planner, Actor, Vision, dump
    from arm import HOME
    from basketball_policy import model

    print("model", startup(), flush=True)
    api = dependencies()
    api.driver.HOST = "127.0.0.1"
    api.driver.connect = connect
    # The headless 5.22 image interleaves a simulator-specific text packet with
    # the recipe response. Consume the reply in the same connection. All normal
    # state and speed checks of the stand driver remain in force.
    import rtde_state

    recv = rtde_state._read

    def read(stream):
        try:
            return recv(stream)
        except RuntimeError as exc:
            if "SafetySetup has not been confirmed yet" not in str(exc):
                raise
            with Path("/report/diagnostics.log").open("a") as f:
                f.write(str(exc) + "\n")
            return recv(stream)

    rtde_state._read = read
    poses = nominal(api)
    r = at_home(api)
    print("dashboard", api.driver.dash("is in remote control"), "q", r["q"], "offset", r["offset"])
    print("nominal error", model.error(model.pose(r["tcp"]), poses(r["q"])))
    rows = []

    def log(event, **data):
        rows.append(dict(event=event, **data))
        with Path("/report/actor.jsonl").open("a") as f:
            f.write(dump(rows[-1]) + "\n")
        if event not in ("telemetry", "load"):
            print(event, data, flush=True)

    v = Vision()
    planner = Planner()
    planner.arm.guard.stand_margin = 0.003
    actor = Actor(planner.arm, log, devices=api)
    with socketserver.ThreadingTCPServer(("127.0.0.1", 63352), Fingers) as mock:
        threading.Thread(target=mock.serve_forever, daemon=True).start()
        try:
            # The simulated controller runs in local mode. Its loopback client
            # calls the executor directly. Operator preflight belongs to the
            # physical station and must still require remote mode there.
            if modes == ["measured"]:
                from rtde_twin import controller_session

                return controller_session(api, Fingers, loopback, dashboard)
            if modes == ["replay"]:
                return replay_session(api)

            def ready():
                loopback()
                if (
                    dashboard("robotmode").split(":")[-1].strip() != "RUNNING"
                    or "NORMAL" not in dashboard("safetystatus").upper()
                ):
                    raise RuntimeError("Isolated URSim is not ready")

            api.driver.ready = ready
            q = actor.position()
            g = actor.read(q)
            for mode in modes:
                if mode == "cold":
                    from stand.actor import GripperFault

                    before = Fingers.positions
                    n = Fingers.activations
                    Fingers.state.update(ACT=0, STA=0, FLT=0, GTO=0, OBJ=0, COU=0)
                    try:
                        actor.start()
                    except GripperFault:
                        pass
                    else:
                        raise RuntimeError("Cold fingers accepted without operator request")
                    if Fingers.activations != n:
                        raise RuntimeError("Unexpected activation")
                    q, g = actor.start(activate=True)
                    q, g = actor.start(activate=True)
                    if Fingers.activations != n + 1 or Fingers.positions != before:
                        raise RuntimeError("Incorrect activation count")
                    log("verified", activations=1, positions=0)
                    continue
                if mode == "settings":
                    # A single bad read and a persistent mismatch at release.
                    # No POS may be issued until the configuration is confirmed.
                    for hiccups in (1, 2):
                        Fingers.state.update(POS=76, PRE=94, OBJ=2, COU=5)
                        Fingers.object_at = 255
                        Fingers.wrong = hiccups
                        start = Fingers.positions
                        try:
                            g = actor.fingers(Fingers.state.copy(), q, 50, release=True)
                            if hiccups != 1 or g["POS"] != 50:
                                raise RuntimeError("Persistent bad setting accepted")
                        except ValueError as exc:
                            if hiccups != 2 or "_FAIL_SETTINGS" not in str(exc):
                                raise
                        n = Fingers.positions - start
                        if n != (1 if hiccups == 1 else 0):
                            raise RuntimeError("Unexpected actuator command count")
                        log("verified", bad_reads=hiccups, positions=n)
                    continue
                ims, _, _ = folder_observation(
                    FIXTURES / ("ring" if mode in ("miss", "lost", "blink", "seated") else mode)
                )
                w = World()
                w.update(v.detect(ims, q))
                plan = planner.choose(w, q, actor.width(g["POS"]))
                if not plan:
                    raise ValueError(str(planner.reasons))
                others = [o for o in w.objects if o.uid != plan.obj.uid]
                prepared, why = actor.prepare(plan, q, g, w.goal, others)
                if not prepared:
                    raise ValueError(why)
                Fingers.object_at = 255 if mode == "miss" else actor.register(plan.grip.width)
                Fingers.reads = 0
                Fingers.blink = mode in ("blink", "seated")
                Fingers.settle_to = None
                if mode == "seated":
                    Fingers.settle_to = Fingers.object_at
                    Fingers.object_at = actor.register(plan.grip.width + 0.006)
                Fingers.drop_after = 30 if mode in ("lost", "blink", "seated") else 0
                b = time.monotonic()
                index = len(rows)
                ok, q, g = actor.execute(plan, q, g, w.goal, prepared, others)
                if Fingers.blink and sum(row["event"] == "restored" for row in rows[index:]) != 1:
                    raise RuntimeError("No confirmed recontact")
                delta = float(np.max(abs(q - HOME)))
                tel = [s for s in rows[index:] if s["event"] == "telemetry"]
                log(
                    "completed",
                    mode=mode,
                    grasp=ok,
                    home_error=delta,
                    wall=time.monotonic() - b,
                    rtde_logged=len(tel),
                )
                if ok != (mode not in ("miss", "lost")) or delta > 0.002:
                    raise ValueError("Unexpected execution result")
        finally:
            planner.close()
            mock.shutdown()


if __name__ == "__main__":
    loopback()
    from stand.actor import dependencies

    dependencies()
    main(sys.argv[1:])
