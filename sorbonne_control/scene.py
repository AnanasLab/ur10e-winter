"""Sorbonne rigid dynamics at 500 Hz. The controller supplies kinematic setpoints."""

import numpy as np
import json
from sorbonne import CAMERAS, Config
from sorbonne.model import fk, last, cameras, objects, RUBBER_PADS
from sorbonne.pads import STALL_N
from .control import A, indices, decelerate


class Scene:
    def __init__(self, engine="isaac", quality="rtx-speed", views=CAMERAS, seed=0):
        self.cfg = Config(
            engine=engine,
            quality=quality,
            hz=125,
            physics_hz=500,
            cameras=views if quality != "off" else (),
            seed=seed,
            background="hybrid",
            led=False,
            camera_profile=True,
        )
        self.quality, self.led = quality, self.cfg.led
        self.renderer = None
        self.fast_physics = engine == "isaac"
        self.monitor = None
        self.render_key = None
        if engine == "isaac":
            from sorbonne.kit import Kit

            self.backend = Kit(self.cfg)
        else:
            from sorbonne.mj import Backend

            self.backend = Backend(self.cfg)
        self.fractions = np.arange(1, 5)[:, None] / 4

    def reset(self, specs, controller):
        self.specs = objects(self.cfg, {"objects": specs})
        self._truth = self.backend.reset(self.specs, controller.frames)
        if self.cfg.cameras:
            if self.renderer is None:
                from sorbonne.render import Renderer

                self.renderer = Renderer(self)
            # Reuse the Twin image pipeline when a reset restores the exact
            # same scene. Every exposure still supplies current object poses.
            key = json.dumps(self.specs, sort_keys=True, default=lambda a: a.tolist())
            if key != self.render_key:
                self.renderer.reset(self.specs)
                self.render_key = key
        self.pad_loads = dict.fromkeys(RUBBER_PADS, 0.0)
        self.pinched = False
        self.contacts = set()

    def _lead(self):
        if "lead" not in self._truth:
            self._truth["lead"] = self.backend.call("read_lead")
        return self._truth["lead"]

    @property
    def truth(self):
        # Resolve before handing out a snapshot so references never read future ticks.
        if self.cfg.engine == "isaac" and "contacts" not in self._truth:
            self._lead()
            self._truth["contacts"] = self.backend.call("contact_details")
        return self._truth

    def exposure(self, links):
        # Snapshot cable and link transforms at exposure, before asynchronous rendering.
        if self.cfg.engine == "isaac" and self.quality.startswith("rtx"):
            from sorbonne.lead import knots
            links = dict(links,_lead=knots(self._lead()))
        return links, self._truth["objects"]

    def capture(self, links, states):
        if self.renderer is None:
            return {"rgb": {}, "depth": {}, "times": {}}
        captured = self.renderer.capture(links, cameras(links), states)
        # Renderer returns raw RGB, processed RGB, metric depth, and timings.
        if len(captured) == 4:
            _, rgb, depth, times = captured
        else:
            _, rgb, times = captured
            depth = {}
        for img in rgb.values():
            img.flags.writeable = False
        return {"rgb": rgb, "depth": depth, "times": times}

    def _profile(self):
        # Unknown monitors get the complete, synchronous per-substep interface.
        if not self.fast_physics:
            return None
        if self.monitor is None:
            return "idle"
        from .winter import Winter
        from .gifts import Gifts, WINDOW
        fn = getattr(self.monitor, "__func__", None)
        if fn is Winter.substep:
            return self.monitor.__self__.mode
        if fn is Gifts.substep:
            task = self.monitor.__self__
            if task.remaining is not None and task.remaining <= WINDOW + 4:
                return "settle"
            return task.mode
        return None

    def _block(self, mode, frames, controller, start, closing):
        chunk = None if frames is None else {k: v[start:] for k, v in frames.items()}
        axes = None if frames is not None else {
            k: controller.frames[k][:3, 2] for k in RUBBER_PADS}
        reports, state = self.backend.call(
            "control_block", 4-start, chunk, axes, closing, mode)
        for pairs, loads, objects in reports:
            self.contacts.update(pairs)
            self.pad_loads = loads
            self.pinched = max(loads.values()) >= STALL_N
            if self.monitor is not None:
                self.monitor(dict(active_pairs=pairs, objects=objects))
        end = start + len(reports)
        if state is None:
            if not (closing and self.pinched and start < end < 4):
                raise RuntimeError("Unexpected partial physics tick")
        else:
            state["objects"] = reports[-1][2]
            self._truth = state
        return end

    def advance(self, previous, controller):
        delta = controller.x - previous
        frames = None
        if np.any(delta):
            samples = previous + self.fractions * delta
            frames = fk(samples[:, :6], np.interp(samples[:, 6], A, indices))
        self.contacts = set()
        # Read contacts at every solver step, including transient contacts.
        stalled = False
        mode = self._profile()
        end = 0
        while end < 4:
            if mode is not None:
                end = self._block(mode, frames, controller, end, delta[6] > 0 and not stalled)
                j = end - 1
            else:
                j = end
                end += 1
                chunk = (
                    None if frames is None else {k: v[j : j + 1] for k, v in frames.items()}
                )
                self._truth = self.backend.advance(1, chunk)
                if self.monitor is not None:
                    self.monitor(self.truth)
                loads = dict.fromkeys(RUBBER_PADS, 0.0)
                touching = set()
                for h in self.truth["contacts"]:
                    if h["normal_N"] <= 0:
                        continue
                    pair = tuple(sorted((h["a"], h["b"])))
                    # One-way support contacts must never stall the gripper.
                    if any(k.startswith("lead_") for k in pair) and set(pair).intersection(controller.frames):
                        continue
                    self.contacts.add(pair)
                    for pad in RUBBER_PADS.intersection(pair):
                        touching.add(pad)
                        # Only the normal load projected along the jaw axis resists
                        # closure. Sum all points of the manifold on that finger.
                        frame = controller.frames[pad] if chunk is None else chunk[pad][0]
                        loads[pad] += h["normal_N"] * abs(h["normal"] @ frame[:3, 2])
                self.pad_loads = loads
                # Stall closing at the first loaded jaw. External impacts can
                # exceed this drive setting. They are never clipped or hidden.
                if self.cfg.engine == "isaac":
                    self.pinched = max(loads.values()) >= STALL_N
                else:
                    self.pinched = touching == RUBBER_PADS
            # Contact constrains actual jaw travel, not the commanded width. No
            # change to object transforms or constraints in the physics engine.
            if self.pinched and delta[6] > 0 and not stalled:
                stalled = True
                controller.x[6] = samples[j, 6]
                controller.v[6] = 0
                samples[j:, 6] = controller.x[6]
                frames = fk(samples[:, :6], np.interp(samples[:, 6], A, indices))
                controller.frames = last(frames)
                # Revalidate a stopped jaw and the arm's residual motion.
                at = samples[j]
                if controller.guard.path(at, controller.x) or controller.braking_path(
                    controller.x, decelerate(controller.v)
                ):
                    raise RuntimeError("Unexpected contact changed the stopping path")

    def close(self):
        try:
            if self.renderer:
                self.renderer.close()
        finally:
            self.backend.close()
