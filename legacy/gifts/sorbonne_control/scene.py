"""Sorbonne rigid dynamics at 500 Hz. The controller supplies kinematic setpoints."""

import numpy as np
import json
from sorbonne import CAMERAS, Config
from sorbonne.model import fk, last, cameras, objects, RUBBER_PADS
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
        self.truth = self.backend.reset(self.specs, controller.frames)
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
        self.pinched = False
        self.contacts = set()

    def capture(self, links, states):
        if self.renderer is None:
            return {}
        _, rgb, _ = self.renderer.capture(links, cameras(links), states)
        for img in rgb.values():
            img.flags.writeable = False
        return rgb

    def advance(self, previous, controller):
        delta = controller.x - previous
        frames = None
        if np.any(delta):
            samples = previous + self.fractions * delta
            frames = fk(samples[:, :6], np.interp(samples[:, 6], A, indices))
        self.contacts = set()
        # Read contacts at every solver step, including transient contacts.
        stalled = False
        for j in range(4):
            chunk = (
                None if frames is None else {k: v[j : j + 1] for k, v in frames.items()}
            )
            self.truth = self.backend.advance(1, chunk)
            if self.monitor is not None:
                self.monitor(self.truth)
            pads = set()
            for h in self.truth["contacts"]:
                if h["normal_N"] <= 0:
                    continue
                pair = tuple(sorted((h["a"], h["b"])))
                self.contacts.add(pair)
                pads.update(RUBBER_PADS.intersection(pair))
            self.pinched = pads == RUBBER_PADS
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
