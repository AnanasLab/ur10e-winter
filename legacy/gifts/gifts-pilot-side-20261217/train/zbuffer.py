"""Visible instances at sensor resolution. The camera rig used here is label-side only."""

import numpy as np
import cv2 as cv
from sorbonne.model import RIG
from sorbonne.visual import records, projection
from sorbonne.gl import gl, uniform
from sorbonne.bake_matte import VERT, FRAG, flip


class Mask:
    def __init__(self, cfg, responses):
        c = self.c = gl.create_standalone_context(require=430, backend="egl")
        self.program = c.program(vertex_shader=VERT, fragment_shader=FRAG)
        self.targets, self.maps = {}, {}
        for k, r in responses.items():
            size = tuple(RIG[k]["size"])
            tex = c.texture(size, 1)
            self.targets[k] = c.framebuffer([tex], c.depth_renderbuffer(size))
            self.maps[k] = (
                cv.convertMaps(r.xy, None, cv.CV_16SC2, nninterpolation=True)[0] if r.xy.size else None
            )
        # The opaque arm, including fingertips and cable, occludes actual pixels.
        self.names = []
        rows = []
        for row in records(cfg, {}):
            k = row["owner"]
            if not k:
                continue
            if k not in self.names:
                self.names.append(k)
            rows.append(self.row(row["data"][:, :3], self.names.index(k), 0))
        self.robot_vbo, self.robot = self.va(np.vstack(rows))
        self.actors = None

    @staticmethod
    def row(vertices, index, tag):
        a = np.empty((len(vertices), 5), "f")
        a[:, :3] = vertices
        a[:, 3] = index
        a[:, 4] = tag
        return a

    def va(self, a):
        buf = self.c.buffer(np.ascontiguousarray(a, "f"))
        return buf, self.c.vertex_array(self.program, [(buf, "3f 1f 1f", "pos", "index", "mark")])

    def reset(self, specs):
        from sorbonne.paper import surface

        if self.actors is not None:
            self.actors.release()
            self.actors_vbo.release()
            self.mat.release()
        rows = []
        self.keys = list(specs)
        for i, (name, s) in enumerate(specs.items(), 1):
            tri = surface(s).triangles
            if s["form"] == "tree":
                label = 100
            elif s["form"] == "ring":
                label = 0
            else:
                top = np.min(tri[:, :, 2], axis=1) >= 0.5 * s["size"][2] - 0.00005
                label = np.repeat(np.where(top, i, i + 30), 3)
            rows.append(self.row(tri.reshape(-1, 3), len(self.names) + i - 1, label))
        self.actors_vbo, self.actors = self.va(np.vstack(rows))
        self.mat = self.c.buffer(reserve=64 * (len(self.names) + len(specs)))

    def render(self, links, cams, objects):
        t = np.stack([links[k] for k in self.names] + [objects[k]["pose"] for k in self.keys])
        self.mat.write(np.ascontiguousarray(t.transpose(0, 2, 1), "f"))
        self.mat.bind_to_storage_buffer(3)
        result = {}
        for k, fb in self.targets.items():
            fb.use()
            self.c.enable_only(gl.DEPTH_TEST)
            fb.clear(0, 0, 0, 0, depth=1)
            uniform(self.program, "vp", projection(RIG[k]) @ flip @ np.linalg.inv(cams[k]))
            self.robot.render()
            self.actors.render()
            arr = np.frombuffer(fb.read(components=1, alignment=1), "u1").reshape(fb.height, fb.width)[::-1]
            m = self.maps[k]
            result[k] = cv.remap(arr, m, None, cv.INTER_NEAREST) if m is not None else arr.copy()
        return result

    def close(self):
        self.c.release()
