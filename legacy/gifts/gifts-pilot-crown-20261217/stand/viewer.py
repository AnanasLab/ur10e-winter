"""Self-contained capture viewer. Uses the original camera files as backgrounds."""

import base64
import json
from pathlib import Path
import numpy as np
from geometry import rig, bounds, circles, rot
from stand.console import FORMS, CAMERAS, NAMES
from stand.sensors import valid_joints


def coordinates(p):
    return np.round(p, 2).tolist()


def payload(path, obs, q, qs, meta, run=None):
    mode = obs.goal.mode if obs.goal else None
    cameras = rig(q, qs)
    measured = valid_joints(meta.get("q"))
    src = None
    objects = []
    route = None
    item = None
    delivery = None
    for i, obj in enumerate(obs.gifts):
        objects.append(
            dict(
                id=i + 1,
                name=FORMS[obj.kind],
                xy=np.rint(1000 * obj.xy).astype(int).tolist(),
                size=np.rint(1000 * np.r_[obj.size, obj.height]).astype(int).tolist(),
                views=int(obj.views),
                edges=[CAMERAS[k] for k in obj.edge_views],
                yaw=round(np.rad2deg(obj.yaw)) if obj.kind != "round" else None,
            )
        )
    if run:
        from sorbonne.model import fk
        from arm import INV, pad

        plan, blocks = run
        src = int(np.argmin([np.linalg.norm(obj.xy - plan.obj.xy) for obj in obs.gifts])) + 1
        sliding = plan.method == "slide"
        samples = blocks[0 if sliding else 1]["q"]
        indices = np.unique(np.rint(np.linspace(0, len(samples) - 1, 110)).astype(int))
        tcp = INV @ fk(samples[indices], np.zeros(len(indices)))["tcp"]
        centre = tcp @ np.r_[pad(round(1000 * plan.grip.width)), 1.0]
        route = centre[:, :3]
        item = plan.obj.at(plan.expected, plan.drop.yaw)
        # Nominal pad footprints on the top face, independent of the camera.
        grip = plan.grip
        pads = [] if sliding else [
            plan.obj.xy
            + grip.offset
            + np.array([[sign * grip.width * 0.5, y] for y in (-0.0135, 0.0135)]) @ rot(grip.yaw).T
            for sign in (-1, 1)
        ]
        delivery = dict(
            pick=src,
            sliding=sliding,
            yaw=round(np.rad2deg(plan.grip.yaw)),
            width=round(plan.grip.width * 1000),
            bottom=round(plan.drop.bottom * 1000),
            destination=np.rint(1000 * plan.expected).astype(int).tolist(),
            height=round(1000 * route[:, 2].max()),
            seconds=round(sum(b["seconds"] for b in blocks), 1),
            staging=bool(plan.drop.staging),
        )
    goal = None
    if obs.goal:
        g = obs.goal
        goal = dict(
            mode=NAMES[mode], xy=np.rint(1000 * g.xy).astype(int).tolist(), radius=round(1000 * g.radius)
        )
        if mode == "tree":
            goal.update(clearance=round(1000 * g.clearance), canopy=round(1000 * g.canopy))

    def overlay(project):
        d = dict(
            items=[
                dict(id=i + 1, poly=project(o.poly, o.height), xy=project(o.xy[None], o.height)[0])
                for i, o in enumerate(obs.gifts)
            ]
        )
        if obs.goal:
            d["target"] = project(circles(g.xy, g.radius, 100), 0.002)
            if mode == "tree":
                d["canopy"] = project(circles(g.xy, g.canopy, 100), g.clearance)
        if route is not None:
            d["route"] = project(route[:, :2], route[:, 2])
            d["seat"] = project(item, plan.drop.bottom + plan.obj.height)
            d["pads"] = [project(f, plan.obj.height) for f in pads]
        return d

    def table(xy, z):
        return coordinates(np.column_stack((xy[:, 0] - bounds[0], bounds[3] - xy[:, 1])) * 1000 + 32)

    width, height = (bounds[2:] - bounds[:2]) * 1000 + 64
    views = [dict(key="table", label="Сверху", w=width, h=height, overlay=overlay(table))]
    for name, label in CAMERAS.items():
        cam = cameras[name]
        img = next((path / (name + s) for s in (".png", ".jpg") if (path / (name + s)).is_file()), None)
        if img is None:
            continue
        uri = (
            "data:image/"
            + ("png" if img.suffix == ".png" else "jpeg")
            + ";base64,"
            + base64.b64encode(img.read_bytes()).decode("ascii")
        )
        v = dict(key=name, label=label.capitalize(), w=int(cam.wh[0]), h=int(cam.wh[1]), src=uri)
        if name in obs.names:
            v["overlay"] = overlay(lambda xy, z: coordinates(cam.project(xy, z)))
        views.append(v)
    return dict(
        views=views,
        goal=goal,
        objects=objects,
        transfer=delivery,
        measured=measured,
        fixture=meta.get("source") == "Twin RGB sample from development set",
        count=len(obs.names),
        seconds=round(obs.sec, 2),
    )


def page(path, obs, q, qs, meta, run=None):
    body = payload(path, obs, q, qs, meta, run)
    doc = Path(__file__).with_name("preview.html").read_text()
    encoded = json.dumps(body, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace(
        "<", r"\u003c"
    )
    return doc.replace("<!--SCENE-->", encoded)
