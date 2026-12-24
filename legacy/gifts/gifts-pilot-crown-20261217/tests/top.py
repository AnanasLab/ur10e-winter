"""Camera and survey test with the real policy in MuJoCo, no hardware packages."""

from pathlib import Path
import sys
import json
import socket

here = Path(__file__).resolve().parent
pilot = here.parent
sys.path.insert(0, str(pilot))
local_mesh = pilot.parents[1] / "work/texture/meshlib"
if local_mesh.is_dir():
    sys.path.append(str(local_mesh))

from stand_twin import Env, Gifts, no_controller, encode, DT
from pilot import Pilot
from cpu import render
from station import Session
from sorbonne_control.gifts import INV
import numpy as np


def main():
    socket.create_connection = no_controller
    out = Path(sys.argv[1])
    seed = int(sys.argv[2])
    job = Session(out)
    with Env(engine="mujoco", quality="off") as env:
        task = Gifts(seed=seed)
        env.reset(task.props())
        task.attach(env)
        env.advance(25)
        agent = Pilot(journal=out / "journal.jsonl", threaded=False)
        try:

            def observe(n):
                obs = env.observe()
                images = render(env, task)
                job.frames(images, {k: env.tick * DT for k in images}, obs["q"], n)
                obs.update(
                    images=images, q_image=obs["q"], image_age=0.0, time=env.tick * DT
                )
                return obs

            first = observe(1)
            cmd = agent.tick(first)
            if agent.survey.pending is None:
                print(
                    "Верхний обзор пропущен. Начальный кадр", out / "view-001/wrist.jpg"
                )
                return
            # Advance the actual feedback controller until the arm settles.
            for _ in range(750):
                if agent.phase != "view":
                    break
                env.set_target(*cmd)
                env.advance()
                obs = env.observe()
                obs.update(time=env.tick * DT, images={})
                cmd = agent.tick(obs)
            if agent.phase != "look":
                raise RuntimeError("В тесте не достигнута поза обзора")
            second = observe(2)
            agent.tick(second)
            # Ground truth is read only after both estimates are complete.
            actual = INV @ env.scene.truth["objects"]["tree"]["pose"]
            log = [
                json.loads(l) for l in (out / "journal.jsonl").read_text().splitlines()
            ]
            result = dict(
                seed=seed,
                truth=actual[:2, 3],
                survey_s=env.tick * DT,
                events=[e for e in log if e["event"].startswith("survey")],
            )
            for e in result["events"]:
                if "centre" in e:
                    e["error_mm"] = float(
                        np.linalg.norm(e["centre"] - actual[:2, 3]) * 1000
                    )
            (out / "result.json").write_text(encode(result))
            print("Вид сверху", out / "view-002/wrist.jpg")
            print(encode(result))
        finally:
            agent.close()


if __name__ == "__main__":
    main()
