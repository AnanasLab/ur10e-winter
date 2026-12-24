from sorbonne_control.winter_layout import *
from sorbonne_control import Env
import sys


def assembled(specs, offset=0.00035):
    if specs[0]["form"] == "fir":
        A = np.array(specs[0]["pose"])
        balls = [s for s in specs if s["form"] == "ornament"]
        mounts = [s for s in specs if s["form"] == "hanger"]
        for s, mount in zip(balls, mounts):
            p = np.array(mount["pose"])
            p[:3, 3] -= p[:3, 2] * (s["size"][0] / 2 + CAP + offset)
            s["pose"] = p.tolist()
        from sorbonne.winter import leader_root

        star = specs[-1]
        assert star["form"] == "topper"
        p = A.copy()
        p[:3, 3] += A[:3, 2] * (leader_root(specs[1]) + offset)
        star["pose"] = p.tolist()
    else:
        for i in range(0, len(specs), 3):
            xy = np.linalg.solve(table_pose(), np.array(specs[i]["pose"]))[:2, 3]
            T = table_pose(*xy, .0001)
            specs[i]["pose"] = T.tolist()
            for j, z in [(1, 0.044), (2, 0.086)]:
                p = T.copy()
                p[:3, 3] += (z + j * offset) * p[:3, 2]
                specs[i + j]["pose"] = p.tolist()
    return specs


if __name__ == "__main__":
    with Env(engine=sys.argv[1], quality="off") as e:
        for mode in ["snowmen", "ornaments"]:
            for solved in [False, True]:
                ss = generate(mode, 1, 3)
                if solved:
                    assembled(ss)
                e.reset(ss)
                e.advance(100)
                t = e.scene.truth
                print(
                    mode,
                    solved,
                    [
                        (
                            s["name"],
                            np.round(
                                (
                                    np.linalg.inv(s["pose"])
                                    @ t["objects"][s["name"]]["pose"]
                                )[:3, 3]
                                * 1000,
                                2,
                            ).tolist(),
                        )
                        for s in ss
                    ],
                    set((c["a"], c["b"]) for c in t["contacts"] if c["normal_N"] > 0),
                    flush=True,
                )
