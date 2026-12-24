from probe import assembled
from sorbonne_control.tasks import make
from sorbonne_control import Env
import sys


def test(backend):
    with Env(engine=backend, quality="off") as env:
        for task, n in [
            ("ornaments", 10),
            ("snowmen", 5),
            ("ornaments", 3),
            ("snowmen", 1),
        ]:
            for solved in [True, False]:
                w = make(
                    task,
                    37,
                    count=n,
                    extra=3 if n == 10 else 0,
                    diameter=80 if n == 10 else 50,
                )
                if solved:
                    assembled(w.specs)
                env.reset(w.props())
                w.attach(env)
                env.advance(10)
                result = w.finish(env)
                print(
                    task,
                    n,
                    solved,
                    result["score"],
                    result["alignment_fraction"],
                    result["reasons"],
                    len(result["events_500hz"]),
                    flush=True,
                )
                assert result["maximum"] == n + (3 if task == "ornaments" else 0)
                assert result["score"] == result["maximum"] * solved, result


if __name__ == "__main__":
    test(sys.argv[1])
