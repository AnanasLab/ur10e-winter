"""Offline .json submissions and a private loopback intake. Only the judge launches jobs."""

import argparse, hashlib, json, os, secrets, sys, tempfile
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from .tasks import TASKS, make
from .runner import aggregate, episode, encode
from .isolated import Isolated
from . import Env

FORMAT = "sorbonne-policy-v1"
MAX_BYTES = 1048576


def parse(blob):
    if not 0 < len(blob) <= MAX_BYTES:
        raise ValueError("file size")
    obj = json.loads(blob.decode("utf-8"))
    if (
        type(obj) != dict
        or set(obj) != {"format", "task", "code", "team"}
        or obj["format"] != FORMAT
    ):
        raise ValueError("format")
    if type(obj["task"]) != str or obj["task"] not in TASKS:
        raise ValueError("unknown task")
    if (
        type(obj["team"]) != str
        or not 1 <= len(obj["team"].strip()) <= 64
        or not obj["team"].isprintable()
    ):
        raise ValueError("team")
    if type(obj["code"]) != str or not obj["code"].strip() or "\x00" in obj["code"]:
        raise ValueError("empty or invalid code")
    return obj


def save(folder, blob):
    parse(blob)
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    key = secrets.token_hex(12)
    dst = folder / (key + ".json")
    with tempfile.NamedTemporaryFile(dir=folder, delete=False) as f:
        f.write(blob)
    os.replace(f.name, dst)
    return dst


def serve(args):
    html = Path("submit.html").read_bytes()
    token = secrets.token_urlsafe(24)

    class Intake(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, status, data, kind="text/plain"):
            self.send_response(status)
            self.send_header("Content-Type", kind + "; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Referrer-Policy", "no-referrer")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path != "/" + token:
                return self.send_error(404)
            self.reply(200, html, "text/html")

        def do_POST(self):
            if (
                self.path != "/" + token
                or self.headers.get("Content-Type") != "application/json"
            ):
                return self.send_error(403)
            try:
                self.connection.settimeout(10)
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= MAX_BYTES:
                    raise ValueError("size")
                path = save(args.inbox, self.rfile.read(size))
            except (ValueError, TimeoutError, RecursionError):
                return self.reply(400, b"Invalid submission")
            self.reply(201, path.stem.encode())

    server = ThreadingHTTPServer(("127.0.0.1", args.port), Intake)
    print(f"http://127.0.0.1:{server.server_port}/{token}", flush=True)
    server.serve_forever()


def evaluate(args):
    blob = args.submission.read_bytes()
    entry = parse(blob)
    task = entry["task"]
    seeds = json.loads(args.suite.read_text()) if args.suite else [0]
    if (
        not isinstance(seeds, list)
        or not seeds
        or any(type(x) != int or x < 0 for x in seeds)
        or len(set(seeds)) != len(seeds)
    ):
        raise ValueError(
            "Suite must be a nonempty array of distinct nonnegative integer seeds"
        )
    out = args.output
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    policy = out / "policy.py"
    policy.write_bytes(entry["code"].encode())
    record = dict(
        team=entry["team"],
        task=task,
        format=FORMAT,
        submission_sha256=hashlib.sha256(blob).hexdigest(),
        suite_sha256=hashlib.sha256(encode(seeds).encode()).hexdigest(),
        limit_s=args.limit,
        profile="diagnostic"
        if args.no_rgb or args.limit != 420 or not args.suite
        else "competition",
        engine="isaac",
        rgb=not args.no_rgb,
    )
    results = []
    with Env(engine="isaac", quality="off" if args.no_rgb else "rtx-speed") as env:
        for i, seed in enumerate(seeds, 1):
            result = episode(
                env,
                policy,
                out / str(i),
                task=make(task, seed),
                worker_class=Isolated,
                save_frames=args.frames,
                limit=args.limit,
            )
            results.append(result)
            public = [
                {
                    k: r[k]
                    for k in (
                        "status",
                        "outcome",
                        "score",
                        "maximum",
                        "execution_s",
                        "alignment_fraction",
                    )
                    if k in r
                }
                for r in results
            ]
            summary = dict(
                record, **aggregate(results), episodes=public, complete=i == len(seeds)
            )
            tmp = out / "summary.tmp"
            tmp.write_text(encode(summary))
            tmp.replace(out / "summary.json")
            print(encode(summary), flush=True)
    from .scoring import assess_stop

    if any(not assess_stop(r["status"]) and r["status"] != "tree_fell" for r in results):
        sys.exit(2)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pack")
    p.add_argument("task", choices=TASKS)
    p.add_argument("policy", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--team", required=True)
    p = sub.add_parser("serve")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--inbox", type=Path, default=Path("inbox"))
    p = sub.add_parser("judge")
    p.add_argument("submission", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--suite", type=Path)
    p.add_argument("--limit", type=float, default=420.0)
    p.add_argument("--no-rgb", action="store_true")
    p.add_argument("--frames", action="store_true")
    a = parser.parse_args()
    if a.cmd == "serve":
        serve(a)
    elif a.cmd == "pack":
        blob = encode(
            dict(format=FORMAT, team=a.team, task=a.task, code=a.policy.read_text())
        ).encode()
        parse(blob)
        with a.output.open("xb") as f:
            f.write(blob)
    else:
        evaluate(a)


if __name__ == "__main__":
    main()
