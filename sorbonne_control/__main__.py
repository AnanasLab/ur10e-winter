from argparse import ArgumentParser
from pathlib import Path
from sorbonne import CAMERAS
from . import Env
from .gifts import Gifts
from .tasks import TASKS, make
from .runner import episode, aggregate, encode


def main():
    parser = ArgumentParser(description="Run a Sorbonne task in simulation")
    parser.add_argument("policy", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--engine", choices=["isaac", "mujoco"], default="isaac")
    parser.add_argument("--quality", default="rtx-speed")
    parser.add_argument(
        "--camera",
        choices=(*CAMERAS, "all"),
        default="wrist",
        help="Primary view for obs['image']. Gifts always supplies all four in obs['images'].",
    )
    parser.add_argument(
        "--camera-delay",
        type=float,
        help="Override the whole RGB bundle delay (seconds)",
    )
    parser.add_argument("--command-delay", type=float, default=0.0)
    parser.add_argument("--timeout", type=float, default=0.25)
    parser.add_argument(
        "--limit",
        type=float,
        help=f"Simulated seconds per attempt (default: Gifts {Gifts.DEFAULT_LIMIT_S}, Transfer 12)",
    )
    parser.add_argument("--task", choices=[*TASKS, "transfer"], default="gifts")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--density", type=float, nargs=2, default=(90.0, 340.0), metavar=("LOW", "HIGH")
    )
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--count", type=int)
    parser.add_argument(
        "--colored",
        action="store_true",
        help="Paint the Guide parts for diagnostic runs",
    )
    parser.add_argument("--extra", type=int, choices=range(4))
    from sorbonne.winter import DIAMETERS, COVER_MM

    parser.add_argument("--diameter", type=int, choices=DIAMETERS)
    parser.add_argument("--cover", type=float, default=COVER_MM)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--video", action="store_true")
    parser.add_argument(
        "--no-save-frames",
        action="store_true",
        help="Send full RGB to the policy but skip PNG files in the episode log.",
    )
    args = parser.parse_args()
    if (
        args.task != "transfer"
        and args.quality != "off"
        and not args.quality.startswith("rtx")
    ):
        parser.error("Gifts support RTX cameras or --quality off")
    if args.seed < 0:
        parser.error("Seed must be nonnegative")
    if args.demo and args.count == 7:
        parser.error("The archived demo uses six gifts. Omit --demo for seven.")
    if args.repeat < 1:
        parser.error("Invalid repeat count")
    if args.video and args.quality == "off":
        parser.error("Video requires cameras")
    primary = "wrist" if args.camera == "all" else args.camera
    views = (primary,)
    if args.task != "transfer" or args.video or args.camera == "all":
        views += tuple(k for k in CAMERAS if k != primary)
    results = []
    with Env(
        engine=args.engine,
        seed=args.seed,
        quality=args.quality,
        views=views,
        camera_delay=args.camera_delay,
        command_delay=args.command_delay,
    ) as env:
        for i in range(args.repeat):
            path = args.output / str(i + 1) if args.repeat > 1 else args.output
            preview = None
            if args.video:
                from .video import Video

                preview = Video(path)
            try:
                result = episode(
                    env,
                    args.policy,
                    path,
                    task=None
                    if args.task == "transfer"
                    else make(
                        args.task,
                        args.seed + i,
                        density=args.density,
                        demo=args.demo,
                        count=args.count,
                        extra=args.extra,
                        diameter=args.diameter,
                        cover=args.cover,
                        colored=args.colored,
                    ),
                    timeout=args.timeout,
                    limit=args.limit,
                    preview=preview,
                    save_frames=not args.no_save_frames,
                )
            finally:
                if preview:
                    preview.close()
            results.append(result)
            print(encode(result), flush=True)
    summary = encode(aggregate(results))
    (args.output / "summary.json").write_text(summary)
    print(summary)


if __name__ == "__main__":
    main()
