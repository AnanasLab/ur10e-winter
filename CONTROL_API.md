# Control API v1

The policy receives one decision slot every 200 ms (5 Hz, 25 controller ticks). Use observation time, without an extra sleep. Missed slots are skipped. The 250 ms action deadline is independent of the period. The policy returns either a two-tuple `(q_target, gripper_width)` or `Action(q_target, gripper_width)`. `q_target` contains six absolute joint angles in radians. `gripper_width` is metres in `[0, 0.14]`. The only terminal result is exactly `{"finish": True}`.

Each changed arm target is interpolated linearly in joint space over 25 controller ticks (200 ms). The first ramp starts at the initial joint position. Subsequent ramps start at the last interpolated reference, including when a command arrives early. Repeated targets do not restart the ramp. The final target is held until replaced. Speed, acceleration, braking and collision checks still apply, so actual motion can take longer. The gripper command is independent of this ramp.

The environment keeps the wire-compatible observation dictionary with exactly these fields

- `q`, `dq`, `q_image` are six-element floating NumPy arrays.
- `images[camera]` is read-only `uint8 H×W×3` RGB.
- `depth[camera]` is read-only `float32 H×W` metric depth in metres. Zero means invalid depth.
- `camera_info[camera]` publishes RGB intrinsics, distortion coefficients, `T_base_camera` at exposure, `size`, `depth_size`, and `depth_aligned_to_rgb=True`. Depth is aligned and has the same H×W as RGB in every environment.
- `image` is the first camera image for compatibility.
- `image_age` is the age of that primary image.
- `time` is simulation time in seconds.
- `gripper_width` is the measured opening in metres.
- `motion_blocked` reports a safety intervention.

Camera names are fixed to `wrist`, `shoulder_down`, `left`, and `right` when cameras are enabled. The environment owns timing, interpolation, speed, acceleration, joint-limit, collision, and braking behavior. Student code cannot request a control duration or frequency.

## Synchronous local simulator

The student-facing local simulator is `sdk.make(...)`. `reset()` returns the first observation and `step(action)` blocks until the next observation is published. A policy never schedules a background command or chooses a control duration. Camera rendering may run internally on a worker where the backend supports it, but that implementation detail is hidden by `step()`.

```python
import sdk

env = sdk.make("snowmen", engine="mujoco")
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(
    sdk.Action(obs["q"], obs["gripper_width"])
)
env.close()
```

`finish=True` is accepted only as the terminal action through the episode runner.
