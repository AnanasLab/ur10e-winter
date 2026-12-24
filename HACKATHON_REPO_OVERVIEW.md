# Hackathon repository preparation overview

This overview describes the current Winter/stand preparation state.

## Environment contract

The public contract is `winter-control-v1`, documented in `CONTROL_API.md` and `PLATFORM.md`.

Policies receive `q`, `dq`, `gripper_width`, `images`, `depth`, `camera_info`, `q_image`, `image_age`, `time`, and `motion_blocked`. RGB images are read-only `uint8 HxWx3`. Depth images are read-only `float32 HxW` metric metres, with zero meaning invalid depth. Camera metadata includes intrinsics, distortion, sizes, depth alignment, and the camera pose at exposure.

Policies return `(q_target, gripper_width)`, `sdk.Action`, or the terminal `{"finish": true}`. The environment owns timing, interpolation, speed, acceleration, camera delay, deadlines, joint limits, collision checks, and braking. Policies cannot select arbitrary control durations.

## Backend behavior

### MuJoCo

`engine="mujoco"` uses MuJoCo physics and the native renderer. It exposes the standard synchronous `Env` contract. Depth is clean metric depth with validity bounds and millimetre quantization. Synthetic Gaussian noise, dropout blobs, and flying-pixel blending have been removed. Tray acrylic walls use a depth-only opaque companion pass.

### Isaac Sim

`engine="isaac"` uses Isaac physics and RTX rendering. It exposes the same task and observation contract. Isaac's native RTX depth sensor remains active. The extra synthetic depth degradation layer has been removed.

### Real robot

The ZIP Gym and policy paths use `runtime.stand` and an isolated, per-attempt servo process. The Desk process pairs images with the original exposure by sequence and applies the simulator's `validate_observation` before delivery. Only the operator can authorize physical execution.

The older single-camera `Station.observe()` is internal to archive replay and shadow diagnostics. It is not the competition Gym interface. Both fixed physical cameras are mounted upside down. Raw aligned RealSense RGB and depth rotate together once at ingestion. The bundled V4L2 driver publishes upright frames directly. Simulation, previews and replay never flip them again.

## Safety

The shared motion profile limits joint speed to 0.75 rad/s, joint acceleration and braking to 2 rad/s², TCP speed to 0.30 m/s, and includes reaction-time, stand-clearance, and self-clearance margins.

The compiled geometric guard checks joint and TCP speed, acceleration, self-collision, stand collision, reaction-delay motion, and the full braking path. Blocked commands set `motion_blocked` and are logged.

The real adapter rejects stale telemetry, invalid safety status, stale cameras, missing or invalid gripper feedback, and controller communication failures. Physical execution requires operator authorization. Observation alone does not command movement.

WinterDesk isolates attempts, verifies project SHA-256 digests, limits ZIP size, separates admin and team sessions, records attempts durably, and requires explicit operator authorization before physical execution. Demo mode does not execute participant code.

## Operator diagnostics without a policy run

`service.observer` exposes an owner-only Unix socket with `latest`, `subscribe`, `history`, `save_window`, and `info`. `sdk.observe_live(socket_path)` is read-only and does not submit arm commands.

The observer keeps a rolling RGB-D, telemetry, timestamp, and calibration buffer. It can save a selected time window as a ZIP. `service.stand_session` keeps one observer alive across multiple physical attempts.

In stand mode, WinterDesk shows live camera previews and telemetry using the existing observer. It does not launch a separate participant run just to display observations.

## Web panels

### Team panel

The team panel provides team login, task selection, SDK/example downloads, ZIP upload, submission history, simulation status, live simulation observation, same-seed replay, queue position, practice/ranked submission, and published results.

### Admin panel

The admin panel provides operator login, team creation and one-time code display, task and quota configuration, stage control, queue ordering, pause/resume, calling submissions, physical authorization, stopping attempts, technical-fault registration, review, scoring, history, live stand state, camera previews, disk status, and publication control.

## Network exposure

The default operator and team ports are 8891 and 8892 on loopback. With `--port N`, the team port is N+1. The optional `--team-lan IP/PREFIX --team-cert CERT --team-key KEY` listener serves only HTTPS team routes on the specified Wi-Fi address and accepts only clients within that subnet. Admin remains on loopback. The operator may use a private SSH tunnel. See DESK.md for setup and the separate reverse-proxy option.

## HOME and gripper

Both simulators reset to `target(Q0, 0.14)` at rest. The physical arm returns to HOME with the jaw stationary. After a HOME move the hardware adapter waits 2.5 seconds after the servo stop, then checks 100 fresh idle samples before querying and opening the empty gripper. If already in HOME, the single pause follows gripper opening. Final rest and pose checks precede the policy. The web observer never initiates HOME.

## Participant camera page

After team login, `/team/#cameras` and the queue show cached pictures. Four competition views offer RGB and depth. The additional shoulder_up review camera offers RGB only. The web preview is independent of the richer Gym contract and the local diagnostics socket.

- `/team/frame?cam=wrist` returns the RGB preview and `&colors=1` the false-colour depth preview.
- `&raw=1` downloads RGB PNG. `&depth=1` downloads 16-bit single-channel PNG in millimetres with zero for missing pixels.
- The UI passes an opaque picture handle to retrieve matching images from one exposure. Expired or missing images return 404. The participant camera view has no telemetry, exposure metadata, calibration or joint state.

A background worker samples the existing observer buffer about every four seconds and retains at most three sets of encoded pictures per camera. Requests only read those bytes. Viewing does not save images, open devices or start a policy. The last picture can remain visible after acquisition stops and must not be used to assess stand readiness.

## Release workflow

Use an isolated branch and worktree for changes. Merge into main only with explicit approval. Before deployment verify the release manifest, both simulator resets, the hardware-free stand tests and the image-only HTTP tests. Restart when the queue is paused and no attempt is active.
