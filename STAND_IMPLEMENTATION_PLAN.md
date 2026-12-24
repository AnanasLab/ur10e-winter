# Lab stand: implementation plan

**Version 1.1 · Revised after design review · 12 December 2026**  
Scope: implementation proposal, not a record of completed hardware or simulator tests.

## Review guide

- [Existing assets](#2-reuse-and-boundaries) · [Live observer and capture campaign](#3-capture-the-real-stand-first) · [Frame conventions](#4-establish-one-metric-geometry-and-clock)
- [Rendering and sensor fidelity](#5-rendering-and-sensor-qualification) · [SDK and timing](#6-public-sdk-and-asynchronous-runtime) · [Robot and planner](#7-dynamics-planning-and-physical-execution)
- [Queue and operations](#8-queued-service-artifacts-and-ui) · [Four evaluation metrics](#9-one-scoring-protocol-across-tasks) · [Delivery gates](#10-delivery-order-and-release-gates)

**Start with the one-week feasibility spike in [§10](#10-delivery-order-and-release-gates).** Before freezing the SDK or building the queue, establish what the physical rig and driver deliver, compare native NuRec against one textured USD scene, test grasp dynamics, and measure compute contention and policy timing. A week is a decision point, not a promise that hardware fixes or qualification will be complete.

## 1. Product and acceptance criteria

Host one submission queue on `robot` for asynchronous manipulation policies. Score Isaac Sim episodes in virtual time, test real-time transfer separately, and run the same policy package on the physical UR10e + Robotiq 2F-140 only after qualification and approval. Researchers can observe the physical stand without reserving it. Replay supports offline development against recorded streams.

First detect a large rigid object's keypoints from RGB-D, plan a collision-checked approach, grasp, transport, release and verify placement. Generalize to another shape or constrained placement, then clutter and obstacles, then chess as a precision stress test. Task rules belong in scenarios and evaluators, not the backend.

Decisions:

- Observation delivery, motion execution and policy inference are independent. A read never advances or pauses the world.
- One active compute-intensive lease initially. FIFO applies to bounded evaluation groups and hard-limited interactive sessions, not entire suites. Passive observation is separate.
- Choose one shared scene for all views from paired measurements. Avoid camera-specific compositors unless profiling and held-out perception justify them.
- Target five RGB-D streams. A qualified reduced rig can unblock development and a separately versioned benchmark. Never silently substitute channels or compare different profiles as equivalent.
- Publish exactly four policy objectives: unwanted collisions, execution time, precision and success rate. All other measurements are engineering diagnostics, not policy objectives.
- Version the robot, camera rig, assets, renderer, runtime, scenarios and evaluator together. A changed benchmark gets a new version, not a silent leaderboard update.

## 2. Reuse and boundaries

Start a dedicated service/SDK project. Keep the current reconstruction workspace as an asset source. Import pinned snapshots or packages with provenance rather than relying on mutable host paths. Confirm asset redistribution rights before packaging.

- `robot:~/sorbonne-sim/`: use the workspace, material and scene assets, `workspace.py`, `usd_assets.py`, RTX setup in `rtx.py`, camera response and Warp kernels in `optics.py` and `cuda_sensor.py`, and the existing timing/transport tests. Audit `physx.py`, `transport.py` and `env.py` before adapting them. Current kinematic replay, four-camera RGB and synchronous stepping are references, not the final execution contract.
- `robot:~/ruka/lib/robomath/collision/data/`: compare the limited UR10e + Robotiq URDF and sphere sets against the installed arm, bumper, fingers, camera holders and controller. Do not interchange UR10 and UR10e files based on names.
- `robot:~/chess-play/current/live/`: inspect `driver.py`, `flow.py`, `grip.py`, `camera_rig.py` and recording code. The timed path uses 8 ms references; joint return and Cartesian endpoint commands have different semantics. Compare with Ruka/robod and select the physical adapter before M0; distinguish documented, replay-tested and physically qualified capabilities.
- `robot:~/robot-splat-v2/{alignment,realsense}/`, local `runs/take-63e51f38/`, `isaac_scene/` and `scripts/capture_realsense.py`: bootstrap calibration and data inventory. Treat the local assembled USD as a comparison model, not a second source of robot truth. The capture script can fall back to RGB only; it is not a simultaneous five-camera qualification test.
- Pin Isaac Sim 6.2.0 as installed on `robot`, GPU driver, Kit extensions, cuRobo build, CUDA and policy images. Keep Isaac's Python environment separate from policy dependencies.

Suggested ownership: `sdk/` for public data types and client, `runtime/` for clock, commands, streams and recording, `backends/{isaac,real,replay}/`, `rig/` for calibration and asset build tools, `planning/`, `scenarios/`, `evaluators/`, `service/` for queue and workers, `web/`, `examples/`, `tests/`. Store large immutable captures and assets outside source control, indexed by content hash.

## 3. Capture the real stand first

### 3.1 Establish observation ownership

1. Inventory existing producers, recordings and devices. Subscribe to the current owner if possible. Do not open competing RealSense pipelines, change exposure settings or start motion during another job. Schedule a handover if exclusive device access is needed.
2. Run one persistent acquisition service with a read-only state source and one stream owner per serial. If the controller integration requires one connection, let the owner fan out telemetry internally. Publishing or viewing observations must never require an arm command session.
3. Enumerate supported profiles and USB topology. Log firmware, stream formats, exposure, gain, white balance, emitter/laser settings where available, filtering and depth units. Record actual native color and depth intrinsics and distortion, depth-to-color extrinsics, stereo baseline, timestamps, frame counters and negotiated rates. Keep calibration per serial **and** stream profile.
4. Test all five devices together for at least 10 minutes per condition, first idle, then with recording and expected compute load. Report delivered rates, gaps, resets, missing depth, interference, clock drift and latency. Map serials to root controllers and negotiated link speeds. For USB fallback, check cables, flex routing, extenders, powered hubs and controller sharing; budget replacement cabling or a dedicated USB controller with owner and lead time. Retest after changes.

Initial inventory, not a promise of simultaneous throughput:

- `right`: D455, `341522301364`, fixed. Last recorded depth present.
- `left`: D455, `333422301701`, fixed. Last recorded depth present.
- `wrist`: D405, `218622271876`, tool-mounted. Last capture USB 2.1, no depth.
- `shoulder_down`: D415, `319522066131`, shoulder-mounted. Last recorded depth present.
- `shoulder_up`: D415, `323522061135`, verify actual mounting link. Last capture USB 2.1, no depth.

Test the full HD load where supported, then negotiate native color/depth modes and delivery rates independently. Freeze a common achievable profile for sim and hardware: e.g. `rig-v0` for a qualified subset, `rig-v1` for all five RGB-D streams. A missing required channel invalidates that run as infrastructure failure, not policy failure. Publish unavailable optional streams explicitly.

### 3.2 Always-on 30-second observer

- Timestamp acquisition in device time and host monotonic time. Estimate offset/drift and exposure midpoint; record uncertainty, receipt and publication times. Preserve raw frames and calibration references. Keep high-rate `q`, `qd`, gripper feedback, TCP state, faults, actions and events on the same timeline.
- Maintain bounded per-stream rings indexed by timestamp and sequence number, retaining the latest 30 seconds. Preallocate by maximum negotiated rate plus jitter. Copy or pin a consistent snapshot on export without stalling acquisition. Return explicit gaps if overwritten; never give clients a reference to reused storage.
- Keep full negotiated history even when idle. Two 1280×800 and three 1280×720 streams at 15 Hz with RGB8 + equal-resolution uint16 depth would cost 360.96 MB/s, 10.83 GB/30 s or 21.66 GB/minute before padding and copies. Budget from actual native formats, strides and rates. Store native depth once, register on demand, benchmark bounded-latency lossless compression and avoid per-client copies. Move acquisition off-host if needed; never reduce history to preview quality silently.
- Measure inter-camera and robot-state timing with a common visible event tied to timestamped telemetry. Report offset, drift and tail uncertainty under load; evaluate hardware sync where supported. At 0.5 m/s, 10 ms means 5 mm translation before rotational error. Gate moving-frame validity on the task error budget, not host arrival time alone.
- Publish latest samples locally through shared memory, notifications and read-only RPC. Remote preview uses bounded, compressed streams; research exports preserve original depth and calibration. Drop intermediate preview frames for slow readers. Restrict physical feeds and exports to authorized researchers; expire unsaved data automatically. No command endpoints or robot device access in the observer client.
- SDK: `observe_live()`, `latest()`, `history(seconds=30)`, `subscribe(stream)`, `save_window(start, end)`. Expose frame age and unavailable streams even when the stand is idle. Verify two remote viewers, a recorder and one evaluation can coexist without camera contention.

### 3.3 Real capture campaign

Use existing recordings and the passive buffer immediately for static scenes, timing and repeatability. A single current image is not a clean plate: the arm hides parts of the room. Reserve an operator-supervised session for viewpoints, calibration targets and moved objects. Never put target boards, people, moving robot pixels or task objects into baked backgrounds.

Collect and tag these sets:

1. **Static repeats:** 30-second bursts per lighting state, empty tray, stationary arm, stable exposure. Measure temporal variation, holes, depth bias, spatial correlation and camera lag. Include a color chart and measured planar targets at near, working and far ranges, then remove them for texture capture.
2. **Fixed views:** use ordinary recordings for held-out comparisons. Collect complementary clean views only if needed for texture repair or a justified caching experiment.
3. **Shoulder cameras:** inspect brackets and identify parent links first. Validate the resulting FK across recorded configurations and settled poses, checking flex, drift and occlusion separately.
4. **Sparse wrist alignment, not reconstruction:** start with 8–15 distinct settled poses including initial holdouts. Cover center, corners, low approaches and oblique views with rotations about different axes. Save short RGB-D bursts, surveyed targets, native calibration, timestamps, measured joints, TCP and jaw state. Reserve poses before fitting. Validate separately on unseen ordinary motion clips from the observer across sessions, workspace regions, ranges and orientations. A few holdouts or adjacent frames cannot establish worst-case accuracy. Request extra deliberate poses only for documented gaps or poor conditioning.
5. **Material and motion trials:** matte, dark, reflective, translucent and thin objects, real moving shadows, static and moving arm, open/closed gripper, successes and slips. Record raw native streams, state and exposure metadata. Include different days/lighting, not just adjacent frames.
6. **Blind validation:** split by complete trajectory, pose region, object layout and session before fitting. Do not texture from evaluation images or expose evaluation object locations in caches. Keep a held-out physical repeatability set to measure real-versus-real variation.

Every capture has a manifest: rig/asset IDs, timestamps, poses, lighting, stream metadata, operator notes, masks, split, quality flags and checksums. Build a coverage report of unobserved pixels/surfaces and request targeted recaptures instead of inventing metric depth.

## 4. Establish one metric geometry and clock

- Canonical reference is UR controller base, SI units, six named joints in shoulder-pan, shoulder-lift, elbow, wrist-1/2/3 order. `T_A_B` maps B into A. Optical coordinates are OpenCV +X right, +Y down, +Z forward. Convert USD camera axes exactly once. Store controller base ↔ URDF base ↔ Isaac world, flange ↔ tool0 ↔ TCP and camera mount offsets explicitly.
- Compare measured controller TCP, independent FK, imported articulation and cuRobo FK over recorded configurations. Verify tool offset, pad separation versus gripper feedback, joint zeros, limits and camera bracket dimensions. Include holders and protrusions in visuals and collision proxies.
- Calibrate fixed extrinsics against surveyed targets. Fit shoulder mounts from the sweep. For the wrist, first constrain `T_tool_camera` from known workspace targets and robot FK across the sparse calibration poses. Independently check `T_base_scan` against measured static stand features, preserving the established metric scale unless independent measurements contradict it. Freeze the mount before correcting local mesh residuals. Do not let room reconstruction errors masquerade as a tool offset. Interpolate measured joints to exposure time. Validate on reserved poses and recorded motion; if poses do not constrain the fit, acquire the missing orientations, not a room survey.
- In `runs/take-63e51f38/`, order right / left / wrist / shoulder-down / shoulder-up: `alignment/realsense_cameras.json` median PnP residuals are 0.906 / 0.839 / 0.849 / 1.159 / 1.872 px. `verification/realsense_verification.json` median **render-versus-photo** marker shifts are 0.77 / 1.30 / 2.205 / 8.538 / unavailable px. The latter are not PnP errors. Shoulder-down used 20 tags at 1920×1080 with zero recorded distortion coefficients.
- `alignment/scan_to_urbase.json` reports SE(3) RMSE 5.593 mm and scan reprojection median/p90 4.261/10.186 px. Investigate shoulder-down disagreement by separating scan registration, reconstruction, lens model, mount and capture pose. Neither residual establishes absolute accuracy. Translate pixel error via `z * error_px / fx`, include depth and timing uncertainty, and verify against surveyed geometry across the task volume.
- Generate one versioned scene manifest with three derived products: visual meshes/textures, PhysX contact shapes/materials and conservative planning geometry. Test transform agreement and coverage after every asset build. No holes or floating obstacles derived from noisy depth in the contact model.

## 5. Rendering and sensor qualification

### 5.1 Compare two shared scenes

**A — Native NuRec.** Load `isaac_scene/environment/robot_env_nurec.usdz` using `assemble_isaac_scene.py` and the export provenance in `build_clean_env.py`. Verify actual rendering in pinned Isaac 6.2, scale, visibility, occlusion against moving meshes, depth render products and sensor compatibility. A valid USD reference does not prove valid sensor depth. Use measured geometry for missing metric surfaces and charge its cost to this candidate. Reject inconsistent RGB/depth visibility.

Keep asset lineages separate: `runs/take-63e51f38/splat/train_stats.json` reports 3,000,000 trained Gaussians; `isaac_scene/environment/scene_metadata.json` reports 800,000 input and 653,419 retained. Sorbonne's roughly 135k/166k variants are separate candidates, not counts for this USDZ. Hash each tested export, verify actual counts and record pruning, transform and source.

**B — Lightweight textured USD.** Start with Sorbonne's existing room mesh and registered scan. Repair only missing patches from confidence-filtered measured depth or mutually consistent offline splat views. Use existing photographs and offline renders for appearance, not a new wrist survey.

1. Retain Sorbonne's measured tray, stand, acrylic, robot, mounts and other important geometry. Refit missing planes, boxes and mesh patches from calibrated depth across views. Prefer fitted surfaces and measured dimensions over triangulating every noisy pixel. Model thin edges and transparent walls explicitly where depth fails.
2. Project real photographs into UV atlases or projective textures. Fuse only visible, depth-consistent samples; choose sharp, near-normal views, normalize exposure across seams and store confidence. Use a simple plane for a wall or monitor, a handful of polygons for furniture and a cubemap only for distant surfaces with negligible parallax. Estimate worst-case parallax `fx * translation / distance` before treating a surface as infinitely far.
3. Separate appearance baked under fixed illumination from materials intended for relighting. Use unlit/emissive appearance without unintended light emission for photographed backgrounds. Use neutralized albedo, measured material response and dynamic lighting on the task surface. Do not light a baked shadow twice. Keep optional reflection probes for the robot and transparent fixtures.
4. Remove task objects, movable fixtures, arm, mounted cameras, cast shadows and specular ghosts from static textures. Use the registered room reconstruction for background coverage. Label unresolved depth invalid. Keep the source and confidence of every reconstructed patch in the asset build manifest.

### 5.2 Shared rendering rules

Both candidates use the same five camera transforms, dynamic RTX arm, jaws, pads, housings, tray, objects, lighting, measured fixtures, contact shapes and planning geometry. Remove duplicate scanned robot and workspace surfaces. Never infer planning clearance or contact shapes from unsupported splat depth. Validate moving silhouettes, reflections, transparency, shadows and depth discontinuities on the same timestamped scene.

Do not build a shoulder atlas, custom shadow-ratio compositor or separate wrist renderer initially. Only test fixed-view caching if profiling shows significant removable static cost. Require a net end-to-end gain and no measurable degradation at grasp boundaries, through glass or across cameras. A plate pasted over a full scene is not an optimization.

### 5.3 RGB-D consistency

- Use the same scene snapshot, intrinsics and visibility convention for all passes. Composite opaque geometry in linear color with metric optical Z, edge coverage, foreground IDs and invalid-depth rules. At boundaries, resolve geometry before sensor degradation. Do not blend depth across foreground/background edges or treat a missing measurement as free space.
- Preferred path: include cheap, camera-visible static proxy geometry in the depth sensor render product so Isaac sees foreground/background discontinuities. Replace expensive room shading with projective textures. Verify RGB replacement, depth and occlusion against test scenes. Do not assume Isaac's depth post-process accepts an arbitrary external depth buffer.
- Never apply lighting, ISP response, distortion or noise twice to measured imagery. Keep RGB, depth and labels in consistent rectified coordinates. Test metric depth at thin objects, pads, tray edges and material boundaries before cosmetic tuning.

### 5.4 NVIDIA sensor implementation and calibration

Hide `isaacsim.sensors.experimental.rtx` in 6.2 (`RtxCamera`, `CameraSensor`, `SingleViewDepthCameraSensor`) behind a stable internal adapter with profile contract tests. Start with one native depth path. Consider a custom disparity kernel only after a measured failure, then qualify one implementation per scored version. Compare `distance_to_image_plane` and `depth_sensor_distance` against known planes including off-axis points before publishing axial Z in meters. Verify dimensions and units on the installed build.

- **D455:** NVIDIA lists a certified asset at `/Isaac/Sensors/RealSense/D455/rsd455.usd`. Inspect the selected camera prim and embedded render-product attributes. Pin the asset version and override profile-specific calibration from each physical serial. NVIDIA warns official camera attributes can change. Certification does not establish a match to these two devices.
- **D405:** model short-range color stereo with ISP-derived RGB. Do not assume a separate RGB imager or D455-style projector. Check actual stream mapping, rectification, clipping, registration and holes at jaw and grasp distances; do not assume perfect alignment.
- **D415/D455:** calibrate native optics and offsets per serial. Measure depth bias, holes and instability individually, together at normal settings and with alternative supported emitter settings. Single-view processing cannot reproduce interacting projectors. Fit empirical degradation only if observed effects change perception; document residual limitations.
- **Depth:** the installed implementation exposes baseline, focal length, sensor size, maximum disparity, confidence threshold, distance cutoffs, disparity noise downscale, noise mean/sigma and outlier removal. Start with measured optics and ranges. Fit disparity residuals (`d = fx * baseline_m / z_m`), spatial and temporal correlations, invalid fractions and edge artifacts on the training captures. Test material failures, interference and close-range clipping separately. Single-view postprocessing approximates stereo; it does not reproduce an exact RealSense firmware/IR pipeline.
- **RGB:** prioritize extrinsics, depth, occlusions, materials and latency first. Match basic exposure, white balance and response. Defer Bayer, detailed ISP, motion blur, readout and temporal residual fitting unless paired trials demonstrate a policy-relevant gap.
- **Registration:** represent native depth and color sensors separately when their optics differ. Deproject native depth, transform to the color camera, z-buffer and publish color-camera Z at rectified RGB pixels. Match real filtering order, holes and timestamp skew. Provide `ideal`, `native_isaac` and `matched` modes; use only the frozen matched profile for scored runs.

References checked for Isaac Sim 6.2:

- [Depth asset catalog](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/assets/usd_assets_depth_sensors.html)
- [Depth sensor example and asset wrapper](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/sensors/isaacsim_sensors_camera_depth.html)
- [RGB cameras, optics and ISP](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/sensors/isaacsim_sensors_camera.html)
- [Experimental RTX API](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/py/source/extensions/isaacsim.sensors.experimental.rtx/docs/index.html)
- [Omniverse camera extension and disparity model](https://docs.omniverse.nvidia.com/kit/docs/omni.sensors.nv.camera/latest/camera_extension.html) — confirm latest documentation against pinned Kit extensions.

### 5.5 Performance and fidelity experiment

Sorbonne reports four RGB views with PhysX 480 Hz and `rtx-speed` at 61.30 ms median / 63.01 ms p95 per 15 Hz step over 45 timed steps with Kit threads 8+8. Fixed views were 640×480, the arm was kinematic, and there was no concurrent policy. This is a useful reproduction target, not proof of five RGB-D streams.

1. Reproduce that baseline and record separate costs for physics, state transfer, each render product, depth, compositing, readback, recording, planning and inference. Check rendered pose versus timestamp with an identifiable moving object to catch one-frame lag.
2. Replay identical trajectories through A and B at the five-view HD stress profile and feasible rig profile. Add depth and registration, dynamic physics, dummy GPU load, representative policy and cuRobo, recording and continuous physical capture incrementally. Record throughput, stage p50/p95/p99 and worst stalls, backlog, frame age/drops, GPU utilization, peak VRAM, CPU, RAM and disk bandwidth. Distinguish measured results from placeholder loads.
3. Keep textures and intermediates GPU-resident, reuse render products/buffers, avoid debug readbacks, overlap transfers and stagger independent sensor deadlines. Test reduced reflection/path limits, baked indirect light, one update per exposure, no gratuitous accumulation. Test temporal upscaling on moving fingertips before enabling. Keep the geometry and optics of thin objects intact.
4. Size physics timestep by contact convergence, not image frequency. Test 240/480/960 Hz or compatible substeps, compare slip, penetration, tracking and contact events; sample the timed trajectory at the actual physics time. Re-run the timing test with dynamic fingers, all cameras, a representative GPU policy, cuRobo and recording for at least 10 minutes.
5. Compare held-out foreground, background and transition bands separately: reprojection, silhouettes, depth bias/holes, edge artifacts, temporal stability and capture latency. Run frozen keypoint/pose estimators and compare 3D keypoints, grasp selection and planning decisions against paired real data. Report uncertainty over independent scenes; do not select on whole-image PSNR dominated by the static room.
6. Set tolerances before comparison from real repeatability and task error budgets. Among candidates passing geometry, sensor and perception gates, select by throughput, memory and maintenance cost. If neither passes, isolate the failing component and retest before committing. At 15 Hz the old 63.01 ms p95 leaves only 3.66 ms; no headroom is assumed. Require sustained 1× without backlog and qualified stream timing only for real-time mode. For scored simulation publish wall cost per simulated minute and capacity separately. Test managed worker separation or a versioned lower profile if needed; never adapt fidelity per policy.

## 6. Public SDK and asynchronous runtime

### State and time

- `env.observe()` returns an immutable latest snapshot immediately. `await env.next_observation(after=...)`, `camera.next_frame()`, `state_at(t)` and subscriptions support fresh or historical data. `observe_sync(streams, max_skew, timeout)` explicitly waits or returns a timeout with missing channels. No implicit global camera barrier.
- Include episode ID, clock ID, sample sequence, capture/receipt/publication time, validity, freshness and calibration ID. Robot state includes measured `q[6]`, `qd[6]`, TCP pose, optional twist/wrench and measurement source. Gripper reports measured/estimated width, target, moving, contact/object indication and current where available. Do not invent missing values or equate object indication with a verified grasp.
- Camera frame: RGB uint8 H×W×3, aligned optical Z float32 meters with validity mask, rectified `K`, `T_base_camera` at exposure, native metadata and optional raw streams. Flag stale/unsynchronized transforms. Keep ground truth, segmentation, detailed contact and evaluator state outside the policy connection.
- Optional Gym wrapper submits once, waits until the next tick and reads; `Continue` never reissues a trajectory. Policy code uses the environment clock for deadlines, sleeps and observation age.

### Execution clocks

1. **Scored simulation:** asynchronous virtual time with measured policy latency on a fixed managed compute class. Simulation throughput must not directly determine execution scores. Freeze the scheduling protocol, hardware class, clock resolution, delivery delays, startup allowance and policy timeouts with the benchmark.
2. **Real-time simulation:** wall-paced interactive and transfer tests only on qualified profiles. Log missed deadlines and stale frames; do not hide lag. Label slower interactive sessions explicitly. Lease expiry always uses host monotonic time.
3. **Hardware:** monotonic wall time with actual sensing, computation, transport and execution delays. No virtual pauses. Replay uses recorded timestamps; manual stepping and fixed-latency experiments are unscored.

**Scored scheduler prototype.** Start with one outstanding decision per policy. Deliver a timestamped snapshot/events at virtual dispatch time `t`, not necessarily frame exposure time. Measure host elapsed time `L` from dispatch through completed policy output, including preprocessing, GPU completion, inference, cuRobo, postprocessing and policy-side communication. Exclude simulator rendering and scheduler waits; prohibit unmetered background computation between decisions. Use explicit event waits/yields for policies requiring fresh observations. Keep model setup bounded and blind to the task.

Schedule the result at the first control tick at or after `t + L + modeled delivery delay`, adding only delays not already measured. Advance physics, existing commands, sensor exposures, faults and evaluator events through that interval before applying the result. The engine may calculate this interval after computation finishes; the policy cannot see future samples or pause virtual motion. Preserve bounded sensor history for the next dispatch. At equal ticks process faults, expiry and terminal checks before command admission; freeze event ordering and rounding in tests. Discard results arriving after termination.

Example: dispatch at 1.000 s and 180 ms of policy computation means no application before 1.180 s, even if simulating that interval takes 500 ms on the host. Test with imposed renderer delays and blocking inference. Isolate compute or serialize simulator work outside the measured interval if contention biases `L`. A free-running unmetered client is not eligible for scored runs.

Measured latency gives **statistical**, not bitwise, repeatability. Record dispatch, input sequences, latency, scheduled and actual application ticks, and outcomes. Repeat paired seeds, replay recorded scheduling decisions and test a frozen-latency diagnostic mode to separate timing variance from physics variance. Do not mix timing protocols in one ranking.

### Commands

- `arm.follow_trajectory(t_s[N], q_rad[N,6], qd?, qdd?, expected_start, tolerances)` returns a handle immediately. Times increase strictly from zero. Specify joint order and interpolation. Validate shapes, finite values, limits, duration, the continuous resampled path and measured agreement at execution start within executor-bounded tolerances. Report stale requests explicitly. No dynamic `scene_revision` is available; policies own their perceived world model. Only static workspace and calibration revisions are authoritative.
- `arm.joint_target(q[6], profile)` is a convenience request routed through a validated motion generator, not a teleport or claim that a straight segment is collision-free. `gripper.target(width_m, speed_m_s, force_fraction)` uses an independently calibrated channel. Support scheduled gripper events tied to trajectory progress with cancellation semantics.
- Handle lifecycle: pending → accepted → running → succeeded, rejected, failed or canceling → canceled. Include ID, progress, timestamps, measured tracking error and terminal reason. `await handle` waits for the terminal result. Cancel acknowledgment is not proof of rest. Wait for measured stop before replanning by default.
- `arm.replace_trajectory(active_id, handover_time, expected_state, tolerances, trajectory)` is capability-gated. Validate continuity, limits, timing and measured tracking at the future handover, not against stale observation state. Atomically swap only the validated future segment. Reject late or incompatible requests explicitly; rejection leaves the existing valid plan active unless independent fault handling requires a stop. Mark the old handle `superseded` only on successful handover. Test stale IDs, late inference, discontinuities, cancellation races and tracking deviations.
- Reject conflicting ordinary commands. If replacement is unsupported, return `unsupported` and require explicit cancel, measured rest and replanning. Advertise only qualified shared capabilities per profile; defer unrestricted servo control. Deduplicate episode-scoped command IDs. On unknown physical outcomes query state, never replay automatically.
- Provide `hold`, timeout, client-loss and fault handling in the executor independent of Python callbacks. Test blocking inference, callback exceptions, stale frames, cancellation during a grasp, resets with pending IDs and a client disappearing mid-motion.

## 7. Dynamics, planning and physical execution

1. Prototype the coupled linkage against a reduced-coordinate or simplified contact model before choosing. Preserve measured aperture, pad motion, geometry, compliance and friction. Compare tracking, empty closure, contact width, off-center and thin grasps, sliding, slip, lift, transport, release and failures against physical traces. Sweep timesteps and solver iterations; measure jitter, penetration, ejection and cost. Choose the simplest converged model matching real behavior. Kinematic replay is for rendering tests only. Never attach objects artificially in scored physics.
2. Provide optional cuRobo utilities outside the environment. Convert perceived keypoints and uncertainty to candidate TCP poses in application code. Support multiple IK candidates, ordered waypoints, linear approach/retreat tolerances and explicit stop/grasp/reobserve checkpoints. Build the world from versioned fixed geometry plus policy perception, never hidden simulator poses. Check self-collision, cameras, gripper opening, obstacles and carried geometry. Permit only intended phase-specific contacts.
3. Verify grasps using observations. Attach an estimated object proxy only in the planner; remove it on release or loss. Revalidate against current `q`, policy perception age and changes in the policy's own world estimate. Monitor for drops asynchronously. Test a route around an obstacle whose endpoints alone would permit a colliding shortcut.
4. Before M0 compare Ruka/robod and the live timed executor by offline reference replay and interface inspection. Document interpolation, cadence, telemetry timestamps and fan-out, gripper feedback, replacement, cancellation, stopping, tracking and fault semantics. Reject endpoint-only substitution for a timed path. The selected physical adapter defines the common SDK minimum. Verify under supervision before enabling capabilities. A dedicated local owner handles control updates independently of policy timing.

### Physical admission gates

- Bind qualification to the package, weights, executor, rig, tools, task and operating envelope. Material changes invalidate approval. Require offline replay and command validation, then a predefined simulation suite with zero qualifying forbidden contacts, no limit violations and passing cancellation, disconnect and recovery tests. Freeze seed count, coverage and task requirements before trials. Simulation is evidence, not a safety guarantee.
- Require physical shadow execution without motion authority. The responsible robotics team must independently qualify controller safety planes, TCP speed and force limits, payload/tool settings, joint and wrist cable-wrap restrictions, workspace readiness, emergency stop and recovery for the actual installation. Do not rely on policy perception or simulation for personnel safety.
- Require separate authorization for a supervised reduced-speed dry run of each new digest, then explicit operator approval for normal operation within the qualified envelope. Each physical run requires a reservation and preflight. No direct controller access from policies. Revoke command ownership on failure, request controlled stop, confirm measured status and require operator recovery when uncertain. No automatic physical retries or motion on `reset()`.

## 8. Queued service, artifacts and UI

- Separate the `robot` control plane (API, authorization, queue and experiments), Isaac worker, managed policy worker (perception, inference and cuRobo), and physical gateway (observer and independent local execution owner). Start with FastAPI, transactional SQLite and one scheduler after feasibility. Co-locate only where tested. No arbitrary researcher GPU jobs during physical motion on an unqualified shared host. Test observer continuity and control independence during worker crash, overload and restart. Separate hosts if resource or fault isolation fails.
- Submit code, entry point, dependency lock, runtime and weights digests, required capabilities/streams, resource class, scenario/evaluator versions, seeds and limits. Scored jobs use pinned managed compute only, no arbitrary remote endpoints, outbound network or direct devices. External inference is restricted to explicitly unscored simulation under data-access rules; never forward physical feeds to it.
- Start a fresh isolated policy process and ephemeral writable environment per scored episode; cache only immutable packages and weights read-only. Bound resources and blind `setup()` to the layout. Warm policy reuse is interactive only. Reuse Isaac only after reset tests covering scene, physics, random state, buffers, handles and events; restart when uncertain.
- Use local RPC and producer-owned bounded frame slots with read-only consumer mappings, episode-scoped access, sequence/generation checks before and after reads and explicit overwrite gaps. Copy stable snapshots where needed. No consumer-held lock may stall production. Test slow, crashed and stale readers and revoke access between episodes. Use authenticated transport between managed hosts.
- FIFO lifecycle: submitted → validated → queued → leased → setup → running → finalizing → terminal. Split suites into bounded groups with episode and wall-time budgets; admit only episodes fitting the remaining lease, then return unfinished work to the tail. Keep one outstanding group per submission. Persist leases, heartbeats, deadlines and cancellation. Recover abandoned simulations with explicit rerun records, never retry physical motion automatically. Pending approvals do not occupy a worker. Passive observation stays available.
- Interactive simulation jobs use the same queue, one lease, no priority bypass and an initial hard maximum of 30 minutes from allocation. Warn before expiry, reject further actions at expiry, terminate client, reset worker, release lease. A disconnect cannot extend the deadline. No scored interactive episodes.
- For every episode: load immutable scenario and seed, settle and validate streams, begin recording, reveal task and start clock together, run policy, adjudicate independently, capture terminal state, finalize artifacts, clear all buffers and outstanding actions. Quarantine infrastructure failures with reasons; policy crashes and timeouts are scored failures.
- **Standard:** persist manifest, calibration/asset hashes, policy digest, clock mapping and scheduling trace, state, submitted and applied references, events, terminal outcomes, evaluator evidence, selected observations and compressed preview. Retain seeds and reconstruction inputs without promising pixel-identical rerendering.
- **Diagnostic:** additionally preserve full sensor windows around failures, collisions, slips and selected events. **Research capture:** explicitly reserve complete lossless native RGB-D recording and storage. Favor full capture for nonrepeatable physical trials. At the §3.2 example rate, 50 one-minute episodes exceed 1 TB uncompressed. These tiers affect persistence, never the live 30-second history or policy inputs.
- Preflight quotas, retention, sustained write bandwidth and bounded asynchronous writer queues. Report gaps; quarantine episodes missing required evidence. Use chunked sensor arrays/video, Parquet histories and JSONL events. Validate random seeks and 30-second exports. Keep the recording profile fixed within each comparison.
- Replay implements the same read API and timestamps, with explicit rejection of counterfactual commands. Support offline perception evaluation, not claims of closed-loop performance. CLI: `submit`, `jobs`, `logs`, `watch`, `results`, `session`, `observe`, `capture`, `replay`. Dashboard: queue, expiry, physical read-only feed, episode timeline, synchronized cameras, tracking overlay, four scores and diagnostic drill-down.

## 9. One scoring protocol across tasks

Freeze `metrics-v1` before comparing submissions. Each task supplies only goal geometry, allowed contacts, tolerances, success predicate, measurement source, deadline and terminal observation window. The evaluator owns aggregation. Policies cannot declare success, alter thresholds or select which trials count.

1. **Unwanted collisions (lower):** mean qualifying forbidden body-pair onsets per attempted episode. Classify arm, wrist/camera housings, tool body, finger bodies and designated grip surfaces separately. The evaluator allowlist excludes normal support and named interactions such as pad-to-target contact, independent of policy-declared phases. Freeze detectability, debounce and release thresholds on labeled traces. Continuous contact with one body counts once; contacting three bodies counts three events. Log peak force, impulse, duration and affected bodies where available as diagnostics. Predefine severe-contact termination and failure rules.
2. **Execution time (lower):** mean environment seconds from task reveal to first independently verified completion **on successful episodes**, including sensing, planning, inference, recovery and settling. Use §6 virtual time in scored simulation and wall time on hardware. Report native seconds per task and normalize by deadline for cross-task aggregation. No timeout imputation.
3. **Precision (lower error):** mean normalized terminal residual across independently measurable placement attempts, including measurable misses. Freeze the observable attempt predicate and settled measurement window per task. Divide each absolute component error by its frozen tolerance and take the maximum required component per episode. Handle symmetries and publish native units. No synthetic error cap. Distinguish no attempt or unmeasurable policy outcome from evaluator malfunction; quarantine infrastructure failures.
4. **Success rate (higher):** independently verified completions divided by attempted episodes, with failure on policy abort, timeout or unmet task conditions. Define how forbidden contact affects completion in the frozen protocol; do not retroactively choose a rule.

Use identical seeds and fixed task weights. Average per task, then macro-average over the complete suite. Publish denominators, missingness reasons, coverage and uncertainty for every objective. Empty conditional samples are undefined, never zero; do not silently drop undefined tasks or renormalize suite weights. Report paired common-success and common-measurable comparisons to expose selection bias. Include fixtures for immediate abort, no successes, measurable misses, unobservable placements, sustained contacts and infrastructure loss. No hidden weighted score or fifth objective.

**Physical measurement gate:** evaluate independent cameras, surveyed targets, evaluator-only fiducials, instrumented goals or post-episode measurements during F0. Validate pose uncertainty against known placements over the workspace, including orientation, occlusion and lighting changes. Initially target uncertainty below one-third of each tolerance; ratify the uncertainty definition and threshold before scoring. Policy cameras alone are not independent ground truth.

Calibrate contact detection using synchronized external views, telemetry and blinded annotation. Establish detectable event thresholds and agreement on labeled traces, then apply comparable grouping and thresholds in simulation. Keep raw physics contacts for diagnostics. Physical execution may be qualified before physical scoring. Withhold hardware benchmark claims if precision or contacts cannot be measured reliably; never substitute zero or policy estimates. Report hardware and simulation separately.

## 10. Delivery order and release gates

### Pre-M0: one-week feasibility spike

Run four workstreams in parallel with small test harnesses, not production infrastructure. Establish baselines on day one. Use existing recordings when hardware access is unavailable; mark untested live conditions unresolved. No physical motion without §7 authorization.

- **F0 — Rig and calibration (§§3–4, 9):** deliver simultaneous USB/profile inventory, timing uncertainty, a 30-second replayable sample, mount checks, coverage gaps, remediation estimate and independent metrology options.
- **F1 — Rendering (§5):** reproduce Sorbonne and compare native NuRec with textured USD under identical cameras, dynamic geometry and measured poses. Deliver paired real/virtual keypoints, visibility and depth checks, cost breakdown and candidate decision.
- **F2 — Dynamics and execution (§§6–7):** deliver driver capability comparison and adapter choice, coupled versus simplified grasp traces, convergence/cost results and an asynchronous motion prototype. State which operations remain unsupported or unverified.
- **F3 — Compute and scheduling (§§5–6, 8):** add concurrent loads incrementally. Deliver resource and latency distributions, virtual-clock test traces, recording budgets, observer interference results and a co-location or managed-worker recommendation.

**Exit review:** record pass, qualified fallback or blocker per workstream, with evidence, owner and retest criteria. Do not freeze unsupported capabilities or treat a dummy load as final qualification. A reduced rig or slower-than-real scored simulator is acceptable if explicitly versioned. Unresolved action semantics, unusable perception, unstable grasps or biased latency accounting require targeted follow-up before committing the affected contracts. Do not start the platform build on speculative assumptions.

### Delivery after feasibility

1. **M0 — Freeze contracts.** Pin assets, driver minimum, observation profile, scheduling protocol, scenario schema and metric fixtures. Gate: recorded examples round-trip with frame, unit, timing and capability tests.
2. **M1 — Observer and replay.** Gate: continuous full negotiated 30-second history under load, two viewers and export without command access or producer stalls; gaps identified.
3. **M2 — Unified twin and asynchronous execution.** Integrate selected scene, sensor adapter, drives, gripper and reset. Gate: held-out perception and dynamics pass, motion continues through inference, intermediate observations are available, and cancellation, supported replacement, slip, release and reset work.
4. **M3 — Reference pipeline and evaluation.** Run seeded large-object placement with cuRobo. Gate: four metrics pass success and failure fixtures; replay scheduling traces, repeat seeds and verify renderer slowdown alone does not inflate execution time.
5. **M4 — Queue and isolation.** Gate: bounded groups interleave with interactive jobs, wall expiry survives disconnects, fresh episodes cannot inherit policy state, observer survives worker failures, and recording fits quotas.
6. **M5 — Supervised physical parity.** Apply §7 gates with the selected adapter. Gate: approved identical policy digest executes without backend-specific perception or planning changes; review paired paths, latency and recovery. No hardware ranking yet.
7. **M6 — Physical scoring.** Gate: independent pose and contact measurement meet §9 criteria. Otherwise keep hardware trials explicitly unscored.
8. **M7 — Generalization and operations.** Add new shapes or constrained goals, then clutter, then chess. Validate one SDK and evaluator without task-specific backend branches. Add dashboard, retention enforcement, restart and soak tests before scaling workers.

## 11. Decisions to ratify before scored runs

- **Hardware profile:** freeze simultaneous stream modes only after the USB and timing qualification. Record degraded profiles separately; never compare them as equivalent.
- **Fidelity budget:** set per-camera spatial and timing tolerances from paired measurements and the smallest required manipulation tolerance. Lock them before comparing renderer candidates.
- **Benchmark protocol:** publish managed compute class, timing and event ordering, task suite, allowed contacts, severity rules, measurement tolerances, deadlines, conditional denominators and aggregation fixtures before submissions.
- **Operations:** ratify the proposed 30-minute interactive lease, group budgets, recording quotas, worker placement and isolation tests. Name the responsible robotics team and approve the simulation qualification suite, installation-specific restrictions, supervised dry-run procedure and requalification triggers before physical operation.
