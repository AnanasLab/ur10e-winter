# Winter submission queue

This is the small hackathon submission service. It accepts validated student ZIP files, places them in a FIFO queue, and runs their Isaac simulation judges. The service is intentionally single-host and supports at most two simulation jobs at a time.

The queue never opens the physical observer and never grants a submission robot control.

## Start the service

Run from the Winter directory on `robot`.

```bash
cd /home/robot/sorbonne-sim/winter-work
./run -m service.queue inbox results \
  --workers 2 \
  --seeds 0 1 2 \
  --limit 420
```

Options are:

- `--workers` sets the concurrent simulation limit. The allowed range is 1–2.
- `--seeds` sets the required Isaac seeds for every submission.
- `--limit` sets the model-time limit per episode in seconds.
- `--database PATH` changes the SQLite queue location. By default it is `results/queue.sqlite3`.
- `inbox` stores validated ZIP archives.
- `results` stores per-submission judge output.

The command prints a private upload URL such as:

```text
http://127.0.0.1:8765/<private-token>/
```

Keep this URL private. The server binds to loopback only.

## Submit a project

A project must be packed with `service.projects` so that it contains a valid `winter.json` manifest and the pinned dependency lock.

```bash
cd /home/robot/sorbonne-sim/winter-work
./run -m service.projects /path/to/student-project /tmp/student.zip \
  --team TeamA \
  --task ornaments \
  --entry main.py:run \
  --mode async \
  --cameras wrist shoulder_down left right
```

Upload the archive to the printed queue URL.

```bash
curl --fail-with-body \
  -H 'Content-Type: application/zip' \
  --data-binary @/tmp/student.zip \
  'http://127.0.0.1:8765/<private-token>/'
```

A successful response contains a `job_id` and begins in the `queued` state.

```json
{
  "job_id": "...",
  "status": "queued",
  "sha256": "...",
  "team": "TeamA",
  "task": "ornaments"
}
```

Submitting the same archive again returns the existing job instead of creating a second run.

## Check status

List recent jobs:

```bash
curl --fail-with-body \
  'http://127.0.0.1:8765/<private-token>/jobs'
```

Read one job:

```bash
curl --fail-with-body \
  'http://127.0.0.1:8765/<private-token>/jobs/<job_id>'
```

The normal lifecycle is:

```text
queued → running → succeeded
queued → running → failed
queued → running → canceled
```

Each running job has a lease, worker ID, deadline, heartbeat, and attempt number. A service restart records an event and returns an unfinished lease to `queued`. Completed jobs remain terminal and are not rerun automatically.

Cancel a queued or running job:

```bash
curl --fail-with-body -X POST   'http://127.0.0.1:8765/<private-token>/jobs/<job_id>/cancel'
```

Queued jobs become `canceled` immediately. Running default judges are terminated and their result becomes `canceled`. Cancellation is cooperative for custom in-process test judges. Inspect lifecycle records with:

```bash
curl --fail-with-body   'http://127.0.0.1:8765/<private-token>/jobs/<job_id>/events'
```

## Results

Each archive is stored as:

```text
inbox/<sha256>.zip
```

The judge writes results under:

```text
results/<sha256>/
├── project/
├── 0/result.json
├── 1/result.json
├── 2/result.json
└── summary.json
```

The number of episode directories follows `--seeds`. `summary.json` records the team, task, archive digest, episode status, score, and stopping information.

Simulation output is an admission result. It is not a physical leaderboard result.

## Failure handling

- Invalid ZIP or manifest returns HTTP `422`.
- Unsupported content type returns HTTP `415`.
- An upload larger than 128 MiB returns HTTP `413`.
- A simultaneous upload returns HTTP `503`.
- A malformed or unavailable job ID returns HTTP `404`.
- A policy startup error or policy exception marks the job `failed`.
- The queue deadline is enforced from the lease start. The default judge is terminated when it exceeds the deadline.

The queue does not retry failed jobs automatically. Submit the same archive again only after fixing the project. A changed archive receives a new SHA-256 and therefore a new job.

## Physical test admission

A successful queue result does not start a physical run. The organizer must separately review the simulation output, reserve the robot, perform the physical preflight, and authorize a supervised test window.
