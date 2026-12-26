# Sack counter

Counts sacks and bags crossing a line in loading-bay and conveyor video, and
checks the count against the dispatch note.

Warehouses that ship cement, fertiliser, grain, sugar or feed still count bags by
hand at the truck: a tally sheet, a clicker, or a loader shouting numbers. Short
loads and over-loads are found days later, when the customer complains or the
stock does not match. This project turns the camera that already watches the dock
into a counter that gives one number per truck, a time stamp for every bag, and a
clear "matched / 3 short / 2 over" against what the paperwork says.

![Counting a clip in the web app](docs/app-live.jpg)

## What it does

- **Counts each bag once.** Every detection is tracked (ByteTrack), and a bag is
  counted when its track crosses the line you draw, with hysteresis so a bag
  wobbling on the line is not counted twice.
- **Knows direction.** Bags loaded count *in*, bags pulled back off the truck count
  *out*, and the net is what left the dock.
- **Reconciles.** Give the number on the dispatch note and the report says
  matched, short or over, by how many.
- **Shift report.** Pace per 10 s or per minute, pauses longer than 20 s (loader
  breaks, belt stops), counts below 50 % confidence to check by hand, and the
  annotated video as evidence.
- **Live cameras.** Point it at an `rtsp://` stream; each count can be sent to
  your WMS or ERP as a signed webhook. If the camera or the network drops, the
  counter reconnects and carries on with the same count. The report lists when
  nobody was watching, and the dispatch check says it is not complete.
- **New sites without labelling from scratch.** Describe the bags in words
  ("white sack, jute bag") to use an open-vocabulary detector (YOLOE) on day one,
  then draft labels from your own footage and fine-tune a small model.

## Accuracy

On 12 generated conveyor clips the model never saw (114 sacks, speeds 4 to 13 px
per frame, belt tilt, lighting from 70 % to 125 %):

| Counting method, same detector | Clips counted exactly | Mean error per clip | Total counted |
| --- | --- | --- | --- |
| Track + line crossing (this version) | 12 / 12 | 0.0 | 114 |
| Centroid de-duplication (version 1) | 0 / 12 | 103.3 | 1354 |

Version 1 counted a detection whenever its centre was 25 px from every earlier
centre. A moving sack has a new centre every frame, so it was counted again and
again. The difference above is the counting logic alone.

The clips are rendered, so the true count is exact; they are not a substitute for
footage from your dock. The bundled `models/sack-demo.pt` (YOLO11n) is trained on
the same kind of rendered frames and is there so the project runs end to end. For
a real site, fine-tune on your own frames (below) and measure on a recorded shift
you have counted by hand: `python -m sackcount count shift.mp4 --expected 400`
exits with code 3 if the count does not match.

Run the benchmark yourself: `python -m sackcount bench` (about 3 minutes on a
laptop CPU). Results: [docs/bench.json](docs/bench.json).

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m sackcount serve            # web app at http://127.0.0.1:8000
```

In the app, choose a clip, drag across the first frame to place the line (the
arrow shows which way counts as *in*), optionally enter the dispatch-note count,
and start. "Run a generated clip" shows the whole flow without footage.

From the command line:

```bash
python -m sackcount count dock.mp4 --line 0.55,0.05,0.55,0.95 --expected 400
python -m sackcount count rtsp://user:pass@10.0.0.12/stream1 --line ... --webhook https://wms.example/hooks/bags
```

`--line` takes `x1,y1,x2,y2` as fractions of the frame (or pixels). Each run writes
`report.json`, `events.csv` and `annotated.mp4` to `--out` (default `runs/latest`).

## A new site

```bash
# 1. Draft labels from your own footage with the open-vocabulary model
python -m sackcount label bay1.mp4 bay2.mp4 --prompts "white sack,jute bag" --out dataset

# 2. Fix the drafts in CVAT or Label Studio (YOLO format), then fine-tune
python -m sackcount train --data dataset/data.yaml --epochs 50

# 3. Count with your weights
SACKCOUNT_WEIGHTS=runs/train/train/weights/best.pt python -m sackcount serve
```

Two to three hundred corrected frames from the actual camera angle usually do
more than any amount of generic data.

Camera placement matters more than the model: mount above or beside the belt or
dock door so bags cross the line one at a time, and draw the line where bags are
fully visible. For bags carried on shoulders, use `--anchor bottom` and place the
line on the floor.

## API

| Method | Path | |
| --- | --- | --- |
| POST | `/api/jobs` | multipart: `file` or `source` (rtsp://), `line`, `expected`, `prompts`, `conf`, `anchor`, `stride` |
| GET | `/api/jobs/{id}` | status, progress, live counts, recent events, report when done |
| GET | `/api/jobs/{id}/preview.jpg` | latest annotated frame |
| GET | `/api/jobs/{id}/files/{name}` | `report.json`, `events.csv`, `annotated.mp4` |
| POST | `/api/jobs/{id}/stop` | finish a camera job and write its report |
| POST | `/api/demo` | count a generated clip with a known number of sacks |

OpenAPI docs at `/docs`. Set `SACKCOUNT_API_KEY` to require an `X-API-Key` header
on writes.

### Webhooks

Set `SACKCOUNT_WEBHOOK_URL` (and `SACKCOUNT_WEBHOOK_SECRET`). Each count posts

```json
{"type": "count", "job": "a1b2c3", "counts": {"in": 41, "out": 1, "net": 40, "total": 42},
 "event": {"track_id": 57, "direction": "in", "frame": 1830, "time_s": 73.2, "conf": 0.91, "label": "sack"}}
```

and a `job.finished` event carries the report. `camera.lost` and `camera.back`
are sent when a live camera drops and returns. The `Sackcount-Signature` header
is `t=<unix time>,v1=<HMAC-SHA256 of "t.body">`; `sackcount.webhooks.verify`
checks it. Deliveries retry on 5xx, 429 and network errors.

## Configuration

| Variable | Default | |
| --- | --- | --- |
| `SACKCOUNT_WEIGHTS` | `models/sack-demo.pt` | detector weights |
| `SACKCOUNT_CONF` | `0.35` | detection confidence |
| `SACKCOUNT_RECONNECT_MAX_S` | `600` | how long to keep trying a camera that went away before writing the report |
| `SACKCOUNT_RUNS` | `runs` | where jobs write their files |
| `SACKCOUNT_MAX_UPLOAD_MB` | `500` | upload limit |
| `SACKCOUNT_API_KEY` | | require `X-API-Key` on writes |
| `SACKCOUNT_WEBHOOK_URL`, `SACKCOUNT_WEBHOOK_SECRET` | | signed count events |

## Docker

```bash
docker build -t sackcount .
docker run -p 8000:8000 -v $PWD/runs:/data sackcount
```

CPU only; a YOLO11n model processes about 20 to 25 frames a second at 960x540 on
four cores, which keeps up with a 15 fps camera.

## Layout

```
sackcount/
  geometry.py    count line, side of line, anchors
  counter.py     line-crossing counter with hysteresis, IoU tracker
  detectors.py   YOLO / YOLOE with ByteTrack
  pipeline.py    video or stream -> counts, annotated video, report
  api.py         HTTP API and job queue
  webhooks.py    signed delivery with retries
  autolabel.py   draft labels from your footage
  synth.py       rendered conveyor clips with exact ground truth
  bench.py       counting benchmark
web/             the web app (no build step)
tests/           counting logic, pipeline, API, webhooks
```

## Development

```bash
pip install -r requirements-dev.txt
pytest -q
ruff check . && ruff format --check .
```
