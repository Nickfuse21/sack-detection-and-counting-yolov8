"""Command line.

python -m sackcount count clip.mp4 --line 0.55,0.05,0.55,0.95 --expected 400
python -m sackcount count rtsp://cam/stream --line ... --webhook https://...
python -m sackcount serve
python -m sackcount synth --video demo.mp4 --sacks 12
python -m sackcount train --data dataset/data.yaml
python -m sackcount bench --weights models/sack-demo.pt
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from sackcount.settings import settings


def _line(text: str):
    from sackcount.geometry import CountLine

    x1, y1, x2, y2 = (float(v) for v in text.split(","))
    return CountLine((x1, y1), (x2, y2))


def cmd_count(a: argparse.Namespace) -> int:
    from sackcount.detectors import DetectorConfig, YoloTracker
    from sackcount.pipeline import CountingRun, RunConfig
    from sackcount.webhooks import WebhookSender

    det = DetectorConfig(
        weights=a.weights or ("yoloe-11s-seg.pt" if a.prompts else settings.weights),
        prompts=a.prompts.split(",") if a.prompts else [],
        conf=a.conf,
        device=a.device,
    )
    cfg = RunConfig(
        line=_line(a.line),
        expected=a.expected,
        anchor_mode=a.anchor,
        stride=a.stride,
        reconnect_max_s=a.reconnect_max,
    )
    run = CountingRun(a.source, YoloTracker(det), cfg, out_dir=Path(a.out))
    hook = WebhookSender(a.webhook, settings.webhook_secret) if a.webhook else None
    try:
        for p in run:
            for e in p.new_events:
                print(f"{e.time_s:8.1f}s  {e.direction:<3}  track {e.track_id:<5} net {p.counts['net']}", flush=True)
                if hook:
                    hook.send({"type": "count", "counts": p.counts, "event": e.to_dict()})
    except KeyboardInterrupt:
        print("stopped, writing report", file=sys.stderr)
    report = run.report()
    if hook:
        hook.close()
    summary = {
        k: report[k] for k in ("counts", "rate_per_min", "idle_gaps", "outages", "reconciliation") if k in report
    }
    print(json.dumps(summary, indent=2))
    print(f"report, events.csv and annotated.mp4 in {a.out}/", file=sys.stderr)
    if report["outages"]:
        print(f"the camera was away for {report['unwatched_s']} s, check those minutes by hand", file=sys.stderr)
    rec = report.get("reconciliation")
    return 0 if rec is None or rec["status"] == "matched" else 3


def cmd_serve(a: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run("sackcount.api:app", host=a.host, port=a.port)
    return 0


def cmd_synth(a: argparse.Namespace) -> int:
    from sackcount.synth import Scene, write_dataset, write_video

    if a.video:
        n = write_video(Path(a.video), Scene(n_sacks=a.sacks, speed=a.speed, seed=a.seed))
        print(f"{a.video}: {n} frames, {a.sacks} sacks")
    if a.dataset:
        print(write_dataset(Path(a.dataset), clips=a.clips))
    return 0


def cmd_train(a: argparse.Namespace) -> int:
    from ultralytics import YOLO

    model = YOLO(a.base)
    model.train(data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=a.device, project=a.project)
    print(f"best weights: {model.trainer.best}")
    return 0


def cmd_label(a: argparse.Namespace) -> int:
    from sackcount.autolabel import autolabel

    stats = autolabel(a.videos, Path(a.out), every=a.every, weights=a.weights, prompts=a.prompts.split(","))
    print(json.dumps(stats))
    print(f"review the drafts in {a.out}/ (CVAT, Label Studio)")
    print(f"then: python -m sackcount train --data {a.out}/data.yaml")
    return 0


def cmd_bench(a: argparse.Namespace) -> int:
    from sackcount.bench import main

    main(a.weights, a.clips, Path(a.out) if a.out else None)
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="sackcount", description="Count sacks crossing a line in video.")
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("count", help="count a clip or camera stream")
    c.add_argument("source", help="video file, rtsp:// URL, or camera index")
    c.add_argument("--line", default="0.5,0.05,0.5,0.95", help="x1,y1,x2,y2 as fractions or pixels")
    c.add_argument("--expected", type=int, help="bags on the dispatch note, to reconcile against")
    c.add_argument("--weights")
    c.add_argument("--prompts", help="open-vocabulary prompts, e.g. 'sack,bag' (uses YOLOE)")
    c.add_argument("--conf", type=float, default=settings.conf)
    c.add_argument("--anchor", choices=["center", "bottom"], default="center")
    c.add_argument("--stride", type=int, default=1)
    c.add_argument("--device")
    c.add_argument(
        "--reconnect-max",
        type=float,
        default=settings.reconnect_max_s,
        help="seconds to keep trying a camera that went away",
    )
    c.add_argument("--webhook", help="POST each count here (signed with SACKCOUNT_WEBHOOK_SECRET)")
    c.add_argument("--out", default="runs/latest")
    c.set_defaults(fn=cmd_count)

    s = sub.add_parser("serve", help="web app and API")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.set_defaults(fn=cmd_serve)

    g = sub.add_parser("synth", help="generate a test clip or a training set")
    g.add_argument("--video")
    g.add_argument("--dataset")
    g.add_argument("--sacks", type=int, default=12)
    g.add_argument("--speed", type=float, default=8.0)
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--clips", type=int, default=30)
    g.set_defaults(fn=cmd_synth)

    t = sub.add_parser("train", help="fine-tune a detector on your own labelled frames")
    t.add_argument("--data", required=True, help="YOLO data.yaml")
    t.add_argument("--base", default="yolo11n.pt")
    t.add_argument("--epochs", type=int, default=50)
    t.add_argument("--imgsz", type=int, default=640)
    t.add_argument("--batch", type=int, default=16)
    t.add_argument("--device")
    t.add_argument("--project", default="runs/train")
    t.set_defaults(fn=cmd_train)

    lab = sub.add_parser("label", help="draft YOLO labels from your own footage for review")
    lab.add_argument("videos", nargs="+")
    lab.add_argument("--out", default="dataset")
    lab.add_argument("--every", type=int, default=15, help="keep one frame in this many")
    lab.add_argument("--weights", default="yoloe-11s-seg.pt")
    lab.add_argument("--prompts", default="sack,bag")
    lab.set_defaults(fn=cmd_label)

    b = sub.add_parser("bench", help="counting accuracy on generated clips")
    b.add_argument("--weights", default=settings.weights)
    b.add_argument("--clips", type=int, default=12)
    b.add_argument("--out")
    b.set_defaults(fn=cmd_bench)

    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
