#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""A stand-in for our OpenVINO worker, for digup-runtime's protocol tests.

It speaks the same JSON-lines protocol as D:/eg2-win-kit/digup-openvino/digup_worker.py but
needs only the standard library: fixed vectors per input, no model, no OpenVINO, no network.
The Rust adapter is exercised end to end (real pipes, real ready line, real id matching); only
the vector values are fake, which is all the adapter's checks care about.

Switches beyond the worker's own CLI (--model-dir/--device/--text-only):
  --fail-ready    answer {"ready":false,...} and exit 1
  --fail-text     refuse every text request with a long error (the 300-cap test)
  --bad-dim       answer dim 512 in replies (the ready line still says 768)
  --bad-count     answer count = inputs + 1
  --request-log F append each request line to F (proves empty inputs send nothing)
"""
import argparse
import base64
import json
import struct
import sys

DIM = 768
BASE = {"text": 1.0, "image": 100.0, "audio": 200.0}


def emit(obj):
    sys.stdout.write(json.dumps(obj, separators=(",", ":")) + "\n")
    sys.stdout.flush()


def encode(rows):
    flat = []
    for row in rows:
        flat.extend(row)
    return base64.b64encode(struct.pack("<%df" % len(flat), *flat)).decode("ascii")


def main():
    parser = argparse.ArgumentParser()
    # The real worker's arguments (the adapter always passes them).
    parser.add_argument("--model", default=None)
    parser.add_argument("--model-dir", default=None)
    parser.add_argument("--device", default="CPU")
    parser.add_argument("--text-only", action="store_true")
    # Test switches.
    parser.add_argument("--fail-ready", action="store_true")
    parser.add_argument("--fail-text", action="store_true")
    parser.add_argument("--bad-dim", action="store_true")
    parser.add_argument("--bad-count", action="store_true")
    parser.add_argument("--request-log", default=None)
    args = parser.parse_args()

    if args.fail_ready:
        emit({"ready": False, "error": "the fake worker could not load its model"})
        return 1

    info = {
        "model": "embeddinggemma-2-openvino-int8",
        "revision": "int8-ir-stable-v1",
        "runtime": "openvino-fake",
        # The real ready line carries this extra field; the adapter must ignore it.
        "device_actual": args.device,
        "dtype": "int8",
        "dim": DIM,
        "text_only": args.text_only,
        "load_seconds": 0.01,
    }
    emit({"ready": True, "info": info})

    for raw in sys.stdin.buffer:
        line = raw.decode("utf-8", "replace").strip()
        if not line:
            continue
        try:
            request = json.loads(line)
        except ValueError:
            continue
        if args.request_log:
            with open(args.request_log, "a", encoding="utf-8") as handle:
                handle.write(line + "\n")
        rid = request.get("id")
        op = request.get("op")
        if op == "quit":
            emit({"id": rid, "ok": True})
            break
        if op == "info":
            emit({"id": rid, "ok": True, "info": info})
            continue
        inputs = request.get("inputs") or []
        if op == "text" and args.fail_text:
            # 20 times a 34-character sentence: long enough that an uncapped relay would show it.
            emit({"id": rid, "ok": False,
                  "error": "TypeError: " + ("the fake worker refuses text input. " * 20)})
            continue
        if op not in ("text", "image", "audio"):
            emit({"id": rid, "ok": False, "error": "unknown op %r" % (op,)})
            continue
        vectors = []
        errors = []
        for index, item in enumerate(inputs):
            if isinstance(item, str) and "bad" in item:
                vectors.append([0.0] * DIM)
                errors.append(("can't read %s" % item)[:300])
            else:
                vectors.append([BASE[op] + index] * DIM)
                errors.append(None)
        reply = {
            "id": rid,
            "ok": True,
            "dim": 512 if args.bad_dim else DIM,
            "count": len(inputs) + 1 if args.bad_count else len(inputs),
            "vectors": encode(vectors),
            "errors": errors,
        }
        emit(reply)
    return 0


if __name__ == "__main__":
    sys.exit(main())
