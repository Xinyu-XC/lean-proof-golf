#!/usr/bin/env python3
"""The submission JSONL from a finished scheme run, with no model call.

Per problem it takes the scheme's proof (OUT/final.jsonl) when the scheme's re-check scored it (OUT/results.jsonl: it
compiled on the newest listed version) at least as high as the start, else the start proof (base.jsonl's score); a
proof that changes the benchmark statement or hits the upload filter is never taken. Rows follow the benchmark's order.

  python scripts/make_submission.py [--run work/golf] [--out work/submission.jsonl]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scheme1_alternate import WORK, read_rows
from upload_filter import forbidden


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument('--benchmark', type=Path, default=WORK / 'data/benchmark.jsonl')
    p.add_argument('--start', type=Path, default=WORK / 'start.jsonl')
    p.add_argument('--base', type=Path, default=WORK / 'base.jsonl')
    p.add_argument('--run', type=Path, default=WORK / 'golf', help='The scheme\'s --out.')
    p.add_argument('--out', type=Path, default=WORK / 'submission.jsonl')
    args = p.parse_args()
    bench = read_rows(args.benchmark)
    start = {r['name']: r['proof'] for r in read_rows(args.start)}
    final = {r['name']: r['proof'] for r in read_rows(args.run / 'final.jsonl')}
    scored = {r['name']: r for r in read_rows(args.run / 'results.jsonl')}
    base = {r['name']: r['score'] for r in read_rows(args.base)}
    ok = lambda e, proof: proof is not None and proof.startswith(e['statement']) and not forbidden(proof)
    rows, kept, total = [], [], 0.0
    for e in bench:
        name, r = e['name'], scored.get(e['name']) or {}
        better = r.get('score') is not None and not r.get('refused') and r['score'] >= base.get(name, 0)
        proof = final.get(name) if better and ok(e, final.get(name)) else start.get(name)
        if not ok(e, proof):
            raise SystemExit(f'{name}: neither the scheme\'s nor the start proof passes the statement and upload checks')
        if proof != final.get(name):
            kept.append(name)
        total += r['score'] if proof == final.get(name) and better else base.get(name, 0)
        rows.append({'name': name, 'proof': proof})
    with open(args.out, 'w') as f:
        f.writelines(json.dumps(row, ensure_ascii=False) + '\n' for row in rows)
    print(f'{args.out}: {len(rows)} rows, local mean {total / len(rows):.2f}; {len(kept)} keep their start proof: {kept}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
