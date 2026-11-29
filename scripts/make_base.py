#!/usr/bin/env python3
"""Score the start proofs with no model call: each compiled on every listed version, heartbeats counted on the newest
listed one (as the Arena counts them), against the benchmark's reference proof measured the same way.

Writes WORK/base.jsonl (the schemes' --base: name, category, ref_L, ref_H, L, H, zs, score per problem) and
WORK/data/reference_heartbeats.json (the reference proofs' heartbeats, for the category search and the heartbeat
profiles). The logs are WORK/verify_start_<k>.log.

  python scripts/make_base.py [--start work/start.jsonl] [--shards 6] [--cores 16-127]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scheme1_alternate import CODE, WORK, read_rows
from golf_mix import newest_first

LINE = re.compile(r'^(\d\d) .*?L=(\d+) H=(\d+) zs=(\d+)/(\d+) local=([\d.-]+) \| reference L=(\d+) H=(\d+)')


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument('--benchmark', type=Path, default=WORK / 'data/benchmark.jsonl')
    p.add_argument('--start', type=Path, default=WORK / 'start.jsonl')
    p.add_argument('--shards', type=int, default=6, help='verify_results.py processes at once.')
    p.add_argument('--cores', default='16-127')
    args = p.parse_args()
    bench = read_rows(args.benchmark)
    repos = newest_first((WORK / 'repos.args').read_text().split())      # the first listed tree = the newest listed
    lean = repos + ['--lake', os.environ['LAKE'], '--elan-home', os.environ['ELAN_HOME'], '--olean-cache', os.environ['OLEAN_CACHE']]

    def shard(k: int):
        ids = [f'{i:02}' for i in range(1, len(bench) + 1) if i % args.shards == k]
        with open(WORK / f'verify_start_{k}.log', 'w') as log:
            subprocess.run(['taskset', '-c', args.cores, 'nice', '-n', '10', sys.executable, 'scripts/verify_results.py',
                            '--benchmark', str(args.benchmark), '--submission', str(args.start), *lean, '--timeout', '1800',
                            '--ids', *ids], cwd=CODE, stdout=log, stderr=subprocess.STDOUT)
    with ThreadPoolExecutor(args.shards) as pool:
        list(pool.map(shard, range(args.shards)))
    got = {int(m[1]): m for k in range(args.shards) for text in open(WORK / f'verify_start_{k}.log') if (m := LINE.match(text))}
    rows = [{'name': e['name'], 'category': e['source'], 'ref_L': int(got[i][7]), 'ref_H': int(got[i][8]), 'L': int(got[i][2]),
             'H': int(got[i][3]), 'zs': f'{got[i][4]}/{got[i][5]}', 'score': float(got[i][6])}
            for i, e in enumerate(bench, 1) if i in got]
    with open(WORK / 'base.jsonl', 'w') as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + '\n' for r in rows)
    (WORK / 'data/reference_heartbeats.json').write_text(json.dumps({r['name']: r['ref_H'] for r in rows}, indent=1))
    missing = [e['name'] for i, e in enumerate(bench, 1) if i not in got]
    partial = [r['name'] for r in rows if r['zs'].split('/')[0] != r['zs'].split('/')[1]]
    print(f'{len(rows)} of {len(bench)} problems scored, mean {sum(r["score"] for r in rows) / max(len(rows), 1):.2f}; '
          f'not scored: {missing}; not on every listed version: {partial}')
    return 1 if missing else 0


if __name__ == '__main__':
    raise SystemExit(main())
