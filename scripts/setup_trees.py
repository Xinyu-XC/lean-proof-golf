#!/usr/bin/env python3
"""Build every Lean tree the benchmark lists, at the pinned commits, and write WORK/repos.args. No model call.

For each (corpus, toolchain) pair in the benchmark's version_info: clone the corpus repository, check out the listed
commit, fetch Mathlib's prebuilt oleans (`lake exe cache get`) and build the modules of the problems listed on that
version. PutnamBench problems are compiled as header + statement, so their trees only provide Mathlib: one checkout of
PutnamBench (PUTNAMBENCH_COMMIT) per toolchain, with lean-toolchain and the Mathlib tag set to that version; the
resolved Mathlib revision must equal the commit version_info lists. Needs git and elan on PATH; takes hours and about
100 GB. A tree that already exists at its commit is only built further.

  python scripts/setup_trees.py --benchmark work/data/benchmark.jsonl --dest lean_sources [--workers 4]
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PUTNAMBENCH_URL = 'https://github.com/trishullab/PutnamBench'
PUTNAMBENCH_COMMIT = 'b9e18f601faeb68e52726a41a275ca65ada978af'
WORK = Path(__file__).resolve().parents[1] / 'work'


def run(cmd: list[str], log, cwd=None) -> int:
    log.write('$ ' + ' '.join(cmd) + '\n'); log.flush()
    return subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=cwd)


def plan(rows: list[dict]) -> dict:
    """{tree name: {source, url, commit, version, modules}}, one tree per (corpus, toolchain)."""
    trees = defaultdict(lambda: {'modules': set()})
    for r in rows:
        for pair in r['version_info']:
            for version, commit in pair.items():
                t = trees[f"{r['source']}_{version}"]
                t.update(source=r['source'], url=r['url'] or PUTNAMBENCH_URL, commit=commit, version=version)
                if r['source'] != 'putnambench':
                    t['modules'].add(r['file_path'].removesuffix('.lean').replace('/', '.'))
    return {k: dict(v, modules=sorted(v['modules'])) for k, v in sorted(trees.items())}


def build(dest: Path, logs: Path, name: str, t: dict) -> tuple[str, str]:
    tree = dest / name
    with open(logs / f'tree_{name}.log', 'a') as log:
        if not (tree / '.git').exists() and run(['git', 'clone', '--filter=blob:none', t['url'], str(tree)], log):
            return name, 'clone failed'
        if t['source'] == 'putnambench':
            lean4 = tree / 'lean4'
            if run(['git', '-C', str(tree), 'checkout', '-q', PUTNAMBENCH_COMMIT], log):
                return name, 'checkout failed'
            (lean4 / 'lean-toolchain').write_text(f"leanprover/lean4:{t['version']}\n")
            lakefile = lean4 / 'lakefile.lean'
            lakefile.write_text(re.sub(r'(mathlib4" @ ")[^"]+', r'\g<1>' + t['version'], lakefile.read_text()))
            if run(['lake', 'update', 'mathlib'], log, cwd=lean4):
                return name, 'lake update failed'
            rev = next(p['rev'] for p in json.loads((lean4 / 'lake-manifest.json').read_text())['packages'] if p['name'] == 'mathlib')
            if rev != t['commit']:
                return name, f'Mathlib resolved to {rev}, version_info lists {t["commit"]}'
            return name, 'ok' if not run(['lake', 'exe', 'cache', 'get'], log, cwd=lean4) else 'cache get failed'
        if run(['git', '-C', str(tree), 'checkout', '-q', t['commit']], log):
            return name, 'checkout failed'
        manifest = tree / 'lake-manifest.json'
        if manifest.exists() and 'mathlib' in manifest.read_text():
            run(['lake', 'exe', 'cache', 'get'], log, cwd=tree)
        failed = [m for m in t['modules'] if run(['nice', '-n', '10', 'lake', 'build', m], log, cwd=tree)]
        return name, 'ok' if not failed else 'FAILED ' + ' '.join(failed)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument('--benchmark', type=Path, default=WORK / 'data/benchmark.jsonl')
    p.add_argument('--dest', type=Path, required=True, help='Where the trees go (about 100 GB).')
    p.add_argument('--repos-args', type=Path, default=WORK / 'repos.args', help='Written: one --repo corpus=path per tree.')
    p.add_argument('--workers', type=int, default=4, help='Trees built at once.')
    args = p.parse_args()
    rows = [json.loads(line) for line in open(args.benchmark) if line.strip()]
    trees = plan(rows)
    dest = args.dest.resolve(); logs = dest / 'logs'
    logs.mkdir(parents=True, exist_ok=True)
    (dest / 'trees.json').write_text(json.dumps(trees, indent=1))
    with ThreadPoolExecutor(args.workers) as pool:
        status = dict(pool.map(lambda kv: build(dest, logs, *kv), trees.items()))
    for name, s in status.items():
        print(f'{name:32} {trees[name]["commit"][:12]} {s}', flush=True)
    words = [w for name, t in trees.items() if status[name] == 'ok'
             for w in ('--repo', f"{t['source']}={dest / name / ('lean4' if t['source'] == 'putnambench' else '')}".rstrip('/'))]
    args.repos_args.parent.mkdir(parents=True, exist_ok=True)
    args.repos_args.write_text(' '.join(words) + '\n')
    bad = [n for n, s in status.items() if s != 'ok']
    print(f'{len(trees) - len(bad)} of {len(trees)} trees ready; {args.repos_args} written' + (f'; FAILED: {bad}' if bad else ''))
    return 1 if bad else 0


if __name__ == '__main__':
    raise SystemExit(main())
