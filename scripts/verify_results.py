"""Compile and score a submission locally, with no LLM call: the check that the delivered proofs still hold.

For every theorem it compiles the proof on each --repo tree of its corpus (zero-shot axis), counts
heartbeats on the first tree, and scores it with rma.reduction.score against the official reference
length/heartbeats. Run from the package root:

  python scripts/verify_results.py --submission results/best_submission_9138.jsonl \
      --official results/official_scores_20261016T1646Z.json $(cat scripts/repos.args) --lake $LAKE
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rma.reduction.lean import LeanVerifier, proof_body
from rma.reduction.score import arena_tokens, parse_official, problem_score, run_score


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument('--benchmark', type=Path, default=Path('data/benchmark.jsonl'))
    p.add_argument('--submission', type=Path, required=True)
    p.add_argument('--official', type=Path,
                   help='Official results JSON: supplies reference length/heartbeats and the server numbers to compare. '
                        'Without it the reference length is the benchmark\'s proof_length, the reference heartbeats '
                        'are measured on the original proof, and versions without a local tree count as failed.')
    p.add_argument('--repo', action='append', default=[], metavar='CORPUS=PATH')
    p.add_argument('--lake', type=Path, required=True)
    p.add_argument('--elan-home', type=Path)
    p.add_argument('--olean-cache', type=Path)
    p.add_argument('--timeout', type=float, default=1800)
    p.add_argument('--ids', nargs='*', help='Only these 1-based benchmark positions (01..15) or names.')
    args = p.parse_args()

    entries = [json.loads(l) for l in args.benchmark.read_text().splitlines() if l.strip()]
    proofs = {r['name']: r['proof'] for r in map(json.loads, args.submission.read_text().splitlines()) if r}
    official = ({r['name']: parse_official(r) for r in json.loads(args.official.read_text())['rows']}
                if args.official else {})
    repos = {}
    for spec in args.repo:
        corpus, path = spec.split('=', 1)
        repos.setdefault(corpus, []).append(Path(path))
    verifier = LeanVerifier(repos, args.lake, args.elan_home, args.timeout, olean_cache_root=args.olean_cache)

    scores = {}
    for i, entry in enumerate(entries, 1):
        name = entry['name']
        if args.ids and f'{i:02}' not in args.ids and name not in args.ids:
            continue
        body = proof_body(entry['statement'], proofs[name])
        listed = {v for pair in entry.get('version_info', []) for v in pair}
        # Only trees on a toolchain this problem lists (a corpus's trees can cover more versions than one row).
        trees = [k for k, t in enumerate(repos.get(entry['source'], []))
                 if (t / 'lean-toolchain').read_text().strip().split(':')[-1] in listed]
        if not trees:
            print(f'{i:02} {name}: no --repo on a listed toolchain for corpus {entry["source"]}, skipped')
            continue
        ref = official.get(name)
        if ref is None:   # no server row: the reference is the benchmark's own proof, measured here
            original = verifier.verify(entry, proof_body(entry['statement'], entry['src']), measure=True,
                                       version=trees[0])
            ref = {'ref_length': int(entry['proof_length']), 'ref_heartbeats': original.heartbeats,
                   'zero_listed': len(listed), 'zero_passed': 0, 'server': False}
        first = verifier.verify(entry, body, measure=True, version=trees[0])
        passed = int(first.valid) + sum(verifier.verify(entry, body, measure=False, version=v).valid
                                        for v in trees[1:])
        # Versions without a local tree are counted at the server's own result for that row.
        unbuilt = ref['zero_listed'] - len(trees)
        passed_est = passed + max(0, min(unbuilt, ref['zero_passed'] - passed)) if unbuilt > 0 else passed
        tokens = arena_tokens(body)
        if first.valid:
            axes = problem_score(tokens=tokens, heartbeats=first.heartbeats, ref_tokens=ref['ref_length'],
                                 ref_heartbeats=ref['ref_heartbeats'], passed=passed_est, listed=ref['zero_listed'])
            scores[name] = axes.score
            local = f'L={tokens} H={first.heartbeats} zs={passed}/{len(trees)} local={axes.score:.2f}'
        else:
            local = f'FAILED on {first.toolchain}: {first.errors[:1]}'
        if ref.get('server') is False:
            versus = (f'reference L={ref["ref_length"]} H={ref["ref_heartbeats"]} '
                      f'(original proof; {max(0, unbuilt)} unbuilt version(s) counted as failed)')
        else:
            versus = (f'server L={ref["length"]} H={ref["heartbeats"]} zs={ref["zero_passed"]}/{ref["zero_listed"]} '
                      f'score={ref["score"]:.2f}')
        print(f'{i:02} {name[:60]:60} {local} | {versus}', flush=True)
    if not args.ids:
        server = (f' (server {sum(r["score"] for r in official.values()) / len(entries):.2f})' if official else '')
        print(f'local run score {run_score(scores, [e["name"] for e in entries]):.2f}{server}')
    return 0 if all(n in scores for n in proofs if not args.ids) else 1


if __name__ == '__main__':
    raise SystemExit(main())
