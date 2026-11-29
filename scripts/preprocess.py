#!/usr/bin/env python3
"""Preprocess the benchmark's original proofs with no model call, so the model's budget goes to what a script cannot do.

Two stages per proof; a change is kept only if Lean accepts it on every listed version where the original compiles:
  clean   drop comments and blank lines. Neither counts as a token, but the model reads them on every call.
  search  category_search's edits (drop lines, lemmas and types; close blocks with one tactic), block moves last.

The search stops on a compile count, never on the clock, so a rerun tries the same candidates whatever the machine's
load. The counts in COMPILES give each problem about 4 core-hours at the category's median compile time. The score is
always against the original proof, so the Arena's axes do not move when the start does. Spends CPU only.

  python scripts/preprocess.py --benchmark B --out DIR $(cat repos.args) --lake L --elan-home E --olean-cache C \\
      [--categories cslib leanpool] [--names N ...] [--compiles 100] [--jobs 16] [--parallel 3] [--drop block] [--tag rest29]
      [--start PROOFS] [--compile-scale 0.5]

Output: DIR/start.jsonl (one row per benchmark problem, the shape of --baseline), DIR/report.jsonl (per problem),
DIR/<name>.jsonl (every compile, resumable), DIR/<name>.best (the kept body). With --tag T the first two are
start_T.jsonl and report_T.jsonl, so several runs can share DIR as long as each problem is in one of them.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from category_search import PACKS as SEARCH_PACKS, Pack, Search, schedule
from rma.reduction.lean import LeanVerifier, proof_body, strip_comments
from rma.reduction.score import arena_tokens

# The categories category_search has no pack for, from their originals' tactics per 1000 tokens:
#   arklib       have 22, simp 8, exact 6
#   strata       have 19, simp 17, rw 14, exact 12, cases 8
#   putnambench  have 27, <;> 10, linarith 8, rw 5, exact 5
PACKS = dict(SEARCH_PACKS, **{
    'arklib': Pack(hammers=('simp', 'simp_all', 'grind', 'omega', 'ring', 'norm_num', 'rfl', 'simp [*]', 'aesop', 'assumption'),
                   closers=('simp', 'simp_all', 'grind', 'omega'),
                   terms=('_', '‹_›', 'rfl', '(by simp)', '(by grind)', '(by omega)'), token_spans=False, drop_types=True),
    'strata': Pack(hammers=('simp_all', 'simp', 'grind', 'omega', 'simp [*]', 'aesop', 'rfl', 'assumption', 'contradiction', 'trivial'),
                   closers=('simp_all', 'simp', 'grind', 'omega', 'simp [*]'),
                   terms=('_', '‹_›', 'rfl', '(by simp_all)', '(by grind)', '(by omega)'), token_spans=False, drop_types=True),
    'putnambench': Pack(hammers=('nlinarith', 'linarith', 'norm_num', 'ring', 'simp', 'omega', 'positivity', 'field_simp', 'decide', 'grind'),
                        closers=('linarith', 'nlinarith', 'norm_num', 'simp', 'omega'),
                        terms=('_', '‹_›', 'rfl', '(by norm_num)', '(by linarith)', '(by positivity)'), token_spans=False, drop_types=True),
})
# 14400 core-seconds / median compile seconds on the originals (strata 5, cslib 6, leanpool 13, arklib 42, putnambench 48, physlib 67).
COMPILES = {'strata': 2880, 'cslib': 2400, 'leanpool': 1100, 'arklib': 340, 'putnambench': 300, 'physlib': 215}
MIN_GAIN = 0.01     # heartbeats differ by a few between identical compiles; a smaller gain could be that noise
MIN_BATCH = 32
# Of 1719 improving candidates in the earlier searches none passed 1.2 x the start's H, so 2 x loses none of them.
HEARTBEAT_FLOOR = 20000
LAST = ('block',)   # 61% of the category search's compiles gave 15 of its 611 improvements (paper/search_moves.jsonl)


def clean(body: str) -> str:
    """The body without comments, trailing spaces and blank lines; a body holding a string literal stays as it is."""
    try:
        text = strip_comments(body)
    except ValueError:
        return body
    return '\n'.join(line.rstrip() for line in text.split('\n') if line.strip())


class Preprocess(Search):
    def preprocess(self, body: str, pack: Pack, compiles: int, drop=(), heartbeat_factor=0) -> dict:
        start = self.compile(body, 'start')
        if not start['valid']:
            return {'status': 'start does not compile', 'error': start.get('error')}
        if heartbeat_factor:    # a candidate past this cannot win; stopping it depends on Lean's count, not on the clock
            self.max_heartbeats = max(HEARTBEAT_FLOOR, int(heartbeat_factor * start['H']))
        best, score = body, start['score']
        if self.best_file.exists():     # resume: compiled candidates are skipped, so only the kept body can reach them
            best = self.best_file.read_text()
            score = self.compile(best, 'resume')['score']
        else:
            text = clean(body)
            r = self.compile(text, 'clean')
            if r['valid'] and r['score'] >= score - MIN_GAIN and self.holds_everywhere(text):
                best, score = text, r['score']
                self.best_file.write_text(best)
        while (left := compiles - len(self.seen)) > 0:
            queue = [c for c in schedule(best, pack, self.seen, last=LAST) if c[1].label.split('=')[0] not in drop]
            batch = queue[:min(left, max(left // 2, MIN_BATCH))]
            if not batch:
                break
            with ThreadPoolExecutor(self.jobs) as pool:
                done = list(pool.map(lambda c: (self.compile(c[0], c[1].label), c[1]), batch))
            wins = sorted(((r, e) for r, e in done if r['valid'] and r['score'] > score + MIN_GAIN), key=lambda x: -x[0]['score'])
            print(f'  {self.entry["name"][-40:]}: {len(batch)} of {len(queue)} queued, {sum(r["valid"] for r, _ in done)} valid, '
                  f'{len(wins)} better, {len(self.seen)}/{compiles} compiles', flush=True)
            got = self.merged(best, wins, score)
            if got:
                best, r, _ = got
                score = r['score']
                self.best_file.write_text(best)
            elif len(batch) == len(queue):
                break
        final = self.seen[best]
        return {'status': 'ok', 'L0': start['L'], 'H0': start['H'], 'score0': start['score'], 'L': final['L'], 'H': final['H'],
                'score': score, 'compiles': len(self.seen), 'heartbeat_limit': self.max_heartbeats,
                'timed_out': sum(bool(r.get('timed_out')) for r in self.seen.values())}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument('--benchmark', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--categories', nargs='*', choices=sorted(PACKS), help='Only these; the other rows keep the original proof.')
    p.add_argument('--names', nargs='*', help='Only theorems whose name ends with one of these.')
    p.add_argument('--compiles', type=int, help='Compiles per problem, in place of the COMPILES table.')
    p.add_argument('--jobs', type=int, default=16, help='Lean processes per problem.')
    p.add_argument('--parallel', type=int, default=3, help='Problems at once.')
    p.add_argument('--timeout', type=float, default=600, help='Per-compile limit in seconds, fixed so that it does not follow the load.')
    p.add_argument('--start', type=Path, help='Start from these proofs (name, proof rows) instead of the originals; the score stays against the originals.')
    p.add_argument('--compile-scale', type=float, default=1, help='Share of the COMPILES table each problem may use.')
    p.add_argument('--heartbeat-factor', type=float, default=0, help='Stop a candidate past this many times the start\'s H; 0 = no limit.')
    p.add_argument('--drop', nargs='*', default=[], help='Move labels to leave out, such as block.')
    p.add_argument('--tag', default='', help='Name this run\'s summary files, for a folder shared with other runs.')
    p.add_argument('--repo', action='append', default=[], metavar='CORPUS=PATH')
    p.add_argument('--lake', type=Path, required=True)
    p.add_argument('--elan-home', type=Path)
    p.add_argument('--olean-cache', type=Path)
    args = p.parse_args()

    entries = [json.loads(line) for line in open(args.benchmark) if line.strip()]
    repos = {}
    for spec in args.repo:
        corpus, path = spec.split('=', 1)
        repos.setdefault(corpus, []).append(Path(path))
    verifier = LeanVerifier(repos, args.lake, args.elan_home, args.timeout, olean_cache_root=args.olean_cache)
    args.out.mkdir(parents=True, exist_ok=True)
    starts = {json.loads(line)['name']: json.loads(line)['proof'] for line in open(args.start) if line.strip()} if args.start else {}

    def wanted(entry):
        return ((not args.categories or entry['source'] in args.categories)
                and (not args.names or any(entry['name'].endswith(n) for n in args.names)))

    def one(entry):
        began = time.time()
        body = proof_body(entry['statement'], entry['src']).strip('\n')
        listed = {v for pair in entry.get('version_info', []) for v in pair}
        trees = [k for k, t in enumerate(repos.get(entry['source'], []))
                 if (t / 'lean-toolchain').read_text().strip().split(':')[-1] in listed]
        row = {'name': entry['name'], 'category': entry['source']}
        if not trees:
            return row | {'status': 'no local tree on a listed toolchain'}
        reference = verifier.verify(entry, body, measure=True, version=trees[0], timeout=args.timeout)
        if not reference.valid or not reference.heartbeats:
            return row | {'status': 'original does not compile on the measured tree'}
        # A version the original itself fails on cannot gate an edit of it.
        kept = trees[:1] + [t for t in trees[1:] if verifier.verify(entry, body, measure=False, version=t, timeout=args.timeout).valid]
        search = Preprocess(entry, reference.heartbeats, verifier, kept, args.out, args.jobs, args.timeout)
        first = proof_body(entry['statement'], starts[entry['name']]).strip('\n') if entry['name'] in starts else body
        row |= search.preprocess(first, PACKS[entry['source']], args.compiles or int(COMPILES[entry['source']] * args.compile_scale), tuple(args.drop), args.heartbeat_factor)
        row |= {'trees': len(trees), 'trees_kept': len(kept), 'ref_H': reference.heartbeats, 'seconds': round(time.time() - began)}
        print(f'{entry["name"][-40:]}: {json.dumps(row, ensure_ascii=False)}', flush=True)
        return row

    with ThreadPoolExecutor(args.parallel) as pool:
        rows = list(pool.map(one, [e for e in entries if wanted(e)]))
    suffix = f'_{args.tag}' if args.tag else ''
    with open(args.out / f'report{suffix}.jsonl', 'w') as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + '\n' for r in rows)

    # One row per benchmark problem, the original where nothing was kept; the separator stays the original's.
    with open(args.out / f'start{suffix}.jsonl', 'w') as f:
        for entry in entries:
            best = args.out / (re.sub(r'[^\w.-]', '_', entry['name'])[-90:] + '.best')
            proof = starts.get(entry['name'], entry['src'])
            if best.exists():
                sep = re.match(r'\s*:=\s*', entry['src'][len(entry['statement']):])[0]
                proof = entry['statement'] + sep + best.read_text().strip() + '\n'
            f.write(json.dumps({'name': entry['name'], 'proof': proof}, ensure_ascii=False) + '\n')
    done = [r for r in rows if r.get('status') == 'ok']
    print(f'PREPROCESS DONE: {len(done)} of {len(rows)} ok; tokens {sum(r["L0"] for r in done)} -> {sum(r["L"] for r in done)}; '
          f'mean score {sum(r["score0"] for r in done) / max(len(done), 1):.2f} -> {sum(r["score"] for r in done) / max(len(done), 1):.2f}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
