#!/usr/bin/env python3
"""Scheme 1, alternate: model, search, model, from the start proofs (--start: the LLM-free preprocessing's output).

The model spends up to US$1.50 per problem, the LLM-free search (7 move kinds, block left out) removes what it left, and
the model spends the rest. The second model stage's cap is the total minus the most any problem spent in the first, so no
problem passes the total (US$3). Scores stay against the benchmark's reference proofs. A start proof of 2000 or more
arena tokens is golfed at medium effort, the others at high (LONG_PROOF).

This file also holds what the other schemes share: running a stage, handing its proofs on, re-checking, and the summary
row. Our method (golf_mix.py) runs it as one of its per-category recipes.

  source env.sh
  python scripts/scheme1_alternate.py            # prints the plan and the most it can spend; runs nothing
  python scripts/scheme1_alternate.py --execute  # runs it; spends OpenRouter money in stages 1 and 3

A finished stage is skipped on a rerun. A failed stage stops the run before the next stage can spend anything.

Output, under --out: stage_<k>/ (each stage's own run), final.jsonl, verify_<k>.log, results.jsonl (per problem),
row.json (the summary row).
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
# A run's inputs and outputs (README.md): repos.args, data/benchmark.jsonl, data/reference_heartbeats.json, the
# preprocessed start.jsonl, its scores base.jsonl, and the scheme's output folder.
WORK = Path(os.environ.get('LRA_WORK') or CODE / 'work').resolve()
sys.path.insert(0, str(CODE))

MODEL = 'openrouter:anthropic/claude-opus-5.5'
read_rows = lambda path: [json.loads(line) for line in open(path) if line.strip()]


class AlternateScheme:
    STAGES = ((1, 'model'), (2, 'search'), (3, 'model'))
    MODEL_STAGES, SEARCH_STAGES = (1, 3), (2,)
    # Model stages golf a start proof of this many arena tokens or more at this effort (the rest at high): at high, replies
    # cut at max_tokens were 1.1% of calls under 2000 tokens, 3.9% at 2000-3000, 10.3% at 3000-4000, 29.6% from 4000.
    LONG_PROOF = (2000, 'medium')
    EXTRA_MODEL_ARGS = ()                # further golf options a scheme adds to its model stages

    def __init__(self, args):
        self.args = args
        self.out = args.out
        self.entries = read_rows(args.benchmark)
        self.names = [e['name'] for e in self.entries]
        self.repos = (WORK / 'repos.args').read_text().split()

    # ------------------------------------------------------------------ stages
    def stage_dir(self, k: int) -> Path:
        return self.out / f'stage_{k}'

    def stage_output(self, k: int) -> Path:
        """The proofs a stage hands on: one row per problem, whatever happened to the others."""
        return self.stage_dir(k) / 'output.jsonl'

    def lean_args(self) -> list[str]:
        return self.repos + ['--lake', os.environ.get('LAKE', '$LAKE'), '--elan-home', os.environ.get('ELAN_HOME', '$ELAN_HOME'),
                             '--olean-cache', os.environ.get('OLEAN_CACHE', '$OLEAN_CACHE')]

    def pinned(self) -> list[str]:
        return ['taskset', '-c', self.args.cores, 'nice', '-n', '10', sys.executable]

    def search_command(self, k: int, start: Path) -> list[str]:
        """7 move kinds (block left out: 0.04% of its candidates improved), a heartbeat limit of 2 x the start's H, the full COMPILES table."""
        return self.pinned() + ['scripts/preprocess.py', '--benchmark', str(self.args.benchmark), '--out', str(self.stage_dir(k)), '--start', str(start)] \
            + self.lean_args() + ['--drop', 'block', '--heartbeat-factor', '2', '--compile-scale', str(self.args.compile_scale),
                                  '--jobs', str(self.args.search_jobs), '--parallel', str(self.args.search_parallel)]

    def model_command(self, k: int, start: Path, cap: float, notes: Path | None) -> list[str]:
        """golf.py on OpenRouter (the key from OPENROUTER_API_KEY); --chained-start because the start is the preprocessed
        proofs or an earlier stage's."""
        out = self.stage_dir(k)
        return self.pinned() + ['-m', 'rma', 'reduce', '--mode', 'golf', '--compliance', 'arena-closed', '--chained-start',
                                '--benchmark', str(self.args.benchmark), '--baseline', str(start)] + self.lean_args() + [
            '--model', MODEL, '--effort', 'high', '--max-output-tokens', '16000',
            '--golf-memory', str(out / 'golf_memory'), '--golf-agents', '3', '--golf-foci', 'speed,length,local', '--golf-sessions', '8',
            '--golf-turns', '14', '--golf-stagger', '600', '--golf-candidate-format', 'patch', '--golf-lessons', 'distilled',
            '--golf-distilled-loo', 'off', '--golf-fast-start', '--golf-skeletons', 'mixed',
            '--per-problem-usd', f'{cap:.2f}', '--budget-usd', f'{cap * len(self.entries):.2f}',
            '--jobs', str(self.args.model_jobs), '--max-lean', str(self.args.max_lean), '--compile-jobs', '2',
            '--timeout', '1800', '--api-timeout', '1800', '--out', str(out)] \
            + (['--golf-seed-notes', str(notes), '--golf-no-first-turn'] if notes else []) \
            + (['--golf-long-proof', str(self.LONG_PROOF[0]), self.LONG_PROOF[1]] if self.LONG_PROOF else []) \
            + list(self.EXTRA_MODEL_ARGS) \
            + (['--keep-thinking'] if self.args.keep_thinking else []) \
            + (['--fit-output', str(self.args.fit_output)] if self.args.fit_output else []) \
            + (['--golf-effort-schedule', self.args.effort_schedule] if self.args.effort_schedule else [])

    def run(self, k: int, command: list[str], tolerate=False):
        """One stage's process, timed; a failure ends the whole run, so that no later stage spends anything. `tolerate`: the
        caller checks the stage's own output instead (a model run exits 1 when any problem failed, after writing the rest)."""
        folder = self.stage_dir(k)
        folder.mkdir(parents=True, exist_ok=True)
        began = time.time()
        with open(self.out / f'stage_{k}.log', 'a') as log:
            code = subprocess.run(command, cwd=CODE, stdout=log, stderr=subprocess.STDOUT).returncode
        (folder / 'timing.json').write_text(json.dumps({'seconds': time.time() - began, 'returncode': code}))
        if code and not tolerate:
            raise SystemExit(f'stage {k} failed with code {code}; see {self.out}/stage_{k}.log. Later stages not started.')

    def hand_on(self, k: int, proofs: dict, before: Path):
        """Write the stage's output: its proof for a problem, else what the problem came in with."""
        previous = {r['name']: r['proof'] for r in read_rows(before)}
        rows = [{'name': n, 'proof': proofs.get(n) or previous[n]} for n in self.names]
        with open(self.stage_output(k), 'w') as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + '\n' for r in rows)

    def search(self, k: int, start: Path):
        if self.stage_output(k).exists():
            return
        self.run(k, self.search_command(k, start))
        self.hand_on(k, {r['name']: r['proof'] for r in read_rows(self.stage_dir(k) / 'start.jsonl')}, start)

    def model(self, k: int, start: Path, cap: float, notes: Path | None = None):
        if self.stage_output(k).exists():
            return
        folder = self.stage_dir(k)
        command = self.model_command(k, start, cap, notes) + (['--resume'] if (folder / 'inputs.json').exists() else [])
        self.run(k, command, tolerate=True)
        if not (folder / 'submission.jsonl').exists():
            raise SystemExit(f'stage {k} wrote no submission; see {self.out}/stage_{k}.log. Later stages not started.')
        subprocess.run([sys.executable, 'scripts/budget_report.py', str(folder), '--cap', f'{cap:.2f}'], cwd=CODE, check=False,
                       stdout=subprocess.DEVNULL)
        self.hand_on(k, {r['name']: r['proof'] for r in read_rows(folder / 'submission.jsonl')}, start)

    def remaining_cap(self, k: int) -> float:
        """What a later model stage may spend on any problem, given stage k: the total minus the most stage k spent."""
        spent = [float(p['counted_usd']) for p in json.loads((self.stage_dir(k) / 'budget.json').read_text())['per_problem'].values()]
        cap = math.floor(100 * (self.args.total_usd - max(spent, default=0))) / 100
        if cap <= 0:
            raise SystemExit(f'stage {k} left nothing under the US${self.args.total_usd:g} cap')
        return cap

    def notes_of(self, k: int) -> Path:
        """Stage k's notes per theorem, for the next model stage."""
        notes = {}
        for r in json.loads((self.stage_dir(k) / 'results.json').read_text())['results']:
            state = json.loads((self.stage_dir(k) / 'problems' / str(r['id']) / 'state.json').read_text())
            notes[r['name']] = (state.get('golf') or {}).get('notes') or []
        path = self.out / f'stage_{k}_notes.json'
        path.write_text(json.dumps(notes, ensure_ascii=False))
        return path

    # ------------------------------------------------------------------ the result
    def recheck(self):
        """Re-check final.jsonl with no model call, on every listed version; then the Arena's upload filter."""
        final = self.out / 'final.jsonl'
        shutil.copyfile(self.final_proofs(), final)
        n = len(self.entries)

        def one(k):
            ids = [f'{i:02}' for i in range(1, n + 1) if i % 6 == k]
            with open(self.out / f'verify_{k}.log', 'w') as log:
                subprocess.run(self.pinned() + ['scripts/verify_results.py', '--benchmark', str(self.args.benchmark), '--submission', str(final)]
                               + self.lean_args() + ['--timeout', '1800', '--ids'] + ids, cwd=CODE, stdout=log, stderr=subprocess.STDOUT)
        with ThreadPoolExecutor(6) as pool:
            list(pool.map(one, range(6)))
        from upload_filter import forbidden
        return {r['name']: hits for r in read_rows(final) if (hits := forbidden(r['proof']))}

    def final_proofs(self) -> Path:
        """The proofs the scheme ends with: its last stage's output."""
        return self.stage_output(self.STAGES[-1][0])

    def records(self) -> list[dict]:
        """Per stage, {theorem: {usd, seconds, compiles}}; the row sums them per problem."""
        return [self.model_records(k) if k in self.MODEL_STAGES else self.search_records(k) for k, _ in self.STAGES] + self.earlier_records()

    def search_records(self, k: int) -> dict:
        """{theorem: {usd, seconds, compiles}} of a search stage, from its report."""
        return {r['name']: {'usd': 0, 'seconds': r.get('seconds') or 0, 'compiles': r.get('compiles') or 0}
                for r in read_rows(self.stage_dir(k) / 'report.jsonl')}

    def model_records(self, k: int) -> dict:
        """{theorem: {usd, seconds, compiles}} of a model stage: its bill, first to last call, distinct candidates measured."""
        return self.run_records(self.stage_dir(k))

    def earlier_records(self) -> list[dict]:
        """Records of stages run by another scheme this one builds on (scheme 3 on scheme 2); counted in the row."""
        return []

    @staticmethod
    def run_records(folder: Path) -> dict:
        ids = {str(r['id']): r['name'] for r in json.loads((folder / 'results.json').read_text())['results']}
        bill = json.loads((folder / 'budget.json').read_text())['per_problem']
        stamps = {}
        for e in read_rows(folder / 'usage.jsonl'):
            stamps.setdefault(str(e.get('scope')), []).append(float(e.get('created_at') or 0))
        out = {}
        for pid, name in ids.items():
            state = json.loads((folder / 'problems' / pid / 'state.json').read_text())
            times = stamps.get(pid) or [0]
            out[name] = {'usd': float((bill.get(pid) or {}).get('counted_usd') or 0), 'seconds': max(times) - min(times),
                         'compiles': len((state.get('golf') or {}).get('measured') or {})}
        return out

    def row_text(self) -> dict:
        """The table's columns that describe the scheme rather than measure it."""
        return {'scheme': 'scheme 1: alternate (model, search, model)',
                'uses_llm': 'yes (start proofs of 2000+ tokens at medium effort, the rest at high)',
                'candidates': 'model: golf.py writes candidates or patches; search: 7 rule kinds (no block)',
                'candidates_per_round': 'model: 1 to 6 actions a turn; search: half the remaining compiles, at least 32',
                'max_rounds': 'model: 14 turns per agent per session; search: until its compiles are used up',
                'ordering': 'model: none; search: kinds in turn, larger token savings first',
                'spend_cap': f'US${self.args.total_usd:g} per problem'}

    def report(self, refused: dict) -> dict:
        """results.jsonl and the summary row, against the start (--start, scored in --base)."""
        line = re.compile(r'^(\d\d) .*?L=(\d+) H=(\d+) zs=(\d+)/(\d+) local=([\d.-]+)')
        measured = {}
        for path in glob.glob(str(self.out / 'verify_?.log')):
            for text in open(path):
                m = line.match(text)
                if m:
                    measured[self.names[int(m[1]) - 1]] = {'L': int(m[2]), 'H': int(m[3]), 'zs': f'{m[4]}/{m[5]}', 'score': float(m[6])}
        base = {r['name']: r for r in read_rows(self.args.base)}
        # Per problem, summed over the stages: money, time from its first to its last step, compiles.
        cost = {name: {'usd': 0.0, 'seconds': 0.0, 'compiles': 0} for name in self.names}
        for stage in self.records():
            for name, r in stage.items():
                if name in cost:
                    for key in cost[name]:
                        cost[name][key] += r[key]
        rows = []
        for name in self.names:
            b, m = base[name], measured.get(name)
            rows.append({'name': name, 'category': b['category'], 'start_score': b['score'], **cost[name], **(m or {'score': None}),
                         'gain': round(m['score'] - b['score'], 3) if m else None,
                         'length_points': 100 * (b['L'] - m['L']) / b['ref_L'] if m else None,
                         'heartbeat_points': 100 * (b['H'] - m['H']) / b['ref_H'] if m else None, 'refused': refused.get(name)})
        with open(self.out / 'results.jsonl', 'w') as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + '\n' for r in rows)
        done = [r for r in rows if r['gain'] is not None and not r['refused']]
        total = sum(r['gain'] for r in done)
        usd = sum(r['usd'] for r in rows)
        mean = lambda key: sum(r[key] for r in done) / max(len(done), 1)
        minutes = sum(r['seconds'] for r in rows) / 60 / max(len(rows), 1)
        start = sum(base[n]['score'] for n in self.names) / len(self.names)
        row = {'scheme': '', 'helped': total > 0, 'problems_improved': sum(r['gain'] > 0.01 for r in done),
               'total_gain_points': round(total, 2), 'mean_gain_per_problem': round(total / max(len(done), 1), 2),
               'length_points_mean': round(mean('length_points'), 2), 'heartbeat_points_mean': round(mean('heartbeat_points'), 2),
               'spend_usd': round(usd, 2), 'usd_per_problem': round(usd / max(len(rows), 1), 2),
               'max_usd_per_problem': round(max((r['usd'] for r in rows), default=0), 2),
               'points_per_usd': round(total / usd, 2) if usd else None, 'minutes_per_problem': round(minutes, 1),
               'compiles': sum(r['compiles'] for r in rows), 'problems_done': len(done), **self.row_text(),
               'note': (f'local scores; gains against the start ({self.args.start}, mean {start:.2f} over {len(self.names)} '
                        'problems); minutes per problem = the sum over its stages of first to last step, problems in parallel')}
        (self.out / 'row.json').write_text(json.dumps(row, ensure_ascii=False, indent=1))
        return row

    # ------------------------------------------------------------------ this scheme
    def plan(self) -> dict:
        n, first = len(self.entries), self.args.first_usd
        return {'problems': n, 'start': str(self.args.start),
                'stages': [f'stage 1: model, cap US${first:g} per problem',
                           f'stage 2: search, 7 kinds (no block), compile scale {self.args.compile_scale:g}',
                           f'stage 3: model, cap US${self.args.total_usd:g} minus the most any problem spent in stage 1; no first-turn task; stage 1 notes kept',
                           'final: re-check on every listed version, write row.json'],
                'most_it_can_spend_usd': self.args.total_usd * n, 'cores': self.args.cores, 'out': str(self.out),
                'stage_1_command': ' '.join(self.model_command(1, self.args.start, first, None)),
                'stage_2_command': ' '.join(self.search_command(2, self.stage_output(1)))}

    def execute(self):
        self.out.mkdir(parents=True, exist_ok=True)
        self.model(1, self.args.start, self.args.first_usd)
        self.search(2, self.stage_output(1))
        self.model(3, self.stage_output(2), self.remaining_cap(1), self.notes_of(1))
        print(json.dumps(self.report(self.recheck()), ensure_ascii=False, indent=1))


def arguments(out: str, **defaults) -> argparse.ArgumentParser:
    """The options every scheme takes."""
    p = argparse.ArgumentParser()
    p.add_argument('--benchmark', type=Path, default=WORK / 'data/benchmark.jsonl')
    p.add_argument('--start', type=Path, default=WORK / 'start.jsonl', help='The preprocessed proofs the scheme starts from.')
    p.add_argument('--out', type=Path, default=WORK / out)
    p.add_argument('--base', type=Path, default=WORK / 'base.jsonl', help='Scores of --start per problem (name, category, '
                   'ref_L, ref_H, L, H, score), the increments are measured from (scripts/make_base.py).')
    p.add_argument('--first-usd', type=float, default=defaults.get('first_usd', 1.5), help='Per-problem cap of the first model stage.')
    p.add_argument('--total-usd', type=float, default=3.0, help='Per-problem cap of all model stages together.')
    p.add_argument('--compile-scale', type=float, default=1.0, help='Share of preprocess.COMPILES a search stage may use.')
    p.add_argument('--cores', default='80-127')
    p.add_argument('--search-jobs', type=int, default=16)
    p.add_argument('--search-parallel', type=int, default=3)
    p.add_argument('--model-jobs', type=int, default=6)
    p.add_argument('--max-lean', type=int, default=24)
    p.add_argument('--keep-thinking', action='store_true', help='Model stages keep the model\'s summarized thinking in '
                   'each response.json (rma reduce --keep-thinking); off by default.')
    p.add_argument('--fit-output', type=int, metavar='N', help='Near the cap, send a call with a smaller max_tokens '
                   'whose hold fits, not below N tokens (rma reduce --fit-output); off by default.')
    p.add_argument('--effort-schedule', metavar='E1,E2,...', help='Effort of each turn of a session in the model '
                   'stages, the last one repeated (--golf-effort-schedule); long proofs keep LONG_PROOF\'s effort. '
                   'Off by default.')
    p.add_argument('--execute', action='store_true', help='Run. Without it the plan is printed and nothing runs.')
    return p


def main(scheme=AlternateScheme, out='scheme1_alternate', **defaults) -> int:
    args = arguments(out, **defaults).parse_args()
    s = scheme(args)
    if not args.execute:
        print(json.dumps(s.plan(), ensure_ascii=False, indent=1))
        return 0
    s.execute()
    return 0


if __name__ == '__main__':
    sys.exit(main())
