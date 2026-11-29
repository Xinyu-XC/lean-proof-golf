#!/usr/bin/env python3
"""Mix scheme 5: per category, the recipe that scored best on that category in our comparison of schemes 1-4.

  strata       model only: the model alone up to US$3 with scheme 2's settings
  cslib        model + category search: the model up to US$3, then the cslib category search (category_search.py,
               30 min a problem, no model)
  physlib      scheme 1: model up to US$1.50, the LLM-free search, model with the rest
  leanpool     scheme 1
  arklib       scheme 3: the model up to US$3 (scheme 2), then the full LLM-free search on its result
  putnambench  scheme 4: the model up to US$3, start proofs of 2000+ arena tokens at medium effort, length first

Each category is its own sub-run under OUT/<category>/ (its own golf memory and stages), all categories at once. Then
final.jsonl joins them in the benchmark's order, is re-checked on every listed version, and row.json sums every stage
per problem. No problem passes US$3. Our method (golf_mix.py) builds on this file.

  source env.sh
  python scripts/scheme5_mix.py            # prints the plan; runs nothing
  python scripts/scheme5_mix.py --execute  # runs it; spends OpenRouter money

A finished stage is skipped on a rerun; a failed category stops only itself, and the join waits for a rerun.

Output, under --out: <category>/ (input/, stage_<k>/), joined.jsonl, final.jsonl, verify_<k>.log, results.jsonl, row.json.
"""
from __future__ import annotations

import copy
import json
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scheme1_alternate import CODE, WORK, AlternateScheme, arguments, read_rows
from scheme2_model import ModelOnly
from scheme4_length_first import LengthFirst



def write_rows(path: Path, rows: list[dict]):
    with open(path, 'w') as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + '\n' for r in rows)


class Alternate(AlternateScheme):
    """Scheme 1's three stages, without its own re-check (the mix re-checks the joined proofs)."""
    def stages(self):
        self.model(1, self.args.start, self.args.first_usd)
        self.search(2, self.stage_output(1))
        self.model(3, self.stage_output(2), self.remaining_cap(1), self.notes_of(1))


class ModelThenSearch(ModelOnly):
    """Scheme 3 in one run: scheme 2's model stage, then the full search on its result (what scheme3_search_after_model.py
    does on scheme 2's final.jsonl)."""
    STAGES = ((1, 'model'), (2, 'search'))
    MODEL_STAGES, SEARCH_STAGES = (1,), (2,)

    def stages(self):
        self.model(1, self.args.start, self.args.total_usd)
        self.search(2, self.stage_output(1))


class Length(LengthFirst):
    """Scheme 4's model stage."""
    def stages(self):
        self.model(1, self.args.start, self.args.total_usd)


class ModelCategorySearch(ModelOnly):
    """golf.py alone up to US$3 with scheme 2's settings, then for cslib, physlib and leanpool the per-category LLM-free
    search on its result (scripts/category_search.py, one process per problem). Strata has no category search."""
    SEARCHED = ('cslib', 'physlib', 'leanpool')

    def __init__(self, args, category: str):
        super().__init__(args)
        self.category = category
        if category in self.SEARCHED:
            self.STAGES = ((1, 'model'), (2, 'category'))

    def stages(self):
        self.model(1, self.args.start, self.args.total_usd)
        if self.category in self.SEARCHED:
            self.category_search(2, self.stage_output(1))

    def category_command(self, start: Path, name: str) -> list[str]:
        return self.pinned() + ['scripts/category_search.py', '--benchmark', str(self.args.benchmark), '--submission', str(start),
                                '--references', str(WORK / 'data/reference_heartbeats.json'), '--category', self.category,
                                '--names', name, '--minutes', f'{self.args.category_minutes:g}', '--jobs', str(self.args.category_jobs),
                                '--out', str(self.stage_dir(2))] + self.lean_args()

    def category_search(self, k: int, start: Path):
        """Search every problem in its own process, at most --category-parallel at once; keep each one's best body. Writes
        stage_k/report.jsonl ({name, seconds, compiles}) so that search_records() reads it as it reads a search stage's."""
        if self.stage_output(k).exists():
            return
        folder = self.stage_dir(k)
        (folder / 'logs').mkdir(parents=True, exist_ok=True)

        def one(name):
            began = time.time()
            with open(folder / 'logs' / (re.sub(r'[^\w.-]', '_', name)[-90:] + '.log'), 'a') as log:
                code = subprocess.run(self.category_command(start, name), cwd=CODE, stdout=log, stderr=subprocess.STDOUT).returncode
            return name, time.time() - began, code
        with ThreadPoolExecutor(self.args.category_parallel) as pool:
            done = list(pool.map(one, self.names))
        if any(code for _, _, code in done):
            raise SystemExit(f'category search failed for {[n for n, _, c in done if c]}; see {folder}/logs')
        statements = {e['name']: e['statement'] for e in self.entries}
        previous = {r['name']: r['proof'] for r in read_rows(start)}
        proofs, report = {}, []
        for name, seconds, _ in done:
            slug = re.sub(r'[^\w.-]', '_', name)[-90:]
            best, log = folder / f'{slug}.best', folder / f'{slug}.jsonl'
            old, statement = previous[name], statements[name]
            sep = re.match(r'\s*:=\s*', old[len(statement):]) if old.startswith(statement) else None
            if best.exists() and sep:
                proof = statement + sep[0] + best.read_text().strip() + '\n'
                if proof.strip() != old.strip():
                    proofs[name] = proof
            report.append({'name': name, 'seconds': round(seconds, 1),
                           'compiles': sum(1 for line in open(log) if line.strip()) if log.exists() else 0})
        write_rows(folder / 'report.jsonl', report)
        self.hand_on(k, proofs, start)


# category: (the recipe's name in the row, how to make its sub-run, model jobs)
RECIPES = {
    'strata': ('model only', lambda a: ModelCategorySearch(a, 'strata'), 3),
    'cslib': ('model + cslib category search', lambda a: ModelCategorySearch(a, 'cslib'), 2),
    'physlib': ('scheme 1', Alternate, 2),
    'leanpool': ('scheme 1', Alternate, 3),
    'arklib': ('scheme 3', ModelThenSearch, 2),
    'putnambench': ('scheme 4', Length, 2),
}

def recipe_of(key: str):
    """The RECIPES entry of a sub-run: its key is the category, or category@version (golf_mix.py's per-version sub-runs)."""
    return RECIPES[key.split('@')[0]]


# --effort-by-category: the effort of each turn of a session per category, the last one repeated (it replaces
# --effort-schedule). A problem whose recipe golfs long proofs at medium (schemes 1 and 4: physlib, leanpool,
# putnambench) keeps medium on every turn when its start proof has 2000+ arena tokens. Unlisted: every turn at high.
EFFORT_SCHEDULES = {'strata': 'medium,high', 'leanpool': 'high,high,high,medium', 'putnambench': 'high,high,medium',
                    'physlib': 'medium'}


class MixScheme(AlternateScheme):
    STAGES = ()

    def __init__(self, args):
        super().__init__(args)
        source = {e['name']: e['source'] for e in self.entries}
        missing = sorted({c for c in source.values()} - set(RECIPES))
        if missing:
            raise SystemExit(f'no recipe for categories {missing}')
        self.parts = {}
        for category, (_, make, jobs) in RECIPES.items():
            names = [n for n in self.names if source[n] == category]
            if names:
                self.parts[category] = make(self.part_args(category, names, jobs))

    def part_args(self, category: str, names: list[str], jobs: int):
        """The sub-run's options: the mix's, on this category's rows of the benchmark and of the start."""
        folder = self.out / category / 'input'
        folder.mkdir(parents=True, exist_ok=True)
        keep = set(names)
        a = copy.copy(self.args)
        for key in ('benchmark', 'start'):
            path = folder / getattr(self.args, key).name
            write_rows(path, [r for r in read_rows(getattr(self.args, key)) if r['name'] in keep])
            setattr(a, key, path)
        a.out, a.model_jobs = self.out / category, min(jobs, len(names))
        if self.args.effort_by_category:
            a.effort_schedule = EFFORT_SCHEDULES.get(category)
        return a

    def final_proofs(self) -> Path:
        """Every category's last stage, joined in the benchmark's order."""
        proofs = {}
        for part in self.parts.values():
            proofs.update({r['name']: r['proof'] for r in read_rows(part.final_proofs())})
        path = self.out / 'joined.jsonl'
        write_rows(path, [{'name': n, 'proof': proofs[n]} for n in self.names])
        return path

    def records(self) -> list[dict]:
        return [stage for part in self.parts.values() for stage in part.records()]

    def row_text(self) -> dict:
        how = '; '.join(f'{c} ({len(p.names)} problems): {recipe_of(c)[0]}' for c, p in self.parts.items())
        return {'scheme': 'scheme 5: recipes mixed by category', 'uses_llm': 'yes (per category, its recipe)', 'candidates': how,
                'candidates_per_round': 'per recipe', 'max_rounds': 'per recipe', 'ordering': 'per recipe',
                'spend_cap': f'US${self.args.total_usd:g} per problem'}

    def plan(self) -> dict:
        parts = {}
        for c, p in self.parts.items():
            first = p.args.first_usd if isinstance(p, Alternate) else p.args.total_usd
            parts[c] = {'problems': len(p.names), 'recipe': recipe_of(c)[0], 'stages': [f'{k}: {kind}' for k, kind in p.STAGES],
                        'model_jobs': p.args.model_jobs, 'stage_1_command': ' '.join(p.model_command(1, p.args.start, first, None))}
            if isinstance(p, ModelCategorySearch) and p.category in p.SEARCHED:
                parts[c]['stage_2_command (per problem)'] = ' '.join(p.category_command(p.stage_output(1), p.names[0]))
            elif any(kind == 'search' for _, kind in p.STAGES):
                parts[c]['stage_2_command'] = ' '.join(p.search_command(2, p.stage_output(1)))
        return {'problems': len(self.entries), 'start': str(self.args.start), 'base': str(self.args.base),
                'most_it_can_spend_usd': self.args.total_usd * len(self.entries), 'cores': self.args.cores, 'out': str(self.out),
                'categories': parts}

    def execute(self):
        self.out.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(len(self.parts)) as pool:
            runs = {c: pool.submit(p.stages) for c, p in self.parts.items()}
        failed = {c: repr(f.exception()) for c, f in runs.items() if f.exception()}
        if failed:
            raise SystemExit(f'categories failed (rerun to resume; finished stages are skipped): {failed}')
        print(json.dumps(self.report(self.recheck()), ensure_ascii=False, indent=1))


def main() -> int:
    p = arguments('scheme5_mix')
    p.set_defaults(cores='16-127', search_jobs=12, search_parallel=2, max_lean=8)
    p.add_argument('--category-minutes', type=float, default=30, help='Wall-clock limit of the category search per problem.')
    p.add_argument('--category-jobs', type=int, default=12, help='Compiles at once in one problem\'s category search.')
    p.add_argument('--category-parallel', type=int, default=2, help='Problems searched at once by the category search.')
    p.add_argument('--effort-by-category', action='store_true', help='Each category\'s turns at its EFFORT_SCHEDULES '
                   'entry (long proofs keep medium where the recipe has it); off by default.')
    args = p.parse_args()
    s = MixScheme(args)
    if not args.execute:
        print(json.dumps(s.plan(), ensure_ascii=False, indent=1))
        return 0
    s.execute()
    return 0


if __name__ == '__main__':
    sys.exit(main())
