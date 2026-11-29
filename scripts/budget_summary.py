#!/usr/bin/env python3
"""Budget accounting of a whole scheme run, for the tech report: every model call in every stage's usage.jsonl.

A problem's spend is summed over all the stages of its sub-run (the model stages of a problem share one US$3 cap).
Each call counts at what OpenRouter billed for it (the higher of usage.cost and the list price of its reported
tokens, settled into the ledger), or, when no bill came back (HTTP error, lost response), at its pre-dispatch hold,
an upper bound. Failed, truncated and discarded calls all count. Writes OUT/budget_per_problem.csv; exits 1 when a
problem is over the cap.

  python scripts/budget_summary.py [work/golf] [--cap 3.0]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scheme1_alternate import WORK, read_rows


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument('run', type=Path, nargs='?', default=WORK / 'golf')
    p.add_argument('--cap', type=float, default=3.0)
    args = p.parse_args()
    usd, calls, unsettled = defaultdict(float), defaultdict(int), 0
    for ledger in sorted(args.run.rglob('usage.jsonl')):
        stage = ledger.parent
        if not (stage / 'results.json').exists():
            raise SystemExit(f'{stage}: no results.json to map the ledger\'s problem ids to names')
        names = {str(r['id']): r['name'] for r in json.loads((stage / 'results.json').read_text())['results']}
        for e in read_rows(ledger):
            name = names.get(str(e.get('scope')), f'(run-level, {stage.relative_to(args.run)})')
            usd[name] += float(e['reserved_usd']); calls[name] += 1
            unsettled += not e.get('settled')
    rows = sorted(usd.items(), key=lambda kv: -kv[1])
    with open(args.run / 'budget_per_problem.csv', 'w') as f:
        f.write('problem,usd,calls\n' + ''.join(f'{n},{u:.4f},{calls[n]}\n' for n, u in rows))
    total = sum(usd.values())
    print(f'{len(rows)} problems, {sum(calls.values())} calls ({unsettled} counted at their hold): total US${total:.2f}, '
          f'mean US${total / max(len(rows), 1):.2f}, max US${rows[0][1] if rows else 0:.2f} ({rows[0][0] if rows else "-"}); '
          f'cap US${args.cap:g} per problem')
    over = [(n, round(u, 4)) for n, u in rows if u > args.cap + 1e-9]
    if over:
        print('OVER THE CAP:', over)
    return 1 if over else 0


if __name__ == '__main__':
    raise SystemExit(main())
