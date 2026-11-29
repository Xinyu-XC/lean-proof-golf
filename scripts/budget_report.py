#!/usr/bin/env python3
"""Budget accounting of one closed-track run, for the tech report: every model call of OUT/usage.jsonl, per problem.

    python scripts/budget_report.py OUT [--cap 3.0] [--reconcile]

Each call is counted at what OpenRouter billed for it (`usage.cost`, settled into the ledger), or, when no bill came
back (HTTP error, lost response), at its pre-dispatch hold, an upper bound. Failed, truncated and discarded calls
all count. `--reconcile` (needs OPENROUTER_API_KEY; free) re-reads each billed call from GET /generation and
reports any difference. Writes OUT/budget.md and OUT/budget.json; exits 1 when a problem or the run is over its cap.
"""
from __future__ import annotations
import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def reconcile(entries) -> dict:
    from rma.reduction.openrouter_backend import _get, read_key
    key, out = read_key(), {}
    for e in entries:
        rid = e.get('response_id')
        if not rid or e.get('settled_by') != 'provider_cost':
            continue
        try:
            data = _get(f'/generation?id={rid}', key).get('data') or {}
        except Exception as exc:                       # report, never hide, an unreadable bill
            out[rid] = {'error': str(exc)[:200]}
            continue
        billed = data.get('total_cost')
        out[rid] = {'ledger': e['reserved_usd'], 'generation': billed,
                    'diff': None if billed is None else round(float(billed) - float(e['reserved_usd']), 6)}
        time.sleep(0.2)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('out', type=Path)
    ap.add_argument('--cap', type=float, default=3.0)
    ap.add_argument('--reconcile', action='store_true')
    args = ap.parse_args()
    entries = [json.loads(l) for l in (args.out/'usage.jsonl').read_text().splitlines() if l.strip()]
    plan = json.loads((args.out/'plan.json').read_text()) if (args.out/'plan.json').is_file() else {}
    per = defaultdict(lambda: defaultdict(float))
    for e in entries:
        p, u = per[e.get('scope') or '(no problem)'], e.get('usage') or {}
        p['calls'] += 1
        p['counted_usd'] += float(e['reserved_usd'])
        if e.get('settled'):
            p['billed_usd'] += float(e['reserved_usd'])
        else:
            p['held_usd'] += float(e['reserved_usd'])
        status = e.get('status')
        p['answered'] += status in ('stop', 'end_turn')
        p['truncated'] += status in ('length', 'max_tokens')
        p['failed'] += status in ('http_error', 'transport_error', 'unknown', 'reserved', 'error', 'refusal')
        p['rate_limited'] += status == 'rate_limited'          # refused before any work: not billed, sent again
        p['over_hold'] += bool(e.get('over_hold'))
        for k in ('input_tokens', 'cache_write_tokens', 'cache_read_tokens', 'output_tokens'):
            p[k] += int(u.get(k) or 0)
    ids = plan.get('ids') or sorted(k for k in per if k != '(no problem)')
    total = sum(p['counted_usd'] for p in per.values())
    over = [k for k, p in per.items() if p['counted_usd'] > args.cap + 1e-9]
    run_cap = args.cap * len(ids)
    ok = not over and total <= run_cap + 1e-9 and not any(p['over_hold'] for p in per.values())
    L = [f'# Budget accounting: {args.out.name}', '',
         f'Model(s): {", ".join(sorted({e.get("model", "?") for e in entries})) or "none"}. '
         f'Cap: US${args.cap:.2f} per problem, US${run_cap:.2f} for the {len(ids)} problems. '
         f'Every call counts at OpenRouter\'s bill for it (the higher of usage.cost and the list price of its tokens), '
         f'or at its pre-dispatch upper bound when no bill came back.', '',
         '| problem | calls | answered | truncated | failed | rate-limited (not billed) | billed $ | held $ (no bill) '
         '| counted $ | cap left $ | input tok | cache write tok | cache read tok | output tok |', '|' + '---|' * 14]
    for k in sorted(per):
        p = per[k]
        L.append(f'| {k} | {int(p["calls"])} | {int(p["answered"])} | {int(p["truncated"])} | {int(p["failed"])} '
                 f'| {int(p["rate_limited"])} | {p["billed_usd"]:.4f} | {p["held_usd"]:.4f} | **{p["counted_usd"]:.4f}** | '
                 f'{args.cap - p["counted_usd"]:.4f} | {int(p["input_tokens"])} | {int(p["cache_write_tokens"])} | '
                 f'{int(p["cache_read_tokens"])} | {int(p["output_tokens"])} |')
    L += ['', f'Run total counted: **US${total:.4f}** over {len(entries)} calls '
              f'(max per problem US${max((p["counted_usd"] for p in per.values()), default=0):.4f}).',
          f'Verdict: **{"WITHIN" if ok else "OVER"} the closed-track budget**'
          + (f'; over the cap: {over}' if over else '') + '.']
    report = {'cap_usd': args.cap, 'run_cap_usd': run_cap, 'total_counted_usd': total, 'within_budget': ok,
              'per_problem': {k: dict(v) for k, v in per.items()}, 'over_cap': over}
    if args.reconcile:
        rec = reconcile(entries)
        diffs = [r['diff'] for r in rec.values() if r.get('diff') not in (None, 0)]
        report['reconciliation'] = rec
        L += ['', f'Reconciliation against GET /generation: {len(rec)} billed calls re-read, '
                  f'{len(diffs)} differ (sum of differences US${sum(diffs):.6f}).']
    (args.out/'budget.md').write_text('\n'.join(L) + '\n')
    (args.out/'budget.json').write_text(json.dumps(report, indent=1) + '\n')
    print('\n'.join(L))
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
