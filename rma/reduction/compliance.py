"""`--compliance arena-closed`: refuse any run that breaks a rule of the Arena's closed-source track.

The track's rules (Tracks & Rules, read 2026-10-23): every model call goes through OpenRouter; at most US$3 of API
spend per problem at provider list prices, counting every call including retries and discarded candidates; the
submitted proofs must come from the submitted code, which the organizers rerun. A compliant run therefore:

  * calls only openrouter:* models, on openrouter.ai itself;
  * has a per-problem cap of at most 3.0 USD (the ledger holds an upper bound of every call before dispatch and
    settles to OpenRouter's own bill, so the cap is hard) and a run budget of at most 3.0 x problems;
  * keeps its whole ledger in OUT/usage.jsonl, so no spend can sit in another file;
  * starts from the benchmark's own reference proofs (or, with --chained-start, from an earlier stage of the same
    scheme run: its LLM-free preprocessing of those proofs or an earlier model or search stage, whose spend the scheme
    counts under the same per-problem cap), with no golf memory, playbook, knowledge pack, hints or official scores
    carried in from earlier runs: everything it knows it learned inside this run, under the cap.

`arena_closed` raises ValueError naming every violated rule, else returns the record written to
OUT/compliance.json (rules checked, caps, prices, code digest, environment) for the report's budget section.
"""
from __future__ import annotations
import hashlib
import platform
import sys
import time
from pathlib import Path
from .lean import proof_body
from .openrouter_backend import BASE_URL, base_url

CAP_USD = 3.0
TEST_ENDPOINT_ENV = 'RMA_ALLOW_TEST_ENDPOINT'
PACKAGE = Path(__file__).resolve().parents[2]


def code_digest(root: Path = PACKAGE) -> str:
    """sha256 over the package's Python sources, pyproject and scripts: which code produced the run."""
    h = hashlib.sha256()
    files = sorted(p for d in ('rma', 'webapp', 'scripts') for p in (root/d).rglob('*')
                   if p.is_file() and p.suffix in ('.py', '.sh', '.toml', '.example') and '__pycache__' not in p.parts)
    for p in files + [root/'pyproject.toml']:
        if p.is_file():
            h.update(str(p.relative_to(root)).encode() + b'\0' + p.read_bytes() + b'\0')
    return h.hexdigest()


def _empty(path: Path) -> bool:
    return not path.exists() or (path.is_dir() and not any(path.iterdir()))


def arena_closed(args, entries, selected, base, out: Path) -> dict:
    import os
    cap_limit, prefix = CAP_USD, 'openrouter:'
    fresh = not (out/'inputs.json').exists()
    models = [args.model] + [getattr(args, f'{u}_model', None) for u in ('critic', 'solver', 'meeting', 'revise')]
    bad = []
    if getattr(args, 'mode', 'golf') != 'golf':
        bad.append(f'--mode must be golf (the mode whose every call goes through the capped OpenRouter backend; got {args.mode})')
    if any(m and not m.startswith(prefix) for m in models):
        bad.append(f'every model must be {prefix}* (got {[m for m in models if m]})')
    test_endpoint = base_url() != BASE_URL
    if test_endpoint and os.environ.get(TEST_ENDPOINT_ENV) != '1':
        bad.append(f'OpenRouter base URL must be {BASE_URL} (got {base_url()})')
    cap = args.per_problem_usd
    if cap is None or not (0 < cap <= cap_limit):
        bad.append(f'--per-problem-usd must be set and at most {cap_limit} (got {cap})')
    if args.budget_usd > cap_limit*len(selected) + 1e-9:
        bad.append(f'--budget-usd {args.budget_usd} exceeds {cap_limit} x {len(selected)} problems')
    if args.ledger is not None and Path(args.ledger).resolve() != out/'usage.jsonl':
        bad.append('the ledger must be OUT/usage.jsonl (--ledger must not point elsewhere)')
    if args.input_rate is not None or args.output_rate is not None:
        bad.append('--input-rate/--output-rate must not override the list-price holds')
    memory = Path(args.golf_memory).resolve() if getattr(args, 'golf_memory', None) else None
    if memory is not None and memory != out/'golf_memory':
        bad.append('--golf-memory must be OUT/golf_memory (memory is learned inside the run only)')
    if fresh and memory is not None and not _empty(memory):
        bad.append(f'{memory} must be empty at the start of a run')
    playbook = Path(args.playbook).resolve() if args.playbook else out/'playbook.jsonl'
    if playbook != out/'playbook.jsonl':
        bad.append('--playbook must be OUT/playbook.jsonl (lessons are learned inside the run only)')
    if fresh and playbook.exists():
        bad.append(f'{playbook} must not exist at the start of a run')
    for flag in ('knowledge', 'hints', 'baseline_results'):
        if getattr(args, flag, None):
            bad.append(f'--{flag.replace("_", "-")} carries results of earlier runs; not allowed')
    byname = {e['name']: e for e in entries}
    changed = [e['name'] for e in selected
               if proof_body(byname[e['name']]['statement'], base[e['name']])
               != proof_body(byname[e['name']]['statement'], byname[e['name']]['src'])]
    chained = bool(getattr(args, 'chained_start', False))
    if changed and not chained:
        bad.append(f'--baseline must hold the benchmark\'s own proofs; {len(changed)} differ (e.g. {changed[0]})')
    if bad:
        raise ValueError('not a compliant arena-closed run:\n  - ' + '\n  - '.join(bad))
    return {'profile': 'arena-closed', 'submittable': not test_endpoint,
            'cap_limit_usd': cap_limit, 'checked_at': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
            'fresh_start': fresh, 'models': sorted({m for m in models if m}), 'base_url': base_url(),
            'test_endpoint': test_endpoint, 'per_problem_cap_usd': cap, 'run_budget_usd': args.budget_usd,
            'problems': len(selected), 'max_output_tokens': args.max_output_tokens, 'effort': args.effort,
            'effort_fallback': getattr(args, 'effort_fallback', 0),
            'start': 'an earlier stage of the same scheme' if chained and changed else 'benchmark reference proofs', 'carried_in': None,
            'hold': 'prompt bytes x most expensive input rate + max_tokens x output rate (upper bound)',
            'settle': 'usage.cost reported by OpenRouter for the response (failed calls keep the hold)',
            'code_sha256': code_digest(), 'python': sys.version.split()[0], 'platform': platform.platform()}
