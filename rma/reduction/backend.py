"""The durable, cross-process reservation ledger every model call goes through (the OpenRouter transport is
rma/reduction/openrouter_backend.py; this closed-track build has no other).

Unknown requests keep their reservation. No automatic retry can double-charge a
request whose response was lost. Planning rates are upper bounds, not billing
claims; a *completed* response settles its hold down to metered usage so a
conservative upper bound cannot silently consume the whole budget.
"""
from __future__ import annotations
import json
import math
import os
import time
import uuid
from pathlib import Path
from webapp.locks import file_lock


def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    os.replace(tmp, path)


class BudgetExceeded(RuntimeError):
    pass


# Hold rates, USD per million (input, output) tokens, of the OpenRouter models this build is run on: (most
# expensive input class = cache write, output), pinned 2026-10-24 from GET /models. The live price is fetched at run
# start and the higher of the two is held; --input-rate/--output-rate may not lower them in a compliant run.
LIST_RATES = {'openrouter:anthropic/claude-opus-5.5': (5., 20.), 'openrouter:anthropic/claude-sonnet-5.5': (2.5, 10.)}
# Model-agnostic fallback for a deployment whose price is not listed here: deliberately conservative.
CONSERVATIVE_RATES = (100., 500.)
# The smallest completion worth paying for: a JSON patch or an issue list fits comfortably.
MIN_OUTPUT_TOKENS = 2000
# Prompt size assumed when a call's cost is planned before its observation is compiled.
PLANNED_INPUT_TOKENS = 20000


def list_rates(model: str | None):
    """(input, output) USD per million tokens for a known deployment, else None."""
    if not model:
        return None
    if model in LIST_RATES:
        return LIST_RATES[model]
    for name, rates in sorted(LIST_RATES.items(), key=lambda kv: -len(kv[0])):
        if model.startswith(name):
            return rates
    return None


# --effort-fallback steps down this ladder, one effort at a time, never below its last entry.
EFFORT_LADDER = ('max', 'xhigh', 'high', 'medium', 'low')


def step_effort(backend, truncated: bool, used: str) -> str:
    """--effort-fallback N: after N truncated replies in a row at one effort, the problem's later calls go one effort
    lower (a reply that spends all of max_tokens on reasoning leaves no answer). `backend` is a per-problem view, so
    other problems keep their effort; a reply sent at an effort the problem has already left counts for nothing.
    Returns a note for the error text the model sees next turn."""
    if not getattr(backend, 'effort_fallback', 0) or used != backend.effort:
        return ''
    if not truncated:
        backend._truncated = 0
        return ''
    backend._truncated += 1
    i = EFFORT_LADDER.index(backend.effort)
    if backend._truncated < backend.effort_fallback or i + 1 == len(EFFORT_LADDER):
        return ''
    backend.effort, backend._truncated = EFFORT_LADDER[i + 1], 0
    return f'; your replies ran out of output tokens while reasoning, so later calls run at effort {backend.effort}'


class Ledger:
    def __init__(self, path: Path, limit: float, input_rate=100., output_rate=500.,
                 settle_input_rate=None, settle_output_rate=None, scope_limit=None, model_rates=None,
                 settle_model_rates=None):
        rates = (limit, input_rate, output_rate, settle_input_rate if settle_input_rate is not None else input_rate,
                 settle_output_rate if settle_output_rate is not None else output_rate)
        if not all(math.isfinite(x) and x > 0 for x in rates):
            raise ValueError('Budget and planning rates must be positive')
        if scope_limit is not None and not (math.isfinite(scope_limit) and scope_limit > 0):
            raise ValueError('Per-scope limit must be positive')
        self.path, self.limit = Path(path).resolve(), limit
        self.input_rate, self.output_rate = input_rate, output_rate
        # Settlement rates price ACTUAL metered tokens; planning rates price the
        # worst case that must be held before the request is dispatched.
        self.settle_input_rate = input_rate if settle_input_rate is None else settle_input_rate
        self.settle_output_rate = output_rate if settle_output_rate is None else settle_output_rate
        self.scope_limit = scope_limit
        # Per-model (input, output) rates for a ledger shared by several deployments (per-unit
        # routing): a model listed here is planned AND settled at its own price; any other
        # model falls back to the ledger-wide rates above.
        self.model_rates = {}
        for model, pair in (model_rates or {}).items():
            pair = tuple(float(x) for x in pair)
            if len(pair) != 2 or not all(math.isfinite(x) and x > 0 for x in pair):
                raise ValueError(f'Rates for {model} must be two positive numbers')
            self.model_rates[model] = pair
        # Per-model settlement overrides: a routed deployment with no list price is HELD at the
        # conservative rates but settled at the explicit --settle-*-rate, as the primary model is.
        self.settle_model_rates = {}
        for model, pair in (settle_model_rates or {}).items():
            pair = tuple(float(x) for x in pair)
            if len(pair) != 2 or not all(math.isfinite(x) and x > 0 for x in pair):
                raise ValueError(f'Settlement rates for {model} must be two positive numbers')
            self.settle_model_rates[model] = pair

    def rates_for(self, model=None):
        return self.model_rates.get(model, (self.input_rate, self.output_rate))

    def settle_rates_for(self, model=None):
        if model in self.settle_model_rates:
            return self.settle_model_rates[model]
        return self.model_rates.get(model, (self.settle_input_rate, self.settle_output_rate))

    def hold_for(self, max_output: int, model=None, prompt_tokens=PLANNED_INPUT_TOKENS) -> float:
        """The reservation one call with this completion cap needs before dispatch."""
        rin, rout = self.rates_for(model)
        return (prompt_tokens*rin + max_output*rout)/1e6

    def fit_output(self, room: float, model=None, prompt_tokens=PLANNED_INPUT_TOKENS) -> int:
        """The largest completion cap whose hold fits in `room` USD (0 when nothing fits)."""
        rin, rout = self.rates_for(model)
        return max(0, int((room*1e6 - prompt_tokens*rin)/rout))

    def mean_settled(self, unit=None, scope=None):
        """Mean settled cost of past completed calls (of one unit / scope when given), or None."""
        costs = [float(e['reserved_usd']) for e in self.entries() if e.get('settled')
                 and (unit is None or e.get('unit') == unit) and (scope is None or e.get('scope') == scope)]
        return sum(costs)/len(costs) if costs else None

    def room(self, scope=None) -> float:
        """USD still reservable: the run limit, tightened by the scope cap when one applies."""
        entries = self.entries()
        left = self.limit - sum(float(e['reserved_usd']) for e in entries)
        if scope is not None and self.scope_limit is not None:
            left = min(left, self.scope_limit - sum(float(e['reserved_usd']) for e in entries if e.get('scope') == scope))
        return left

    def entries(self):
        if not self.path.exists():
            return []
        # Fail closed on a corrupt ledger; never treat unreadable history as zero.
        rows=[json.loads(line) for line in self.path.read_text().splitlines() if line.strip()]
        if any(not math.isfinite(float(r['reserved_usd'])) or float(r['reserved_usd'])<0 for r in rows):
            raise ValueError('Invalid historical reservation')
        return rows

    def reserved(self):
        return sum(float(e['reserved_usd']) for e in self.entries())

    def summary(self):
        entries=self.entries()
        settled=sum(float(e['reserved_usd']) for e in entries if e.get('settled'))
        total=sum(float(e['reserved_usd']) for e in entries)
        return {'calls':len(entries),'reserved_usd':total,'settled_usd':settled,
                'held_usd':total-settled,'limit_usd':self.limit,'remaining_usd':self.limit-total,
                'unsettled_calls':sum(1 for e in entries if not e.get('settled'))}

    def reserve(self, prompt: str, max_output: int, *, scope=None, **meta):
        if max_output < 1:
            raise ValueError('max_output must be positive')
        rin, rout = self.rates_for(meta.get('model'))
        cost = (len(prompt.encode('utf-8')) * rin + max_output * rout) / 1e6
        with file_lock(self.path.parent, self.path.name + '-budget'):
            entries = self.entries()
            used = sum(float(e['reserved_usd']) for e in entries)
            if used + cost > self.limit + 1e-9:
                raise BudgetExceeded(f'Reservation {cost:.4f} exceeds remaining {self.limit-used:.4f} USD')
            if scope is not None and self.scope_limit is not None:
                # One problem cannot drain a shared run budget before the others start.
                spent = sum(float(e['reserved_usd']) for e in entries if e.get('scope') == scope)
                if spent + cost > self.scope_limit + 1e-9:
                    raise BudgetExceeded(f'Reservation {cost:.4f} exceeds scope {scope} remaining '
                                         f'{self.scope_limit-spent:.4f} USD')
            rec = dict(meta, id=uuid.uuid4().hex, reserved_usd=cost, status='reserved', scope=scope,
                       max_output_tokens=max_output, created_at=time.time())
            # Preserve the legacy JSONL format so an existing arena budget is reusable.
            tmp = self.path.with_suffix('.tmp')
            tmp.write_text(''.join(json.dumps(e) + '\n' for e in entries + [rec]))
            os.replace(tmp, self.path)
            return rec

    @staticmethod
    def _metered(usage):
        """Actual (input, output) tokens, or None when the report is not trustworthy."""
        if not isinstance(usage, dict):
            return None
        values = usage.get('input_tokens'), usage.get('output_tokens')
        # Do not coerce fractional, boolean or non-finite reports into cheaper
        # integer counts: malformed metering must retain the full reservation.
        if not all(type(v) is int and v >= 0 for v in values):
            return None
        return values

    def finish(self, rid, *, settle_usage=None, settle_usd=None, **data):
        """`settle_usage`: metered tokens, priced at the settlement rates; it can only release budget.
        `settle_usd`: the provider's own bill for the call (OpenRouter `usage.cost`). It is the truth, so it
        replaces the hold even above it (flagged `over_hold`): the ledger must never under-count spend."""
        with file_lock(self.path.parent, self.path.name + '-budget'):
            entries = self.entries()
            entry = next(e for e in entries if e.get('id') == rid)
            entry.update(data)
            metered = self._metered(settle_usage)
            if settle_usd is not None and not entry.get('settled'):
                held = float(entry['reserved_usd'])
                entry.update(estimate_usd=held, reserved_usd=float(settle_usd), settled=True, settled_by='provider_cost')
                if settle_usd > held + 1e-12:
                    entry['over_hold'] = True
            elif metered is not None and not entry.get('settled'):
                sin, sout = self.settle_rates_for(entry.get('model'))
                actual = (metered[0]*sin + metered[1]*sout) / 1e6
                # Settlement can only release budget. An implausible usage report that
                # exceeds the pre-dispatch upper bound keeps the conservative hold.
                if actual <= float(entry['reserved_usd']) + 1e-12:
                    entry.update(estimate_usd=entry['reserved_usd'], reserved_usd=actual, settled=True)
            tmp = self.path.with_suffix('.tmp')
            tmp.write_text(''.join(json.dumps(e) + '\n' for e in entries))
            os.replace(tmp, self.path)
