#!/usr/bin/env python3
"""Our method: scheme 5's per-category recipes with delta prompts, the whole US$3 per problem, long proofs at medium,
category tailoring and the model's thinking summaries kept. Every model call goes to OpenRouter (Claude Opus 5.5
through its Anthropic-compatible Messages endpoint); golf.py, the Lean side and the LLM-free searches run as they are:
this file only swaps its own OpenRouter backend into the golf process it starts.

  delta    Each agent session is one conversation. Turn 1 sends golf's whole prompt; later turns send only what is new:
           the last turn's tool results, the current best if it changed, new notes, the budget line. Earlier replies
           go back as their text only, never their thinking. The last message carries a cache mark, so the earlier
           turns are billed as cache reads. Golf still builds its full prompt each turn; DeltaOpenRouterBackend cuts
           the new parts out of it (the markers below), and falls back to that full prompt as a fresh conversation
           when the prompt does not parse, a turn is missing, the effort or system prompt changed, or the
           conversation's hold would pass --delta-max-bytes or no longer fit the problem's remaining cap.
  budget   --fit-output N (default 6000): near the cap a call is sent with a smaller max_tokens whose hold fits; with
           the fresh-prompt fallback above the last calls of a problem stay cheap enough to be sent. Every hold is
           the worst case of what the call can cost, so no problem passes US$3 (the model stages of a problem share
           that cap: a later stage may spend only what the earlier ones left).
  effort   A start proof of 2000+ arena tokens is golfed at medium on every turn, in every category (LONG_PROOF on
           all sub-runs, not only on those whose recipe had it); every other problem at high. --effort-by-category
           turns scheme 5's EFFORT_SCHEDULES on (off by default: in our A/B it made 40% more calls for fewer points).
  thinking --keep-thinking (on): summaries in each response.json; they are never sent back.
  tailor   (on; --no-tailor drops it) CATEGORY_GOLF: CSLib's agents on length (length, rewrite, local; length first in
           the prompt), PhysLib's on heartbeats (profile, speed, local) with the start proof's heartbeat profile
           (statement cost, tactic by tactic; measured with no model call) as a seed note; SEARCH_AFTER categories end
           with scheme 1's LLM-free search. --keep-start NAME leaves a problem ungolfed (none by default).
  trees    Heartbeats are measured on each problem's newest listed toolchain, as the Arena measures them: a corpus's
           problems are split by that version into sub-runs, each with that version's tree first (golf measures on
           a corpus's first tree), the other trees newest first. --trees-as-listed keeps repos.args's order.

  source env.sh
  python scripts/golf_mix.py            # prints the plan; runs nothing
  python scripts/golf_mix.py --execute  # runs it; spends OpenRouter money (at most US$3 per problem)

Inputs: --benchmark, --start (the LLM-free preprocessing's proofs), --base (their scores, scripts/make_base.py), --out.
Output under --out: <category>[@<version>]/ (input/, stage_<k>/, each model stage with delta.json), joined.jsonl,
final.jsonl (the proofs), verify_<k>.log, results.jsonl, row.json.
"""
from __future__ import annotations

import json
import os
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rma.reduction.lean import LeanVerifier, proof_body
from rma.reduction.openrouter_backend import OpenRouterMessagesBackend
from scheme1_alternate import WORK, AlternateScheme, arguments, read_rows
from scheme5_mix import EFFORT_SCHEDULES, RECIPES, MixScheme, write_rows

DELTA_MAX_BYTES = 100_000          # system prompt + conversation; above it the conversation starts again
LONG_PROOF = (2000, 'medium')      # every category, overriding the category's effort schedule
# Per category, the golf agents' foci (replacing the recipes' speed,length,local) and further golf options. Most of
# CSLib's remaining points are length (its heartbeat reductions are already high); PhysLib's PauliMatrix proofs spend
# about half their heartbeats on the fixed statement and most of the rest on the final `decide +kernel`.
CATEGORY_GOLF = {'cslib': ('length,rewrite,local', ('--golf-length-first',)), 'physlib': ('profile,speed,local', ())}
PROFILE_CATEGORIES = ('physlib',)  # these get the start proof's heartbeat profile as a seed note
# Categories whose recipe has no LLM-free stage: scheme 1's search after their model stage (in scheme 5 the searches
# added about a tenth of its points where they ran).
SEARCH_AFTER = ('strata', 'putnambench')


def version_key(version: str) -> tuple:
    """v4.35.0-rc3 -> (4, 35, 0): order of Lean toolchains."""
    return tuple(int(re.match(r'\d*', x)[0] or 0) for x in version.lstrip('v').split('.'))


def toolchain(spec: str) -> str:
    """The Lean version of a `corpus=path` tree."""
    return (Path(spec.split('=', 1)[1]) / 'lean-toolchain').read_text().strip().split(':')[-1]


def newest_first(words: list[str], first: dict | None = None) -> list[str]:
    """repos.args with each corpus's `--repo corpus=path` trees ordered newest toolchain first, except that the tree of
    `first[corpus]` (a version) leads its corpus: golf measures a problem's heartbeats on its corpus's first tree."""
    first = first or {}
    repos = [(spec.split('=', 1)[0], spec) for flag, spec in zip(words, words[1:]) if flag == '--repo']
    corpora = [c for c, _ in repos]
    ordered = sorted(repos, key=lambda r: (corpora.index(r[0]), toolchain(r[1]) != first.get(r[0]),
                                           [-x for x in version_key(toolchain(r[1]))]))
    return [w for _, spec in ordered for w in ('--repo', spec)]


def listed_versions(entry: dict) -> set[str]:
    return {v for pair in entry.get('version_info', []) for v in pair}


# The pieces of golf's turn prompt (golf.py prompt_for); tests/test_golf_mix.py checks them on a real golf run.
SO_FAR, NOTES, BEST = '\nTHIS SESSION SO FAR:\n', '\nNOTES (all agents, all sessions):\n', 'CURRENT BEST (promoted;'
TAIL = re.compile(r'\nThis is agent (\d+)[.,]')
TURN = re.compile(r'^--- turn (\d+):', re.M)
RESULTS = '\n--- results\n'


def parse(prompt: str) -> dict | None:
    """Golf's turn prompt as {agent, task, notes, best, first, turn, results, tail}; None when it is not one."""
    i = prompt.find(SO_FAR)
    tails = list(TAIL.finditer(prompt, i + 1)) if i >= 0 else []
    head = prompt[:i]
    j = head.find(NOTES)
    k = head.rfind(BEST)
    if not tails or j < 0 or k < j:
        return None
    so_far, tail = prompt[i + len(SO_FAR):tails[-1].start()], prompt[tails[-1].start():]
    turns = TURN.findall(so_far)
    last = so_far.rfind(RESULTS)
    return {'agent': int(tails[-1][1]), 'task': head[:j], 'notes': head[j + len(NOTES):k].rstrip('\n'), 'best': head[k:],
            'first': not turns, 'turn': int(turns[-1]) if turns else 0,
            'results': so_far[last + len(RESULTS):] if turns and last >= 0 else None, 'tail': tail}


def delta_text(p: dict, conv: dict) -> str:
    """The new user message of a continued conversation: only what the model has not seen yet."""
    parts = [f'--- results of turn {p["turn"]}\n{p["results"]}']
    if p['best'] != conv['best']:
        parts.append('\nTHE CURRENT BEST CHANGED (another agent or your measure):\n' + p['best'])
    new = [line for line in p['notes'].splitlines() if line.strip() and line not in conv['notes']]
    if new:
        parts.append('\nNEW NOTES:\n' + '\n'.join(new) + '\n')
    if p['task'] != conv['task'] and p['task'].strip():
        parts.append('\n' + p['task'])
    return ''.join(parts) + p['tail']


class DeltaOpenRouterBackend(OpenRouterMessagesBackend):
    """The OpenRouter Messages transport with one conversation per (problem, agent) session; see the module docstring."""

    def __init__(self, *, max_bytes=DELTA_MAX_BYTES, **kw):
        super().__init__(**kw)
        self.max_bytes = int(max_bytes)
        self._convs, self._lock, self._local = {}, threading.Lock(), threading.local()

    def fits(self, system: str | None, text: str) -> bool:
        """Whether a call holding `text` can be reserved now at the smallest completion cap it may be sent with."""
        if self.scope is None or self.ledger.scope_limit is None:
            return True
        rin, rout = self.ledger.rates_for(self.model)
        hold = (len(((system or '') + text).encode('utf-8')) * rin + (self.fit_output or self.max_output) * rout) / 1e6
        return hold <= self.ledger.room(self.scope) + 1e-9

    def __call__(self, unit: str, observation: str, system: str | None = None, effort: str | None = None) -> str:
        p = parse(observation) if system else None
        if p is None:                                   # fill helpers and anything else: one message, as before
            return super().__call__(unit, observation, system=system, effort=effort)
        key, used = (self.scope, p['agent']), effort or self.effort
        with self._lock:
            conv = self._convs.pop(key, None)
        messages = None
        if (conv and not p['first'] and p['results'] is not None and p['turn'] == conv['turn']
                and conv['system'] == system and conv['effort'] == used):
            messages = conv['messages'] + [{'role': 'user', 'content': delta_text(p, conv)}]
            text = '\n'.join(m['content'] for m in messages)
            if len(((system or '') + text).encode('utf-8')) > self.max_bytes or not self.fits(system, text):
                messages = None
        if messages is None:                            # a fresh conversation from golf's own (compact) prompt
            messages = [{'role': 'user', 'content': observation}]
        self._local.messages = messages
        try:
            # The hold covers the whole conversation: the parent reserves for the text it is given.
            reply = super().__call__(unit, '\n'.join(m['content'] for m in messages), system=system, effort=effort)
        finally:
            self._local.messages = None
        with self._lock:
            self._convs[key] = {'system': system, 'effort': used, 'turn': p['turn'] + 1, 'best': p['best'], 'task': p['task'],
                                'notes': set(p['notes'].splitlines()) | (conv['notes'] if conv and len(messages) > 1 else set()),
                                'messages': messages + [{'role': 'assistant', 'content': reply}]}
        return reply

    def body(self, observation: str, system: str | None, max_output=None, effort=None) -> dict:
        body = super().body(observation, system, max_output, effort)
        messages = getattr(self._local, 'messages', None)
        if messages:
            body['messages'] = [dict(m) for m in messages[:-1]] + [
                {'role': 'user', 'content': [{'type': 'text', 'text': messages[-1]['content'], 'cache_control': {'type': 'ephemeral'}}]}]
        return body


def golf_worker(argv: list[str]) -> int:
    """`golf_mix.py --golf-worker [--delta-max-bytes N] reduce ...`: `python -m rma reduce ...` with
    DeltaOpenRouterBackend in place of the OpenRouter backend, and the delta settings in the stage folder."""
    import rma.reduction.openrouter_backend as orb
    from rma.cli import main as rma_main
    max_bytes = DELTA_MAX_BYTES
    if argv[:1] == ['--delta-max-bytes']:
        max_bytes, argv = int(argv[1]), argv[2:]
    class WorkerBackend(DeltaOpenRouterBackend):
        def __init__(self, **kw):
            super().__init__(max_bytes=max_bytes, **kw)
    orb.OpenRouterMessagesBackend = WorkerBackend        # what cli.make_backend builds for openrouter:* models
    if '--out' in argv:
        out = Path(argv[argv.index('--out') + 1])
        out.mkdir(parents=True, exist_ok=True)
        (out / 'delta.json').write_text(json.dumps({'prompt': 'delta, earlier thinking not sent back', 'max_bytes': max_bytes,
                                                    'markers': [SO_FAR, NOTES, BEST, TAIL.pattern]}, indent=1))
    return rma_main(argv)


def to_worker(command: list[str], max_bytes: int) -> list[str]:
    """A recipe's golf command with `-m rma reduce` replaced by this file's worker."""
    i = next(k for k in range(len(command) - 2) if command[k:k + 3] == ['-m', 'rma', 'reduce'])
    return command[:i] + ['scripts/golf_mix.py', '--golf-worker', '--delta-max-bytes', str(max_bytes), 'reduce'] + command[i + 3:]


def tailored(command: list[str], category: str, seed_notes: Path | None) -> list[str]:
    """A golf command with CATEGORY_GOLF's foci and options for `category`, and `seed_notes` unless it has its own."""
    foci, extra = CATEGORY_GOLF.get(category, (None, ()))
    command = list(command)
    if foci:
        command[command.index('--golf-foci') + 1] = foci
    return command + list(extra) + (['--golf-seed-notes', str(seed_notes)] if seed_notes and '--golf-seed-notes' not in command else [])


def tactics_of(body: str) -> list[str]:
    """`by` + its top-level tactics, each with its continuation lines (indented deeper than the first tactic)."""
    lines = body.split('\n')
    if lines[0].strip() != 'by' or len(lines) < 2:
        return []
    indent = len(lines[1]) - len(lines[1].lstrip())
    out = []
    for line in lines[1:]:
        if line.strip() and len(line) - len(line.lstrip()) == indent:
            out.append(line)
        elif out:
            out[-1] += '\n' + line
    return out


def profile_note(statement_hb: int, added: list[tuple[str, int]], total: int, ref_hb: int) -> str:
    """The seed note of a heartbeat profile: the fixed cost, the best reachable reduction, the costliest tactics."""
    top = sorted(added, key=lambda a: -a[1])[:3]
    return (f'HEARTBEAT PROFILE of the start proof (measured before any edit, no model): {total} heartbeats in all; the statement '
            f'alone costs {statement_hb}, which no proof goes under, so the best reachable heartbeat reduction is '
            f'{100 * (1 - statement_hb / ref_hb):.0f}% (reference {ref_hb}). Costliest tactics: '
            + '; '.join(f'`{t}` +{h}' for t, h in top) + '. Make the costliest one cheaper first.')


class DeltaMixScheme(MixScheme):
    """Scheme 5's sub-runs, split by measured version, each model stage run by the delta worker on OpenRouter, long
    proofs at medium in every category and (unless --no-tailor) CATEGORY_GOLF and heartbeat profiles."""

    def __init__(self, args):
        AlternateScheme.__init__(self, args)
        if not args.trees_as_listed:
            self.repos = newest_first(self.repos)
        source = {e['name']: e['source'] for e in self.entries}
        missing = sorted(set(source.values()) - set(RECIPES))
        if missing:
            raise SystemExit(f'no recipe for categories {missing}')
        unknown = sorted(set(args.keep_start) - set(self.names))
        if unknown:
            raise SystemExit(f'--keep-start names no benchmark problem: {unknown}')
        self.parts = {}
        for category, (_, make, jobs) in RECIPES.items():
            names = [n for n in self.names if source[n] == category and n not in args.keep_start]
            for key, group, repos in self.groups(category, names):
                part = make(self.part_args(key, group, jobs))
                part.category, part.key, part.repos, part.LONG_PROOF = category, key, repos, LONG_PROOF
                plain = part.model_command
                part.model_command = lambda k, start, cap, notes=None, _plain=plain, _p=part: self.command(_plain(k, start, cap, notes), _p, k)
                if args.tailor and category in SEARCH_AFTER and not part.SEARCH_STAGES:
                    self.search_after(part)
                self.parts[key] = part

    def groups(self, category: str, names: list[str]) -> list[tuple[str, list[str], list[str]]]:
        """(sub-run key, problems, repos words) per measured version of the category's problems. A problem is measured
        on its newest listed version that has a tree; the group of the corpus's newest tree keeps the key `category`,
        another gets `category@version`, with that version's tree first."""
        if not names:
            return []
        if self.args.trees_as_listed:
            return [(category, names, self.repos)]
        specs = [spec for flag, spec in zip(self.repos, self.repos[1:]) if flag == '--repo' and spec.split('=', 1)[0] == category]
        built = [toolchain(spec) for spec in specs]
        entries = {e['name']: e for e in self.entries}
        by = {}
        for name in names:
            versions = [v for v in built if v in listed_versions(entries[name])]
            if not versions:
                raise SystemExit(f'{name}: no tree in repos.args on a listed toolchain ({sorted(listed_versions(entries[name]))})')
            by.setdefault(max(versions, key=version_key), []).append(name)
        newest = max(built, key=version_key)
        return [(category if v == newest else f'{category}@{v}', group, newest_first(self.repos, {category: v}))
                for v, group in sorted(by.items(), key=lambda vg: [-x for x in version_key(vg[0])])]

    def part_args(self, key: str, names: list[str], jobs: int):
        a = MixScheme.part_args(self, key, names, jobs)
        if self.args.effort_by_category:
            a.effort_schedule = EFFORT_SCHEDULES.get(key.split('@')[0])
        return a

    @staticmethod
    def search_after(part):
        """The part's stages, then scheme 1's search on their result as one more stage."""
        k = part.STAGES[-1][0] + 1
        plain = part.stages
        part.STAGES, part.SEARCH_STAGES = tuple(part.STAGES) + ((k, 'search'),), tuple(part.SEARCH_STAGES) + (k,)

        def stages():
            plain()
            part.search(k, part.stage_output(k - 1))
        part.stages = stages

    def command(self, command: list[str], part, k: int) -> list[str]:
        if self.args.tailor:
            notes = self.profile_path(part.key) if k == 1 and part.category in PROFILE_CATEGORIES else None
            command = tailored(command, part.category, notes)
        return to_worker(command, self.args.delta_max_bytes)

    def final_proofs(self) -> Path:
        """Every sub-run's last stage, joined in the benchmark's order; a problem no part golfed keeps its start."""
        proofs = {r['name']: r['proof'] for r in read_rows(self.args.start) if r['name'] in set(self.names)}
        for part in self.parts.values():
            proofs.update({r['name']: r['proof'] for r in read_rows(part.final_proofs())})
        path = self.out / 'joined.jsonl'
        write_rows(path, [{'name': n, 'proof': proofs[n]} for n in self.names])
        return path

    def profile_path(self, key: str) -> Path:
        return self.out / key / 'profile_notes.json'

    def write_profiles(self):
        """PROFILE_CATEGORIES' seed notes: each start proof cut after every top-level tactic (a `sorry` probe) and
        measured on its measured version. No model call; a problem whose proof is not a tactic block gets no note."""
        repos = {}
        words = self.repos                               # newest first: the profile is measured where the Arena measures
        for flag, spec in zip(words, words[1:]):
            if flag == '--repo':
                corpus, path = spec.split('=', 1)
                repos.setdefault(corpus, []).append(Path(path))
        verifier = LeanVerifier(repos, Path(os.environ['LAKE']), os.environ.get('ELAN_HOME'), 900,
                                olean_cache_root=Path(os.environ['OLEAN_CACHE']) if os.environ.get('OLEAN_CACHE') else None)
        refs = json.loads((WORK / 'data/reference_heartbeats.json').read_text())
        start = {r['name']: r['proof'] for r in read_rows(self.args.start)}
        for key, part in self.parts.items():
            if part.category not in PROFILE_CATEGORIES or self.profile_path(key).exists():
                continue
            notes = {}
            for entry in part.entries:
                listed = listed_versions(entry)
                tree = next(k for k, t in enumerate(repos[entry['source']]) if (t / 'lean-toolchain').read_text().strip().split(':')[-1] in listed)
                tactics = tactics_of(proof_body(entry['statement'], start[entry['name']]))
                if not tactics:
                    continue
                indent = tactics[0][:len(tactics[0]) - len(tactics[0].lstrip())]
                cuts = ['by\n' + '\n'.join(tactics[:k] + [indent + 'sorry']) for k in range(len(tactics))] + ['by\n' + '\n'.join(tactics)]
                with ThreadPoolExecutor(8) as pool:
                    hb = list(pool.map(lambda kc: verifier.verify(entry, kc[1], measure=True, version=tree, probe=kc[0] < len(tactics)).heartbeats or 0,
                                       enumerate(cuts)))
                added = [(t.strip().split('\n')[0][:60], hb[k + 1] - hb[k]) for k, t in enumerate(tactics)]
                notes[entry['name']] = [profile_note(hb[0], added, hb[-1], int(refs.get(entry['name']) or hb[-1]))]
            self.profile_path(key).parent.mkdir(parents=True, exist_ok=True)
            self.profile_path(key).write_text(json.dumps(notes, ensure_ascii=False, indent=1))

    def execute(self):
        if self.args.tailor:
            self.write_profiles()
        super().execute()

    def row_text(self) -> dict:
        others = 'the rest at each category\'s effort schedule' if self.args.effort_by_category else 'the rest at high'
        return dict(super().row_text(), **{'scheme': 'our method: delta prompts + whole budget + long proofs at medium',
                                           'uses_llm': f'yes (per category, its recipe; delta conversations, earlier thinking not '
                                                       f'sent back; start proofs of 2000+ tokens at medium on every turn, {others}; '
                                                       f'thinking summaries kept)',
                                           'spend_cap': f'US${self.args.total_usd:g} per problem (near the cap max_tokens shrinks, '
                                                        f'not below {self.args.fit_output})'})

    def plan(self) -> dict:
        return dict(super().plan(), transport='OpenRouter Messages API, model ' + json.dumps(sorted(
            {c[c.index('--model') + 1] for c in [p.model_command(1, p.args.start, 3.0) for p in self.parts.values()]})), differs_from_scheme_5=[
            f'delta prompts (earlier thinking not sent back), conversation at most {self.args.delta_max_bytes} bytes',
            f'--fit-output {self.args.fit_output}',
            'effort by category: ' + json.dumps(EFFORT_SCHEDULES) if self.args.effort_by_category else 'other problems at high',
            f'start proofs of {LONG_PROOF[0]}+ arena tokens at {LONG_PROOF[1]} in every category',
            '--keep-thinking' if self.args.keep_thinking else 'no thinking summaries',
            f'tailored: {json.dumps(CATEGORY_GOLF)}, heartbeat profiles for {PROFILE_CATEGORIES}, LLM-free search after {SEARCH_AFTER}'
            if self.args.tailor else 'not tailored',
            f'{len(self.args.keep_start)} problems kept at their start (--keep-start)',
            'trees as listed in repos.args' if self.args.trees_as_listed else
            'heartbeats on each problem\'s newest listed version (sub-runs: ' + ', '.join(self.parts) + ')'])


def parser():
    """The scheme's options (scheme 1's, scheme 5's category search, delta), with this method's defaults."""
    p = arguments('golf')
    p.set_defaults(cores='16-127', search_jobs=12, search_parallel=2, max_lean=8, keep_thinking=True, fit_output=6000)
    p.add_argument('--category-minutes', type=float, default=30, help='Wall-clock limit of the category search per problem.')
    p.add_argument('--category-jobs', type=int, default=12, help='Compiles at once in one problem\'s category search.')
    p.add_argument('--category-parallel', type=int, default=2, help='Problems searched at once by the category search.')
    p.add_argument('--effort-by-category', action='store_true',
                   help='Turns at scheme 5\'s EFFORT_SCHEDULES instead of high (long proofs stay at medium); off by default.')
    p.add_argument('--delta-max-bytes', type=int, default=DELTA_MAX_BYTES,
                   help='System prompt + conversation in bytes; above it a session\'s conversation starts again.')
    p.add_argument('--no-tailor', dest='tailor', action='store_false',
                   help='Scheme 5\'s foci everywhere, no heartbeat profiles, no search after strata and putnambench.')
    p.add_argument('--keep-start', nargs='+', default=[], metavar='NAME',
                   help='Problems not golfed at all: they keep their start proof. None by default.')
    p.add_argument('--trees-as-listed', action='store_true',
                   help='Keep repos.args\'s tree order (heartbeats on the first listed tree) instead of measuring each '
                        'problem on its newest listed version, as the Arena does.')
    return p


def main() -> int:
    args = parser().parse_args()
    s = DeltaMixScheme(args)
    if not args.execute:
        print(json.dumps(s.plan(), ensure_ascii=False, indent=1))
        return 0
    s.execute()
    return 0


if __name__ == '__main__':
    if sys.argv[1:2] == ['--golf-worker']:
        sys.exit(golf_worker(sys.argv[2:]))
    sys.exit(main())
