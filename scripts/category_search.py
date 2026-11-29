#!/usr/bin/env python3
"""Per-category proof search with no model call: edit a proof, compile it, keep what scores higher on every listed version.

Each category gets the moves its proofs call for (measured on the final benchmark's originals, per 1000 tokens):
  cslib     grind 29, have 26, obtain 10: length is the weak axis, so close whole case splits with one automation call.
  leanpool  have 24, rw 14, exact 9, medians 1700 tokens: drop `have` types and unused rewrites, close long blocks.
  physlib   simp 21, rw 12, `simp only` lists: drop list elements, swap simp only for simp, close blocks with algebra tactics.

Spends CPU only, so it does not count against the per-problem API budget.

  python scripts/category_search.py --benchmark B --submission S --references R --category cslib \\
      --out DIR $(cat repos.args) --lake L --elan-home E --olean-cache C [--names N ...] [--minutes 30] [--jobs 16]

Every compile goes to DIR/<name>.jsonl (resumable); the best body found goes to DIR/<name>.best.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rma.reduction.lean import LeanVerifier, proof_body
from rma.reduction.score import _LEXER, arena_tokens, problem_score

OPENERS, CLOSERS = '([{⟨', ')]}⟩'
PAIRS = dict(zip(CLOSERS, OPENERS))
LIST_TACTICS = (r'\b(?:simp_all only|simp_all|simp only|simp|grind only|grind|rwa|rw|simp_rw|aesop|norm_num|nlinarith|linarith|'
                r'field_simp|ring_nf|unfold|push_cast|dsimp only|dsimp)\b[^\S\n]*\[')
FORMS = ((r'\bsimp only \[', 'simp ['), (r'\bsimp_all only \[', 'simp_all ['), (r'\bgrind only\b', 'grind'), (r'<\|', '$'),
         (r'\brewrite\b', 'rw'), (r'\bintros\b', 'intro'), (r'\brcases\b', 'obtain'), (r'(?: _){2,}(?=[\s)⟩,]|$)', ' ..'),
         (r'\brefine\'?\b', 'exact'), (r'\bapply\b', 'exact'))
SPLITS = re.compile(r'\s*(?:induction|cases|rcases|fun_induction|by_cases|constructor|obtain\b[^\n]*\|)')


@dataclass(frozen=True)
class Pack:
    hammers: tuple[str, ...]        # one tactic that may close a block of lines
    closers: tuple[str, ...]        # one tactic after `<;>` that may close every arm of a case split
    terms: tuple[str, ...]          # one term that may replace a parenthesised subterm
    token_spans: bool               # also try deleting single tokens (proofs short enough to afford it)
    drop_types: bool                # also try deleting `have` types and term ascriptions


PACKS = {
    'cslib': Pack(hammers=('grind', 'simp_all', 'aesop', 'omega', 'simp [*]', 'trivial', 'assumption', 'contradiction', 'rfl'),
                  closers=('grind', 'simp_all', 'aesop', 'simp [*]', 'omega'),
                  terms=('_', '‹_›', 'rfl', '(by grind)', '(by simp_all)', '(by omega)'), token_spans=True, drop_types=True),
    'leanpool': Pack(hammers=('grind', 'simp_all', 'omega', 'simp [*]', 'aesop', 'linarith', 'positivity', 'fun_prop', 'rfl', 'assumption'),
                     closers=('grind', 'simp_all', 'omega', 'simp [*]'),
                     terms=('_', '‹_›', 'rfl', '(by grind)', '(by simp_all)', '(by omega)', '(by simp)', '(by fun_prop)'),
                     token_spans=False, drop_types=True),
    'physlib': Pack(hammers=('simp', 'simp_all', 'ring', 'norm_num', 'rfl', 'grind', 'simp [*]', 'fun_prop', 'positivity', 'field_simp', 'decide'),
                    closers=('simp', 'simp_all', 'ring', 'norm_num', 'grind', 'rfl'),
                    terms=('_', '‹_›', 'rfl', '(by simp)', '(by grind)', '(by ring)', '(by norm_num)', '(by fun_prop)'),
                    token_spans=True, drop_types=True),
}


@dataclass(frozen=True)
class Edit:
    start: int
    end: int
    new: str
    label: str


def apply_edits(body: str, edits) -> str:
    for e in sorted(edits, key=lambda e: -e.start):
        body = body[:e.start] + e.new + body[e.end:]
    return re.sub(r'[ \t]+\n', '\n', body).strip('\n')


def overlap(a: Edit, b: Edit) -> bool:
    return a.start < b.end and b.start < a.end


def balanced(text: str) -> bool:
    stack = []
    for c in text:
        if c in OPENERS:
            stack.append(c)
        elif c in PAIRS and (not stack or stack.pop() != PAIRS[c]):
            return False
    return not stack


def line_spans(body: str):
    """(start, end) of each line, end including its newline."""
    spans, at = [], 0
    for line in body.split('\n'):
        spans.append((at, min(at + len(line) + 1, len(body))))
        at += len(line) + 1
    return spans


def indent(line: str) -> int:
    return len(line) - len(line.lstrip())


def block_end(lines, i) -> int:
    """First line after line i and the lines nested deeper than it."""
    j = i + 1
    while j < len(lines) and (not lines[j].strip() or indent(lines[j]) > indent(lines[i])):
        j += 1
    return j


def list_edits(body):
    """Drop one element of a tactic's lemma list, or the whole list."""
    for m in re.finditer(LIST_TACTICS, body):
        depth, items, at, end = 1, [], m.end(), None
        for k in range(m.end(), len(body)):
            c = body[k]
            if c in OPENERS:
                depth += 1
            elif c in CLOSERS:
                depth -= 1
                if not depth:
                    items.append((at, k))
                    end = k
                    break
            elif c == ',' and depth == 1:
                items.append((at, k))
                at = k + 1
        if end is None:
            continue
        if not m.group().startswith(('rw', 'rwa', 'simp_rw', 'unfold')):
            yield Edit(m.end() - 1, end + 1, '', 'list')
        for n, (a, b) in enumerate(items):
            if len(items) == 1:
                continue
            # Take the comma after the element, or before it when the element is the last one.
            yield Edit(a, b + 1, '', 'element') if n < len(items) - 1 else Edit(items[n - 1][1], b, '', 'element')


def type_edits(body):
    """Drop the stated type of `have h : T := term` and term ascriptions `(x : T)`."""
    for m in re.finditer(r'\b(?:have|obtain)\b[^\n:=]*?(\s*:(?!=))', body):
        depth, k = 0, m.end(1)
        while k < len(body) - 1:
            c = body[k]
            if c in OPENERS:
                depth += 1
            elif c in CLOSERS:
                depth -= 1
            elif c == ':' and body[k + 1] == '=' and depth == 0:
                if not body[k + 2:].lstrip().startswith('by'):
                    yield Edit(m.start(1), k, ' ', 'have-type')
                break
            k += 1
    for m in re.finditer(r"\(([\w.'!?₀-₉]+) : [^()\n]*\)", body):
        yield Edit(m.start(), m.end(), m[1], 'ascription')


def moves(body: str, pack: Pack) -> dict[str, list[Edit]]:
    """Candidate edits by family, longest removal first within a family."""
    lines, spans = body.split('\n'), line_spans(body)
    out = {'list': [], 'type': [], 'line': [], 'block': [], 'arms': [], 'form': [], 'term': [], 'span': []}
    out['list'] = list(list_edits(body))
    if pack.drop_types:
        out['type'] = list(type_edits(body))
    for m in re.finditer(r'\s*\(\w+ := [^()]*\)', body):
        out['list'].append(Edit(m.start(), m.end(), '', 'named'))
    for pattern, replacement in FORMS:
        for m in re.finditer(pattern, body):
            out['form'].append(Edit(m.start(), m.end(), replacement, 'form'))
    for i in range(1, len(lines)):
        if not lines[i].strip():
            continue
        pad, j = lines[i][:indent(lines[i])], block_end(lines, i)
        start, end = spans[i][0], spans[j - 1][1]
        out['line'].append(Edit(start, end, '', 'line'))
        if j > i + 1:
            out['line'].append(Edit(start, spans[i][1], '', 'line1'))
        for stop in sorted({j, min(i + 3, len(lines)), min(i + 6, len(lines)), min(i + 9, len(lines))}):
            if stop <= i:
                continue
            for h in pack.hammers:
                out['block'].append(Edit(start, spans[stop - 1][1], pad + h + '\n', f'block={h}'))
        if SPLITS.match(lines[i]):
            k = j
            while k < len(lines) and lines[k].strip() and indent(lines[k]) == indent(lines[i]) and lines[k].lstrip().startswith(('·', 'case ', 'next', '|')):
                k = block_end(lines, k)
            if k > i + 1:
                head = re.sub(r'\s+with\b.*$', '', lines[i])
                for h in pack.closers:
                    out['arms'].append(Edit(start, spans[k - 1][1], f'{head} <;> {h}\n', f'arms={h}'))
    stack = []
    for k, c in enumerate(body):
        if c in '(⟨':
            stack.append(k)
        elif c in ')⟩' and stack:
            a = stack.pop()
            for t in pack.terms:
                out['term'].append(Edit(a, k + 1, t, f'term={t}'))
    if pack.token_spans:
        for m in _LEXER.finditer(body):
            out['span'].append(Edit(m.start(), m.end(), '', 'token'))
    return out


def schedule(body: str, pack: Pack, seen, last=()) -> list[tuple[str, Edit]]:
    """Valid candidates, one family at a time in turn, so that the cheap high-yield moves are not starved by the many long shots.
    The families in `last` come only after all the others."""
    length = arena_tokens(body)
    queues, held = [], []
    for name, family in moves(body, pack).items():
        scored, dedupe = [], set()
        for edit in family:
            text = apply_edits(body, [edit])
            if text in dedupe or text in seen or text == body.strip('\n') or not text or not balanced(text):
                continue
            dedupe.add(text)
            saved = length - arena_tokens(text)
            # A form swap may keep the length and win on heartbeats; anything else must get shorter.
            if saved > 0 or edit.label == 'form':
                scored.append((saved, text, edit))
        scored.sort(key=lambda x: -x[0])
        (held if name in last else queues).append([(text, edit) for _, text, edit in scored])
    order = []
    for group in (queues, held):
        while any(group):
            for queue in group:
                if queue:
                    order.append(queue.pop(0))
    return order


class Search:
    def __init__(self, entry, reference_heartbeats, verifier, trees, out, jobs, timeout):
        self.entry, self.refH, self.V, self.trees, self.jobs, self.timeout = entry, reference_heartbeats, verifier, trees, jobs, timeout
        slug = re.sub(r'[^\w.-]', '_', entry['name'])[-90:]
        self.log, self.best_file = out / f'{slug}.jsonl', out / f'{slug}.best'
        self.seen = {}
        self.max_heartbeats = None
        if self.log.exists():
            for line in open(self.log):
                r = json.loads(line)
                self.seen[r['body']] = r

    def score(self, tokens, heartbeats):
        return problem_score(tokens=tokens, heartbeats=heartbeats, ref_tokens=int(self.entry['proof_length']), ref_heartbeats=self.refH,
                             passed=len(self.trees), listed=len(self.trees)).score

    def compile(self, text, label='', deadline=None):
        if text in self.seen:
            return self.seen[text]
        if deadline and time.time() > deadline:
            return None
        r = {'body': text, 'label': label, 'valid': False, 'L': arena_tokens(text), 'H': None, 'score': None}
        try:
            m = self.V.verify(self.entry, text, measure=True, version=self.trees[0], timeout=self.timeout, max_heartbeats=self.max_heartbeats)
            r.update(seconds=round(m.seconds or 0, 1), timed_out=bool(m.timed_out))
            if m.valid and m.heartbeats:
                r.update(valid=True, H=m.heartbeats, score=self.score(r['L'], m.heartbeats))
        except ValueError:
            pass        # refused by the upload filter
        except Exception as exc:
            r['error'] = type(exc).__name__
        with open(self.log, 'a') as f:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
        self.seen[text] = r
        return r

    def holds_everywhere(self, text):
        return all(self.V.verify(self.entry, text, measure=False, version=v, timeout=self.timeout).valid for v in self.trees[1:])

    def merged(self, body, wins, current):
        """The largest prefix of the wins, halving on failure, that compiles together and scores higher."""
        chosen = []
        for _, edit in wins:
            if not any(overlap(edit, c) for c in chosen):
                chosen.append(edit)
        while chosen:
            text = apply_edits(body, chosen)
            r = self.compile(text, f'merge{len(chosen)}')
            if r and r['valid'] and r['score'] > current + 1e-4 and self.holds_everywhere(text):
                return text, r, len(chosen)
            chosen = chosen[:len(chosen) // 2]
        return None

    def run(self, body, pack, minutes):
        end = time.time() + 60 * minutes
        if self.best_file.exists():     # resume: compiled candidates are skipped, so only the kept body can reach them
            body = self.best_file.read_text()
        first = self.compile(body, 'start')
        if not first['valid']:
            print(f'  start does not compile: {first.get("error")}', flush=True)
            return body
        best, score = body, first['score']
        print(f'  start L={first["L"]} H={first["H"]} score={score:.3f}', flush=True)
        for rnd in range(10_000):
            left = end - time.time()
            if left <= 0:
                break
            slice_end = time.time() + max(left / 2, 60)
            queue = schedule(best, pack, self.seen)
            with ThreadPoolExecutor(self.jobs) as pool:
                done = list(pool.map(lambda c: (self.compile(c[0], c[1].label, slice_end), c[1]), queue))
            tried = [(r, e) for r, e in done if r]
            wins = sorted(((r, e) for r, e in tried if r['valid'] and r['score'] > score + 1e-4), key=lambda x: -x[0]['score'])
            print(f'  round {rnd}: {len(queue)} queued, {len(tried)} compiled, {sum(r["valid"] for r, _ in tried)} valid, {len(wins)} better, '
                  f'{left / 60:.0f} min left', flush=True)
            got = self.merged(best, wins, score)
            if not got:
                if len(tried) == len(queue):
                    break
                continue
            best, r, n = got
            score = r['score']
            self.best_file.write_text(best)
            print(f'    merged {n} edits: L={r["L"]} H={r["H"]} score={score:.3f}', flush=True)
        print(f'  END L={arena_tokens(best)} score={score:.3f} gain={score - first["score"]:+.3f}', flush=True)
        return best


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument('--benchmark', type=Path, required=True)
    p.add_argument('--submission', type=Path, required=True)
    p.add_argument('--references', type=Path, required=True, help='JSON {name: reference heartbeats}, measured on the original proofs.')
    p.add_argument('--category', choices=sorted(PACKS), required=True)
    p.add_argument('--names', nargs='*', help='Only theorems whose name ends with one of these.')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--minutes', type=float, default=30, help='Wall-clock limit per problem.')
    p.add_argument('--jobs', type=int, default=16)
    p.add_argument('--timeout', type=float, default=240, help='Per-compile limit in seconds.')
    p.add_argument('--repo', action='append', default=[], metavar='CORPUS=PATH')
    p.add_argument('--lake', type=Path, required=True)
    p.add_argument('--elan-home', type=Path)
    p.add_argument('--olean-cache', type=Path)
    p.add_argument('--list', action='store_true', help='Print the candidate counts per family and exit, without compiling.')
    args = p.parse_args()

    read = lambda path: [json.loads(line) for line in open(path) if line.strip()]
    proofs = {r['name']: r['proof'] for r in read(args.submission)}
    references = json.loads(args.references.read_text())
    repos = {}
    for spec in args.repo:
        corpus, path = spec.split('=', 1)
        repos.setdefault(corpus, []).append(Path(path))
    verifier = LeanVerifier(repos, args.lake, args.elan_home, args.timeout, olean_cache_root=args.olean_cache)
    args.out.mkdir(parents=True, exist_ok=True)
    pack = PACKS[args.category]
    for entry in read(args.benchmark):
        if entry['source'] != args.category or entry['name'] not in references:
            continue
        if args.names and not any(entry['name'].endswith(n) for n in args.names):
            continue
        body = proof_body(entry['statement'], proofs[entry['name']]).strip('\n')
        listed = {v for pair in entry.get('version_info', []) for v in pair}
        trees = [k for k, t in enumerate(repos.get(entry['source'], []))
                 if (t / 'lean-toolchain').read_text().strip().split(':')[-1] in listed]
        print(f'{entry["name"]} ({len(trees)} trees)', flush=True)
        if args.list:
            print('  ', {k: len(v) for k, v in moves(body, pack).items()}, 'schedulable', len(schedule(body, pack, {})), flush=True)
            continue
        Search(entry, references[entry['name']], verifier, trees, args.out, args.jobs, args.timeout).run(body, pack, args.minutes)
    print('CATEGORY SEARCH DONE', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
