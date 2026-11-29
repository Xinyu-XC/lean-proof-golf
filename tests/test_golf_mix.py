"""Our method (scripts/golf_mix.py) and its OpenRouter Messages transport against a local fake OpenRouter server,
fake Lean trees and real golf prompts: no model, no network, no key, no spend."""
import argparse
import json
import os
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

# The scheme reads WORK/repos.args: a work folder with one fake tree per (corpus, toolchain), listed out of order.
TREES = {'strata': ['v4.27.0', 'v4.31.0', 'v4.26.0'], 'cslib': ['v4.33.1', 'v4.34.1', 'v4.31.0', 'v4.30.0'],
         'physlib': ['v4.34.0', 'v4.34.1'], 'arklib': ['v4.31.0', 'v4.30.0', 'v4.33.1', 'v4.34.0'],
         'leanpool': ['v4.34.0', 'v4.35.0-rc3'], 'putnambench': ['v4.27.0', 'v4.26.0']}
_WORK = tempfile.TemporaryDirectory()
WORK = Path(_WORK.name)
REPOS = []
for _corpus, _versions in TREES.items():
    for _v in _versions:
        (WORK / 'trees' / f'{_corpus}_{_v}').mkdir(parents=True)
        (WORK / 'trees' / f'{_corpus}_{_v}' / 'lean-toolchain').write_text(f'leanprover/lean4:{_v}\n')
        REPOS += ['--repo', f'{_corpus}={WORK / "trees" / f"{_corpus}_{_v}"}']
(WORK / 'repos.args').write_text(' '.join(REPOS) + '\n')
os.environ['LRA_WORK'] = str(WORK)

from rma.models import ModelRequestError
from rma.reduction import openrouter_backend as orb
from rma.reduction.backend import Ledger
from rma.reduction.golf import GolfPipeline
from rma.reduction.lean import declaration
from tests.test_reduce_golf import ENTRY, START, Script, Verifier, reply

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from golf_mix import (CATEGORY_GOLF, DeltaMixScheme, DeltaOpenRouterBackend, golf_worker, newest_first, parse, parser,
                           profile_note, to_worker)

MODEL = 'openrouter:anthropic/claude-opus-5.5'
KEY = 'sk-or-test-SECRET-6'
PRICE = orb.PINNED_PRICES['anthropic/claude-opus-5.5']
USAGE = {'input_tokens': 10, 'cache_creation_input_tokens': 100, 'cache_read_input_tokens': 500, 'output_tokens': 50}
LIST_USD = (10 * 4 + 100 * 5 + 500 * .2 + 50 * 20) / 1e6
BEST = 'CURRENT BEST (promoted; L=5, H=9, score 50.000):\n```lean\nby simp\n```\n'


def prompt(pieces='', notes='n1', best=BEST, task='Focus: golf.\n', agent=0):
    """A turn prompt in golf.py's layout (prompt_for)."""
    return (task + '\nNOTES (all agents, all sessions):\n' + notes + '\n\n' + best + '\nTHIS SESSION SO FAR:\n'
            + (pieces or '(first turn)\n') + f'\nThis is agent {agent}. Budget: about US$2.00 left. Reply with a plan.')


def piece(n, asked, results):
    return f'--- turn {n}: you asked\n{asked}\n--- results\n{results}\n'


class Recorder(Script):
    """A scripted agent that takes the system prompt apart, as the API backends do, and records every call."""
    def __init__(self, replies):
        super().__init__(replies); self.seen = []

    def __call__(self, unit, prompt, system=None):
        self.seen.append((system, prompt))
        return Script.__call__(self, unit, prompt)


class FakeOpenRouter(unittest.TestCase):
    """A local server for POST /messages (the queued replies; an int is an HTTP error code), GET /key and /models."""
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.root = Path(self.temp.name)
        self.replies, self.bodies, self.headers = [], [], []
        test = self

        class Handler(BaseHTTPRequestHandler):
            def send(self, code, obj):
                data = json.dumps(obj).encode()
                self.send_response(code); self.send_header('content-length', str(len(data))); self.end_headers()
                self.wfile.write(data)

            def do_POST(self):
                test.bodies.append(json.loads(self.rfile.read(int(self.headers['content-length']))))
                test.headers.append((self.path, self.headers.get('Authorization')))
                r = test.replies.pop(0)
                self.send(r, {'error': {'code': r}}) if isinstance(r, int) else self.send(200, r)

            def do_GET(self):
                test.headers.append((self.path, self.headers.get('Authorization')))
                self.send(200, {'data': {'label': 'test'}} if self.path == '/key' else {'data': []})

            def log_message(self, *args):
                pass
        self.server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.saved = os.environ.get(orb.BASE_ENV)
        os.environ[orb.BASE_ENV] = f'http://127.0.0.1:{self.server.server_port}'

    def tearDown(self):
        self.server.shutdown(); self.server.server_close(); self.temp.cleanup()
        if self.saved is None:
            os.environ.pop(orb.BASE_ENV, None)
        else:
            os.environ[orb.BASE_ENV] = self.saved

    def backend(self, cap=3.0, cls=DeltaOpenRouterBackend, **kw):
        ledger = Ledger(self.root/'usage.jsonl', 100, 5.0, 20.0, scope_limit=cap)
        return cls(model=MODEL, ledger=ledger, artifacts=self.root/'api', key=KEY, price=PRICE, retry_poll=0, **kw).scoped('01')

    @staticmethod
    def ok(text, thinking='', cost=None):
        usage = dict(USAGE, **({'cost': cost} if cost is not None else {}))
        return {'id': 'msg-1', 'stop_reason': 'end_turn', 'usage': usage,
                'content': [{'type': 'thinking', 'thinking': thinking}, {'type': 'text', 'text': text}]}


class TransportTests(FakeOpenRouter):
    def test_the_request_goes_to_openrouter_messages_with_the_key_only_in_its_header(self):
        self.replies = [self.ok('A')]
        b = self.backend(cls=orb.OpenRouterMessagesBackend)
        self.assertEqual(b('golf.turn', 'hello', system='S', effort='medium'), 'A')
        body = self.bodies[0]
        self.assertEqual(self.headers[0], ('/messages', 'Bearer ' + KEY))
        self.assertEqual(body['model'], 'anthropic/claude-opus-5.5'); self.assertEqual(body['output_config'], {'effort': 'medium'})
        self.assertEqual(body['system'], [{'type': 'text', 'text': 'S', 'cache_control': {'type': 'ephemeral'}}])
        self.assertEqual(body['provider'], {'require_parameters': True}); self.assertNotIn('thinking', body)
        stored = ''.join(p.read_text() for p in self.root.rglob('*') if p.is_file())
        self.assertNotIn(KEY, stored)

    def test_a_reply_settles_to_the_higher_of_the_bill_and_the_list_price(self):
        self.replies = [self.ok('A', cost=0.5), self.ok('B', cost=0.0001), self.ok('C')]
        b = self.backend(cls=orb.OpenRouterMessagesBackend)
        for _ in range(3):
            b('golf.turn', 'x', system='S')
        settled = [e['reserved_usd'] for e in b.ledger.entries()]
        self.assertAlmostEqual(settled[0], 0.5); self.assertAlmostEqual(settled[1], LIST_USD); self.assertAlmostEqual(settled[2], LIST_USD)
        self.assertTrue(all(e['settled'] for e in b.ledger.entries()))

    def test_a_rate_limit_is_sent_again_unbilled_and_an_error_keeps_its_hold(self):
        self.replies = [429, self.ok('A'), 500]
        b = self.backend(cls=orb.OpenRouterMessagesBackend)
        self.assertEqual(b('golf.turn', 'x', system='S'), 'A')
        with self.assertRaises(ModelRequestError):
            b('golf.turn', 'x', system='S')
        first, second, third = b.ledger.entries()
        self.assertEqual((first['status'], first['reserved_usd']), ('rate_limited', 0.0))
        self.assertAlmostEqual(second['reserved_usd'], LIST_USD)
        self.assertEqual(third['status'], 'http_error'); self.assertGreater(third['reserved_usd'], 0.3)   # the full hold

    def test_the_worker_swaps_in_the_delta_backend(self):
        out = self.root/'stage_1'
        saved = orb.OpenRouterMessagesBackend
        try:
            os.environ[orb.KEY_ENV] = KEY
            self.assertEqual(golf_worker(['--delta-max-bytes', '77', 'reduce', '--probe', '--out', str(out)]), 0)
            self.assertTrue(issubclass(orb.OpenRouterMessagesBackend, DeltaOpenRouterBackend))
        finally:
            orb.OpenRouterMessagesBackend = saved
            os.environ.pop(orb.KEY_ENV, None)
        self.assertEqual(json.loads((out/'delta.json').read_text())['max_bytes'], 77)
        self.assertEqual(json.loads((out/'preflight.json').read_text())['reply'], 'no paid probe')


class DeltaTests(FakeOpenRouter):
    def two_turns(self, b, second, effort=None, first_reply='A1', thinking=''):
        self.replies = [self.ok(first_reply, thinking), self.ok('A2')]
        b('golf.turn', prompt(), system='S')
        b('golf.turn', second, system='S', effort=effort)
        return self.bodies

    def test_later_turns_send_only_what_is_new_and_no_earlier_thinking(self):
        first, second = self.two_turns(self.backend(), prompt(piece(1, 'A1', '[1] measure: ok L=4')), thinking='secret plan')
        self.assertEqual(first['messages'][0]['content'][0]['cache_control'], {'type': 'ephemeral'})
        self.assertEqual(len(second['messages']), 3)
        self.assertEqual(second['messages'][1], {'role': 'assistant', 'content': 'A1'})
        last = second['messages'][2]['content'][0]
        self.assertEqual(last['cache_control'], {'type': 'ephemeral'})
        self.assertTrue(last['text'].startswith('--- results of turn 1\n[1] measure: ok L=4'))
        self.assertIn('This is agent 0.', last['text']); self.assertNotIn('THIS SESSION SO FAR', last['text'])
        self.assertNotIn(BEST, last['text']); self.assertNotIn('secret plan', json.dumps(second['messages']))

    def test_a_changed_best_and_new_notes_are_sent_once(self):
        new_best = BEST.replace('by simp', 'by rfl')
        _, second = self.two_turns(self.backend(), prompt(piece(1, 'A1', 'r'), notes='n1\nn2', best=new_best))
        text = second['messages'][2]['content'][0]['text']
        self.assertIn('THE CURRENT BEST CHANGED', text); self.assertIn(new_best, text)
        self.assertIn('NEW NOTES:\nn2\n', text); self.assertNotIn('n1', text)

    def test_an_effort_change_starts_a_fresh_conversation(self):
        _, second = self.two_turns(self.backend(), prompt(piece(1, 'A1', 'r')), effort='medium')
        self.assertEqual(len(second['messages']), 1); self.assertIn('THIS SESSION SO FAR', second['messages'][0]['content'][0]['text'])
        self.assertEqual(second['output_config'], {'effort': 'medium'})

    def test_a_missing_turn_starts_a_fresh_conversation(self):
        _, second = self.two_turns(self.backend(), prompt(piece(1, 'A1', 'r') + piece(2, 'A?', 'r')))
        self.assertEqual(len(second['messages']), 1)

    def test_an_over_long_conversation_starts_again(self):
        _, second = self.two_turns(self.backend(max_bytes=50), prompt(piece(1, 'A1', 'r')))
        self.assertEqual(len(second['messages']), 1)

    def test_helper_calls_stay_single_messages(self):
        self.replies = [self.ok('filled')]
        self.backend()('golf.fill', 'close this hole', system='HELPER')
        self.assertEqual(self.bodies[0]['messages'], [{'role': 'user', 'content': 'close this hole'}])

    def test_the_hold_covers_the_whole_conversation(self):
        b = self.backend()
        _, second = self.two_turns(b, prompt(piece(1, 'A1', 'r')))
        text = '\n'.join([prompt(), 'A1', second['messages'][2]['content'][0]['text']])
        self.assertAlmostEqual(b.ledger.entries()[1]['estimate_usd'], (len(('S' + text).encode()) * 5.0 + 16000 * 20.0) / 1e6)

    def test_a_conversation_over_the_cap_falls_back_to_the_compact_prompt(self):
        b = self.backend(cap=0.06, fit_output=1000)
        _, second = self.two_turns(b, prompt(piece(1, 'x' * 40, 'r')), first_reply='x' * 20000)
        self.assertEqual(len(second['messages']), 1)            # the 20 kB reply no longer fits; golf's prompt does
        self.assertLessEqual(sum(e['reserved_usd'] for e in b.ledger.entries()), 0.06)

    def test_thinking_summaries_stay_in_the_response(self):
        b = self.backend(keep_thinking=True)
        first, second = self.two_turns(b, prompt(piece(1, 'A1', 'r')), thinking='plan one')
        self.assertEqual(first['thinking'], {'type': 'adaptive', 'display': 'summarized'})
        kept = [json.loads(p.read_text()).get('thinking') for p in sorted(self.root.glob('api/*/response.json'))]
        self.assertIn(['plan one'], kept); self.assertNotIn('plan one', json.dumps(second['messages']))

    def test_parse_reads_the_prompts_golf_really_builds(self):
        rec = Recorder([reply([{'tool': 'note', 'text': 'x'}])] * 2)
        GolfPipeline(self.root/'run', Verifier(self.root), rec, model='claude-cli:opus', agents=1, sessions=1,
                     turns=3).problem('01', ENTRY, declaration(ENTRY, START))
        parsed = [parse(p) for s, p in rec.seen]
        self.assertTrue(all(parsed)); self.assertTrue(parsed[0]['first'])
        self.assertEqual([p['turn'] for p in parsed], [0, 1, 2]); self.assertEqual({p['agent'] for p in parsed}, {0})
        self.assertTrue(all(p['best'].startswith('CURRENT BEST (promoted;') for p in parsed))
        self.assertIsNotNone(parsed[1]['results'])


class SchemeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def scheme(self, extra=(), names=None):
        """A scheme over one problem per category (or `names`: (name, category[, listed versions])), every version listed."""
        names = names or [(f'p{k}', c) for k, c in enumerate(TREES)]
        bench, start = self.root/'bench.jsonl', self.root/'start.jsonl'
        listed = lambda n: [{v: 'c0ffee'} for v in (n[2] if len(n) > 2 else TREES[n[1]])]
        bench.write_text(''.join(json.dumps({'name': n[0], 'source': n[1], 'statement': 'theorem x : True', 'version_info': listed(n)}) + '\n'
                                 for n in names))
        start.write_text(''.join(json.dumps({'name': n[0], 'proof': 'theorem x : True := trivial'}) + '\n' for n in names))
        args = parser().parse_args(['--benchmark', str(bench), '--start', str(start), '--out', str(self.root/'out'), *extra])
        return DeltaMixScheme(args), start

    @staticmethod
    def first_tree(words, corpus):
        return next(s for f, s in zip(words, words[1:]) if f == '--repo' and s.startswith(corpus + '=')).rsplit('_', 1)[1]

    def test_every_category_golfs_long_proofs_at_medium_on_openrouter(self):
        scheme, start = self.scheme()
        self.assertEqual(set(scheme.parts), set(TREES))
        for c, part in scheme.parts.items():
            command = part.model_command(1, start, 3.0)
            i = command.index('--golf-long-proof')
            self.assertEqual(command[i + 1:i + 3], ['2000', 'medium'], c); self.assertIn('--golf-worker', command)
            self.assertNotIn('--golf-effort-schedule', command)          # per-category effort is off by default
            self.assertEqual(command[command.index('--model') + 1], MODEL)
            self.assertEqual(command[command.index('--compliance') + 1], 'arena-closed'); self.assertIn('--chained-start', command)
            self.assertIn('--keep-thinking', command); self.assertEqual(command[command.index('--fit-output') + 1], '6000')

    def test_each_category_gets_its_foci_and_physlib_its_heartbeat_profile(self):
        scheme, start = self.scheme()
        for c, part in scheme.parts.items():
            command = part.model_command(1, start, 3.0)
            foci = command[command.index('--golf-foci') + 1]
            self.assertEqual(foci, CATEGORY_GOLF.get(c, ('speed,length,local',))[0], c)
            self.assertEqual('--golf-length-first' in command, c in ('cslib', 'putnambench'), c)   # scheme 4 has it already
            self.assertEqual('--golf-seed-notes' in command, c == 'physlib', c)
        self.assertEqual(scheme.parts['physlib'].model_command(3, start, 1.0, Path('stage_1_notes.json')).count('--golf-seed-notes'), 1)

    def test_without_tailoring_the_recipes_foci_stay(self):
        scheme, start = self.scheme(['--no-tailor'])
        for part in scheme.parts.values():
            command = part.model_command(1, start, 3.0)
            self.assertEqual(command[command.index('--golf-foci') + 1], 'speed,length,local'); self.assertNotIn('--golf-seed-notes', command)

    def test_keep_start_leaves_a_problem_ungolfed(self):
        scheme, _ = self.scheme(['--keep-start', 'pauli'], names=[('pauli', 'physlib'), ('cauchyBinet', 'physlib')])
        self.assertEqual(scheme.parts['physlib'].names, ['cauchyBinet'])
        scheme, _ = self.scheme(names=[('pauli', 'physlib'), ('cauchyBinet', 'physlib')])
        self.assertEqual(scheme.parts['physlib'].names, ['pauli', 'cauchyBinet'])

    def test_trees_go_newest_first_within_each_corpus_unless_one_is_put_first(self):
        ordered = newest_first(REPOS)
        self.assertEqual([s.rsplit('_', 1)[1] for s in ordered[1::2] if s.startswith('arklib=')], ['v4.34.0', 'v4.33.1', 'v4.31.0', 'v4.30.0'])
        self.assertEqual([s.split('=')[0] for s in ordered[1::2]], [s.split('=')[0] for s in REPOS[1::2]])   # corpora keep their order
        pinned = newest_first(REPOS, {'arklib': 'v4.31.0'})
        self.assertEqual([s.rsplit('_', 1)[1] for s in pinned[1::2] if s.startswith('arklib=')], ['v4.31.0', 'v4.34.0', 'v4.33.1', 'v4.30.0'])
        self.assertEqual(newest_first(ordered), ordered)

    def test_each_problem_is_measured_on_its_newest_listed_version(self):
        scheme, start = self.scheme(names=[('a1', 'arklib'), ('a2', 'arklib', ['v4.33.1', 'v4.31.0']), ('a3', 'arklib', ['v4.31.0']),
                                           ('c1', 'cslib', ['v4.34.1', 'v4.33.1'])])
        self.assertEqual(sorted(scheme.parts), ['arklib', 'arklib@v4.31.0', 'arklib@v4.33.1', 'cslib'])
        self.assertEqual([scheme.parts[k].names for k in ('arklib', 'arklib@v4.33.1', 'arklib@v4.31.0')], [['a1'], ['a2'], ['a3']])
        for key, version in [('arklib', 'v4.34.0'), ('arklib@v4.33.1', 'v4.33.1'), ('arklib@v4.31.0', 'v4.31.0'), ('cslib', 'v4.34.1')]:
            part = scheme.parts[key]
            self.assertEqual(self.first_tree(part.repos, part.category), version, key)
            command = part.model_command(1, start, 3.0)
            self.assertEqual(self.first_tree(command, part.category), version, key)        # what golf measures on
            self.assertEqual(part.args.out, self.root/'out'/key)
        self.assertEqual(scheme.repos, newest_first(REPOS))                              # the re-check: newest listed first

    def test_a_problem_with_no_tree_on_a_listed_version_is_refused(self):
        with self.assertRaisesRegex(SystemExit, 'no tree'):
            self.scheme(names=[('a9', 'arklib', ['v4.29.0'])])

    def test_tailoring_searches_after_strata_and_putnam(self):
        scheme, _ = self.scheme()
        for c, part in scheme.parts.items():
            self.assertEqual(part.STAGES[-1][1] == 'search', c in ('strata', 'putnambench', 'arklib'), c)   # arklib: scheme 3
        self.assertEqual([k for k, _ in scheme.parts['strata'].STAGES], [1, 2])
        plain, _ = self.scheme(['--no-tailor'])
        self.assertEqual([k for k, _ in plain.parts['strata'].STAGES], [1])
        listed, _ = self.scheme(['--trees-as-listed'])
        self.assertEqual(listed.repos, REPOS); self.assertTrue(all(p.repos == REPOS for p in listed.parts.values()))

    def test_the_plan_names_the_transport_and_the_sub_runs(self):
        scheme, _ = self.scheme(names=[('a1', 'arklib'), ('a3', 'arklib', ['v4.31.0'])])
        plan = scheme.plan()
        self.assertIn(MODEL, plan['transport']); self.assertIn('arklib@v4.31.0', plan['differs_from_scheme_5'][-1])
        self.assertEqual(plan['most_it_can_spend_usd'], 6.0)

    def test_the_profile_note_gives_the_floor_and_the_costliest_step(self):
        note = profile_note(42690, [('simp only [a, b]', 7844), ('decide +kernel', 41847)], 92765, 136440)
        self.assertIn('the statement alone costs 42690', note); self.assertIn('69%', note)
        self.assertLess(note.index('`decide +kernel` +41847'), note.index('`simp only [a, b]` +7844'))

    def test_the_worker_replaces_rma_reduce(self):
        self.assertEqual(to_worker(['taskset', 'py', '-m', 'rma', 'reduce', '--mode', 'golf'], 77),
                         ['taskset', 'py', 'scripts/golf_mix.py', '--golf-worker', '--delta-max-bytes', '77', 'reduce',
                          '--mode', 'golf'])


if __name__ == '__main__':
    unittest.main()
