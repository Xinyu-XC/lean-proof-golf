"""OpenRouter transport, provider-cost settlement and the arena-closed compliance gate, against a local fake
OpenRouter server: no network, no key, no spend."""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from rma.models import ModelRequestError
from rma.reduction.backend import BudgetExceeded, Ledger
from rma.reduction.golf import GolfPipeline
from rma.reduction.lean import declaration
from rma.reduction import openrouter_backend as orb
from rma.reduction.compliance import arena_closed
from tests.test_reduce_golf import ENTRY, START, Verifier, reply

MODEL = 'openrouter:anthropic/claude-opus-5.5'
KEY = 'sk-or-test-SECRET-123'
ROOT = Path(__file__).resolve().parents[1]


class Fake(BaseHTTPRequestHandler):
    """GET /models, GET /key, POST /chat/completions. `mode` picks the completion: ok, length, http500, nocost,
    pricey (bills more than the hold)."""
    mode, cost, posts, gets, text = 'ok', 0.21, [], [], 'OK'

    def log_message(self, *a):
        pass

    def send(self, code, obj):
        data = json.dumps(obj).encode()
        self.send_response(code); self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(data))); self.end_headers(); self.wfile.write(data)

    def do_GET(self):
        Fake.gets.append((self.path, self.headers.get('Authorization')))
        if self.path == '/models':
            return self.send(200, {'data': [{'id': 'anthropic/claude-opus-5.5', 'context_length': 1000000, 'pricing': {
                'prompt': '0.000004', 'completion': '0.00002', 'input_cache_read': '0.0000002',
                'input_cache_write': '0.000005'}}]})
        if self.path == '/key':
            return self.send(200, {'data': {'label': 'test', 'limit': None, 'usage': 0}})
        self.send(404, {})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        Fake.posts.append((body, self.headers.get('Authorization')))
        if Fake.mode == 'http500':
            return self.send(500, {'error': {'message': 'boom'}})
        usage = {'prompt_tokens': 1200, 'completion_tokens': 300, 'prompt_tokens_details': {'cached_tokens': 1000},
                 'completion_tokens_details': {'reasoning_tokens': 200}}
        if Fake.mode != 'nocost':
            usage['cost'] = 99.0 if Fake.mode == 'pricey' else Fake.cost
        finish = 'length' if Fake.mode == 'length' else 'stop'
        self.send(200, {'id': 'gen-1', 'model': body['model'], 'provider': 'Anthropic',
                        'choices': [{'finish_reason': finish, 'message': {'role': 'assistant', 'content': Fake.text}}],
                        'usage': usage})


class FakeServerCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(('127.0.0.1', 0), Fake)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.url = f'http://127.0.0.1:{cls.server.server_address[1]}'

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.root = Path(self.temp.name)
        self.env = {orb.BASE_ENV: self.url, orb.KEY_ENV: KEY}
        self.saved = {k: os.environ.get(k) for k in self.env}
        os.environ.update(self.env)
        Fake.mode, Fake.cost, Fake.text, Fake.posts, Fake.gets = 'ok', 0.21, 'OK', [], []

    def tearDown(self):
        for k, v in self.saved.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
        self.temp.cleanup()

    def backend(self, cap=3.0, limit=100.0, **kw):
        ledger = Ledger(self.root/'usage.jsonl', limit, 5.0, 20.0, scope_limit=cap)
        return orb.OpenRouterBackend(model=MODEL, ledger=ledger, artifacts=self.root/'api', key=KEY, **kw).scoped('01')


class TransportTests(FakeServerCase):
    def test_a_call_holds_an_upper_bound_then_settles_to_the_billed_cost(self):
        b = self.backend(max_output=1000)
        self.assertEqual(b('golf.turn', 'prompt', system='stable prefix'), 'OK')
        (e,) = b.ledger.entries()
        self.assertTrue(e['settled']); self.assertEqual(e['settled_by'], 'provider_cost')
        self.assertAlmostEqual(e['reserved_usd'], 0.21)
        hold = (len('stable prefixprompt') * 5.0 + 1000 * 20.0) / 1e6
        self.assertAlmostEqual(e['estimate_usd'], hold)
        self.assertEqual(e['scope'], '01'); self.assertEqual(e['response_id'], 'gen-1')

    def test_the_request_caches_the_system_prompt_and_asks_for_the_bill(self):
        self.backend(max_output=1000, effort='xhigh')('golf.turn', 'prompt', system='stable prefix')
        body, auth = Fake.posts[0]
        self.assertEqual(auth, 'Bearer ' + KEY)
        self.assertEqual(body['model'], 'anthropic/claude-opus-5.5')
        self.assertEqual(body['messages'][0]['content'][0]['cache_control'], {'type': 'ephemeral'})
        self.assertEqual(body['messages'][1], {'role': 'user', 'content': 'prompt'})
        self.assertEqual(body['max_tokens'], 1000); self.assertEqual(body['usage'], {'include': True})
        self.assertEqual(body['reasoning'], {'effort': 'high', 'exclude': True})

    def test_the_key_never_reaches_artifacts_or_the_ledger(self):
        self.backend()('golf.turn', 'prompt', system='s')
        for p in list((self.root/'api').rglob('*.json')) + [self.root/'usage.jsonl']:
            self.assertNotIn(KEY, p.read_text(), p)

    def test_an_http_error_keeps_the_hold_and_raises(self):
        Fake.mode = 'http500'
        b = self.backend(max_output=1000)
        with self.assertRaises(ModelRequestError):
            b('golf.turn', 'prompt')
        (e,) = b.ledger.entries()
        self.assertFalse(e.get('settled')); self.assertEqual(e['status'], 'http_error')
        self.assertAlmostEqual(e['reserved_usd'], (6*5.0 + 1000*20.0)/1e6)

    def test_a_truncated_reply_is_billed_but_returns_no_candidate(self):
        Fake.mode = 'length'
        b = self.backend()
        with self.assertRaises(ModelRequestError):
            b('golf.turn', 'prompt')
        self.assertAlmostEqual(b.ledger.reserved(), 0.21)

    def test_effort_fallback_steps_down_after_truncated_replies(self):
        Fake.mode = 'length'
        base = orb.OpenRouterBackend(model=MODEL, ledger=Ledger(self.root/'usage.jsonl', 100.0, 5.0, 20.0, scope_limit=3.0),
                                     artifacts=self.root/'api', key=KEY, effort_fallback=2)
        b = base.scoped('01')
        for k in range(3):
            with self.assertRaises(ModelRequestError):
                b('golf.turn', 'prompt')
        self.assertEqual([body['reasoning']['effort'] for body, _ in Fake.posts], ['high', 'high', 'medium'])
        self.assertEqual(base.effort, 'high'); self.assertEqual(base.scoped('02').effort, 'high')

    def test_a_missing_cost_keeps_the_hold(self):
        Fake.mode = 'nocost'
        b = self.backend(max_output=1000)
        b('golf.turn', 'prompt')
        (e,) = b.ledger.entries()
        self.assertFalse(e.get('settled')); self.assertAlmostEqual(e['reserved_usd'], (6*5.0 + 1000*20.0)/1e6)

    def test_a_bill_above_the_hold_is_recorded_not_hidden(self):
        Fake.mode = 'pricey'
        b = self.backend(limit=1000, cap=1000)
        b('golf.turn', 'prompt')
        (e,) = b.ledger.entries()
        self.assertEqual(e['reserved_usd'], 99.0); self.assertTrue(e['over_hold'])

    def test_the_cap_refuses_a_call_whose_hold_does_not_fit(self):
        b = self.backend(cap=0.05, max_output=16000)          # hold 0.32 > 0.05
        with self.assertRaises(BudgetExceeded):
            b('golf.turn', 'prompt')
        self.assertEqual(Fake.posts, [])

    def test_probe_buys_nothing(self):
        report = self.backend().probe()
        self.assertEqual(Fake.posts, [])
        self.assertEqual(report['pricing_usd_per_m']['plan_input'], 5.0)
        self.assertEqual(report['pricing_usd_per_m']['output'], 20.0)
        self.assertIn(('/key', 'Bearer ' + KEY), Fake.gets)


class CappedGolfTests(FakeServerCase):
    def test_a_golf_problem_stops_at_the_cap_and_its_bill_stays_under_it(self):
        Fake.cost = 0.9
        Fake.text = reply([{'tool': 'note', 'text': 'thinking'}])
        b = self.backend(cap=3.0, max_output=50000)       # hold ~1.0-1.1 per call, bill 0.9 (a bill never exceeds its hold)
        pipe = GolfPipeline(self.root/'run', Verifier(self.root), b, model=MODEL, agents=1, sessions=2, turns=6,
                            stagger=0, candidate_format='patch')
        result = pipe.problem('01', ENTRY, declaration(ENTRY, START))
        self.assertEqual(result['stop_reason'], 'budget_exhausted')
        spent = sum(e['reserved_usd'] for e in b.ledger.entries() if e['scope'] == '01')
        self.assertAlmostEqual(spent, 2.7)                 # 3 calls billed 0.9; a 4th hold would pass 3.0
        self.assertEqual(len(Fake.posts), 3)


def args_for(root, **over):
    a = argparse.Namespace(model=MODEL, critic_model=None, solver_model=None, meeting_model=None, revise_model=None,
                           per_problem_usd=3.0, budget_usd=3.0, ledger=None, input_rate=None, output_rate=None,
                           golf_memory=root/'out'/'golf_memory', playbook=None, knowledge=None, hints=None,
                           baseline_results=None, max_output_tokens=16000, effort='high')
    for k, v in over.items():
        setattr(a, k, v)
    return a


class ComplianceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.root = Path(self.temp.name)
        self.out = self.root/'out'; self.out.mkdir()
        self.saved = os.environ.pop(orb.BASE_ENV, None)

    def tearDown(self):
        if self.saved is not None:
            os.environ[orb.BASE_ENV] = self.saved
        self.temp.cleanup()

    def check(self, base=None, **over):
        base = base or {ENTRY['name']: ENTRY['src']}
        return arena_closed(args_for(self.root, **over), [ENTRY], [ENTRY], base, self.out.resolve())

    def test_a_compliant_run_is_recorded(self):
        record = self.check()
        self.assertEqual(record['per_problem_cap_usd'], 3.0); self.assertEqual(record['models'], [MODEL])
        self.assertTrue(record['fresh_start']); self.assertEqual(len(record['code_sha256']), 64)

    def test_each_broken_rule_is_named(self):
        cases = [('openrouter', dict(model='claude-cli:opus')), ('--per-problem-usd', dict(per_problem_usd=3.5)),
                 ('--budget-usd', dict(budget_usd=6.0)), ('ledger', dict(ledger=self.root/'elsewhere.jsonl')),
                 ('--input-rate', dict(input_rate=0.1)), ('--golf-memory', dict(golf_memory=self.root/'old_memory')),
                 ('--playbook', dict(playbook=self.root/'old.jsonl')),
                 ('--baseline-results', dict(baseline_results='x.json')), ('--knowledge', dict(knowledge='k.json')),
                 ('openrouter', dict(solver_model='gpt-6'))]
        for word, over in cases:
            with self.subTest(word=word, over=over):
                with self.assertRaises(ValueError) as ctx:
                    self.check(**over)
                self.assertIn(word, str(ctx.exception))

    def test_the_start_must_be_the_benchmarks_own_proof(self):
        with self.assertRaisesRegex(ValueError, 'own proofs'):
            self.check(base={ENTRY['name']: 'theorem demo : True := by trivial'})

    def test_a_chained_start_is_allowed_and_recorded(self):
        record = self.check(base={ENTRY['name']: 'theorem demo : True := by trivial'}, chained_start=True)
        self.assertEqual(record['start'], 'an earlier stage of the same scheme'); self.assertTrue(record['submittable'])

    def test_a_fresh_run_refuses_a_non_empty_memory(self):
        (self.out/'golf_memory').mkdir(); (self.out/'golf_memory'/'x.json').write_text('{}')
        with self.assertRaisesRegex(ValueError, 'empty'):
            self.check()
        (self.out/'inputs.json').write_text('{}')      # a resume continues the run's own memory
        self.assertFalse(self.check()['fresh_start'])

    def test_a_test_endpoint_needs_an_explicit_opt_in(self):
        os.environ[orb.BASE_ENV] = 'http://127.0.0.1:9'
        try:
            with self.assertRaisesRegex(ValueError, 'base URL'):
                self.check()
            os.environ['RMA_ALLOW_TEST_ENDPOINT'] = '1'
            self.assertTrue(self.check()['test_endpoint'])
        finally:
            os.environ.pop(orb.BASE_ENV); os.environ.pop('RMA_ALLOW_TEST_ENDPOINT', None)


FIXTURES = all((ROOT/'tests/data'/name).is_file() for name in ('benchmark.jsonl', 'original_submission.jsonl'))


@unittest.skipUnless(FIXTURES, 'needs tests/data, which is not redistributed (README.md, "Tests")')
class CliDryRunTests(FakeServerCase):
    def run_cli(self, *extra, baseline='tests/data/original_submission.jsonl'):
        repos = []
        for corpus in ('strata', 'physlib', 'cslib', 'arklib', 'putnambench'):
            d = self.root/corpus; d.mkdir(exist_ok=True); (d/'lean-toolchain').write_text('leanprover/lean4:v4.32.0\n')
            repos += ['--repo', f'{corpus}={d}']
        env = dict(os.environ, RMA_ALLOW_TEST_ENDPOINT='1')
        return subprocess.run([sys.executable, '-m', 'rma', 'reduce', '--mode', 'golf', '--benchmark',
                               'tests/data/benchmark.jsonl', '--baseline', baseline, *repos, '--lake', '/bin/true',
                               '--out', str(self.root/'out'), '--model', MODEL, '--golf-memory',
                               str(self.root/'out'/'golf_memory'), '--compliance', 'arena-closed', '--dry-run', *extra],
                              cwd=ROOT, env=env, capture_output=True, text=True)

    def test_dry_run_records_compliance_and_live_prices(self):
        p = self.run_cli('--per-problem-usd', '3', '--budget-usd', '45')
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        plan = json.loads((self.root/'out'/'plan.json').read_text())
        self.assertEqual(plan['compliance']['per_problem_cap_usd'], 3.0)
        self.assertEqual(plan['budget']['planning_rates_usd_per_m'][MODEL], [5.0, 20.0])
        self.assertTrue((self.root/'out'/'compliance.json').is_file())

    def test_dry_run_refuses_an_over_cap_plan(self):
        p = self.run_cli('--per-problem-usd', '5', '--budget-usd', '45')
        self.assertNotEqual(p.stdout.find('not a compliant'), -1, p.stdout + p.stderr)
        self.assertFalse((self.root/'out'/'plan.json').exists())

    def test_dry_run_refuses_a_golfed_start(self):
        golfed = self.root/'golfed.jsonl'
        rows = [json.loads(l) for l in (ROOT/'tests/data/original_submission.jsonl').read_text().splitlines() if l.strip()]
        rows[0]['proof'] = rows[0]['proof'].rstrip() + '\n  all_goals trivial\n'
        golfed.write_text(''.join(json.dumps(r) + '\n' for r in rows))
        p = self.run_cli('--per-problem-usd', '3', '--budget-usd', '45', baseline=str(golfed))
        self.assertIn('own proofs', p.stdout)


if __name__ == '__main__':
    unittest.main()
