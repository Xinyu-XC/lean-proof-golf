"""`rma reduce --mode golf`: tool-using golf agents driven by the harness."""
import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from rma.reduction.backend import BudgetExceeded
from rma.reduction.golf import FOCI, GolfPipeline, foci_for, parse_reply, playbook_for
from rma.reduction.lean import Measurement, declaration, extract_body
from rma.reduction.score import arena_tokens

ENTRY = {'name': 'demo', 'source': 'demo', 'statement': 'theorem demo : True',
         'src': 'theorem demo : True := by\n  have h : True := True.intro\n  exact h\n',
         'version_info': [['v4.32.0', 'v4.31.0']]}
START = 'by\n  have h : True := True.intro\n  exact h\n'


class Verifier:
    """Two local trees (v4.32.0 measured, v4.31.0 checked). `fail` never compiles; `new` fails on v4.31.0;
    a probe reports a `Try this:` suggestion; heartbeats are 10 per token."""
    def __init__(self, root):
        self.repos = {'demo': [root/'a', root/'b']}
        for d, v in zip(self.repos['demo'], ('v4.32.0', 'v4.31.0')):
            d.mkdir(); (d/'lean-toolchain').write_text(f'leanprover/lean4:{v}\n')
        self.calls = []

    def verify(self, entry, body, measure=True, version=0, timeout=None, messages=False, probe=False):
        body = extract_body(body, probe=probe)
        self.calls.append((body, measure, version, probe))
        code = declaration(entry, body)
        ok = 'fail' not in body and not probe and not ('new' in body and version == 1)
        tokens = arena_tokens(body)
        msgs = [{'rel_line': 1, 'line': 1, 'col': 0, 'severity': 'information', 'kind': '',
                 'text': 'Try this: exact trivial'}] if probe else []
        return Measurement(ok, 10*tokens if measure else None, tokens, 0 if ok else 1, [], 'log', 'test',
                           hashlib.sha256(code.encode()).hexdigest(), measure,
                           [] if ok else [{'rel_line': 1, 'col': 0, 'severity': 'error', 'message': 'boom'}],
                           0, tokens, [], True, 0.1, False, msgs)


class Script:
    """A scripted agent: one reply per turn, recording the prompts it was shown."""
    model, max_output, scope = 'claude-cli:opus', 1000, None

    def __init__(self, replies):
        self.replies, self.prompts = list(replies), []

    def __call__(self, unit, prompt):
        self.prompts.append(prompt)
        return self.replies.pop(0) if self.replies else '```json\n{"actions":[{"tool":"done","summary":"x"}]}\n```'


def reply(actions, *bodies):
    return ('plan\n```json\n' + json.dumps({'actions': actions}) + '\n```\n'
            + ''.join(f'```lean\n{b}\n```\n' for b in bodies))


class GolfTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def run_golf(self, script, **kw):
        kw.setdefault('agents', 1); kw.setdefault('sessions', 1); kw.setdefault('turns', 4)
        pipe = GolfPipeline(self.root/'run', Verifier(self.root), script, model='claude-cli:opus', **kw)
        return pipe, pipe.problem('01', ENTRY, declaration(ENTRY, START))

    def test_parse_reply_reads_actions_and_lean_blocks(self):
        actions, blocks = parse_reply(reply([{'tool': 'measure', 'body': '@1'}], 'by trivial'))
        self.assertEqual(actions, [{'tool': 'measure', 'body': '@1'}]); self.assertEqual(blocks, ['by trivial\n'])
        with self.assertRaises(ValueError):
            parse_reply('no json here')

    def test_measured_improvement_is_gated_and_promoted(self):
        script = Script([reply([{'tool': 'measure', 'body': '@1'}, {'tool': 'measure', 'body': '@2'}],
                               'by fail', 'by trivial'),
                         reply([{'tool': 'done', 'summary': 'ok'}])])
        _, result = self.run_golf(script)
        self.assertTrue(result['improved'])
        self.assertEqual(result['proof'], declaration(ENTRY, 'by trivial\n'))
        self.assertIn('PROMOTED', script.prompts[1])      # the agent sees the promotion in its next turn
        self.assertIn('FAILED', script.prompts[1])
        self.assertIn('by trivial', script.prompts[1].split('CURRENT BEST')[1])

    def test_a_candidate_failing_another_listed_version_is_not_promoted(self):
        script = Script([reply([{'tool': 'measure', 'body': '@1'}], 'by new_trivial')])
        _, result = self.run_golf(script, turns=2)
        self.assertFalse(result['improved'])
        self.assertIn("NOT promoted: fails on ['v4.31.0']", script.prompts[1])

    def test_probe_admits_search_tactics_and_returns_suggestions(self):
        script = Script([reply([{'tool': 'probe', 'body': '@1'}], 'by exact?')])
        self.run_golf(script, turns=2)
        self.assertIn('Try this: exact trivial', script.prompts[1])
        with self.assertRaises(ValueError):
            extract_body('by exact?')                        # never in a candidate

    def test_term_mode_body_is_admitted(self):
        self.assertEqual(extract_body('True.intro'), 'True.intro\n')

    def test_notes_survive_into_the_next_session(self):
        script = Script([reply([{'tool': 'note', 'text': 'grind is too slow here'}, {'tool': 'done', 'summary': ''}]),
                         reply([{'tool': 'done', 'summary': ''}])])
        self.run_golf(script, sessions=2)
        self.assertIn('grind is too slow here', script.prompts[1])
        self.assertIn('session 2/2', script.prompts[1])

    def test_resume_skips_finished_sessions(self):
        script = Script([reply([{'tool': 'measure', 'body': '@1'}, {'tool': 'done', 'summary': ''}], 'by trivial')])
        self.run_golf(script)
        again = Script([]); (self.root/'x').mkdir()
        pipe = GolfPipeline(self.root/'run', Verifier(self.root/'x'), again, model='claude-cli:opus',
                            agents=1, sessions=1, turns=4)
        result = pipe.problem('01', ENTRY, declaration(ENTRY, START), resume=True)
        self.assertEqual(again.prompts, [])
        self.assertTrue(result['improved'])

    def test_lessons_are_leave_one_out(self):
        self.assertNotIn('fun_induction', playbook_for('CallElimCorrect.substOldPostSubset'))
        self.assertIn('fun_induction', playbook_for('Core.InitsUpdatesComm'))

    def test_foci_follow_the_remaining_points(self):
        self.assertEqual(foci_for(3, 10.0, 8.0), list(FOCI[:3]))           # heartbeats worth profiling
        self.assertEqual(foci_for(3, 11.0, 1.9), [FOCI[0], FOCI[1], FOCI[3]])  # length holds the points
        self.assertEqual(len(set(foci_for(4, 10.0, 8.0))), 4)

    def test_staggered_agents_wait_for_the_first_call(self):
        import threading
        class Ordered(Script):
            def __call__(self, unit, prompt):
                self.order = getattr(self, 'order', []) + [threading.current_thread().name]
                return super().__call__(unit, prompt)
        script = Ordered([])
        pipe = GolfPipeline(self.root/'run', Verifier(self.root), script, model='claude-cli:opus',
                            agents=3, sessions=1, turns=1, stagger=30)
        import time; t = time.time()
        pipe.problem('01', ENTRY, declaration(ENTRY, START))
        self.assertEqual(len(script.prompts), 3); self.assertLess(time.time() - t, 20)
        self.assertIn('agent 0,', script.prompts[0])

    def test_fill_hands_each_hole_to_a_helper_and_measures_the_filled_proof(self):
        class Holes(Verifier):
            def verify(self, entry, body, **kw):
                m = super().verify(entry, body, **kw)
                if kw.get('probe'):
                    text = extract_body(body, probe=True)
                    m.messages = ([{'rel_line': 2, 'line': 2, 'col': 2, 'severity': 'error', 'kind': '',
                                    'text': 'unsolved goals\n⊢ True'}] if 'done' in text else
                                  [{'rel_line': 2, 'line': 2, 'col': 2, 'severity': 'error', 'kind': '',
                                    'text': 'unknown tactic'}] if 'bad' in text else [])
                return m
        script = Script([reply([{'tool': 'fill', 'body': '@1'}], 'by\n  sorry'),
                         '```lean\nbad\n```\n```lean\ntrivial\n```'])
        pipe = GolfPipeline(self.root/'run', Holes(self.root), script, model='claude-cli:opus',
                            agents=1, sessions=1, turns=2, foci=['rewrite'])
        result = pipe.problem('01', ENTRY, declaration(ENTRY, START))
        state = json.loads((self.root/'run/problems/01/state.json').read_text())
        self.assertEqual(state['best_body'].strip(), 'by\n  trivial')
        self.assertIn('GOAL at «HOLE 1»', script.prompts[1]); self.assertIn('⊢ True', script.prompts[1])
        self.assertIn('REWRITE', script.prompts[0])
        self.assertIn('PROMOTED', script.prompts[2])

    def test_fill_shows_the_agent_the_whole_goal_of_a_hole_left_open(self):
        goal = '⊢ ' + ' ∧ '.join(f'p{k} = p{k}' for k in range(120))       # ~1.4K chars, past the 300-char clip
        class Holes(Verifier):
            def verify(self, entry, body, **kw):
                m = super().verify(entry, body, **kw)
                if kw.get('probe'):
                    text = extract_body(body, probe=True)
                    m.messages = ([{'rel_line': 2, 'line': 2, 'col': 2, 'severity': 'error', 'kind': '',
                                    'text': 'unsolved goals\n' + goal}] if 'done' in text else
                                  [{'rel_line': 2, 'line': 2, 'col': 2, 'severity': 'error', 'kind': '',
                                    'text': 'unknown tactic'}] if 'bad' in text else [])
                return m
        script = Script([reply([{'tool': 'fill', 'body': '@1'}], 'by\n  sorry'), '```lean\nbad\n```'])
        pipe = GolfPipeline(self.root/'run', Holes(self.root), script, model='claude-cli:opus',
                            agents=1, sessions=1, turns=2, foci=['rewrite'])
        pipe.problem('01', ENTRY, declaration(ENTRY, START))
        self.assertIn('1 hole(s) still open', script.prompts[2])
        self.assertIn(goal[-60:], script.prompts[2])

    def test_fill_keeps_the_closer_with_the_best_score_not_the_shortest(self):
        class Holes(Verifier):
            def verify(self, entry, body, **kw):
                m = super().verify(entry, body, **kw)
                text = extract_body(body, probe=bool(kw.get('probe')))
                if m.heartbeats and 'grind' in text:
                    m.heartbeats = 100000             # short but expensive
                if kw.get('probe'):
                    m.messages = ([{'rel_line': 2, 'line': 2, 'col': 2, 'severity': 'error', 'kind': '',
                                    'text': 'unsolved goals\n⊢ True'}] if 'done' in text else [])
                return m
        script = Script([reply([{'tool': 'fill', 'body': '@1'}], 'by\n  sorry'),
                         '```lean\ngrind\n```\n```lean\nexact True.intro\n```'])
        pipe = GolfPipeline(self.root/'run', Holes(self.root), script, model='claude-cli:opus',
                            agents=1, sessions=1, turns=2, foci=['speed'])
        pipe.problem('01', ENTRY, declaration(ENTRY, START))
        state = json.loads((self.root/'run/problems/01/state.json').read_text())
        self.assertEqual(state['best_body'].strip(), 'by\n  exact True.intro')
        self.assertIn('HEARTBEATS of the current best', script.prompts[0])
        self.assertIn('(H=100000)', script.prompts[2])

    def test_unknown_focus_is_rejected(self):
        with self.assertRaises(ValueError):
            GolfPipeline(self.root/'run', Verifier(self.root), Script([]), model='claude-cli:opus', foci=['nope'])

    def test_stable_prefix_goes_to_the_system_prompt_when_the_backend_takes_one(self):
        class WithSystem(Script):
            def __call__(self, unit, prompt, system=None):
                self.systems = getattr(self, 'systems', []) + [system]
                return super().__call__(unit, prompt)
        script = WithSystem([reply([{'tool': 'done', 'summary': ''}])])
        self.run_golf(script)
        self.assertIn('TOOLS', script.systems[0]); self.assertNotIn('TOOLS', script.prompts[0])
        self.assertIn('CURRENT BEST', script.prompts[0])

    def test_budget_refusal_with_nothing_in_flight_stops_the_problem(self):
        class Broke(Script):
            def __call__(self, unit, prompt):
                raise BudgetExceeded('cap')
        _, result = self.run_golf(Broke([]), agents=2, sessions=2)
        self.assertEqual(result['stop_reason'], 'budget_exhausted')



class Efforts(Script):
    """A scripted agent with per-problem views (as the API backends have), recording the effort of every call."""
    effort = 'high'

    def __init__(self, replies):
        super().__init__(replies); self.efforts = []

    def scoped(self, scope):
        return copy.copy(self)

    def __call__(self, unit, prompt):
        self.efforts.append(self.effort)
        return super().__call__(unit, prompt)


class GolfLongProofTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def efforts(self, long_proof):
        script = Efforts([])
        pipe = GolfPipeline(self.root/'run', Verifier(self.root), script, model='claude-cli:opus', agents=1, sessions=1,
                            turns=2, long_proof=long_proof)
        pipe.problem('01', ENTRY, declaration(ENTRY, START))
        return script

    def test_a_long_start_proof_is_golfed_at_the_long_proof_effort(self):
        script = self.efforts((1, 'medium'))
        self.assertTrue(script.efforts); self.assertEqual(set(script.efforts), {'medium'})
        self.assertEqual(script.effort, 'high')          # the shared backend keeps --effort for the other problems

    def test_a_shorter_start_proof_keeps_the_effort(self):
        self.assertEqual(set(self.efforts((10**6, 'medium')).efforts), {'high'})

    def test_an_unknown_effort_is_refused(self):
        with self.assertRaises(ValueError):
            GolfPipeline(self.root/'run', Verifier(self.root), Efforts([]), model='claude-cli:opus', long_proof=(1, 'fast'))


class ScheduledEfforts(Efforts):
    """Efforts with a per-call effort, as the sim backends take it."""
    def __call__(self, unit, prompt, effort=None):
        self.efforts.append(effort or self.effort)
        return Script.__call__(self, unit, prompt)


class GolfEffortScheduleTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def efforts(self, **kw):
        script = ScheduledEfforts([reply([{'tool': 'note', 'text': 'x'}])] * 3)
        GolfPipeline(self.root/'run', Verifier(self.root), script, model='claude-cli:opus', agents=1, sessions=1,
                     turns=4, **kw).problem('01', ENTRY, declaration(ENTRY, START))
        return script.efforts

    def test_each_turn_takes_its_scheduled_effort_and_the_last_repeats(self):
        self.assertEqual(self.efforts(effort_schedule=('high', 'medium')), ['high', 'medium', 'medium', 'medium'])

    def test_a_long_proof_keeps_its_effort_on_every_turn(self):
        self.assertEqual(set(self.efforts(effort_schedule=('high', 'low'), long_proof=(1, 'medium'))), {'medium'})

    def test_without_a_schedule_every_turn_is_at_the_backend_effort(self):
        self.assertEqual(set(self.efforts()), {'high'})

    def test_an_unknown_effort_in_the_schedule_is_refused(self):
        with self.assertRaises(ValueError):
            GolfPipeline(self.root/'run', Verifier(self.root), Efforts([]), model='claude-cli:opus', effort_schedule=('fast',))

    def test_a_backend_without_a_per_call_effort_is_refused(self):
        with self.assertRaises(ValueError):
            GolfPipeline(self.root/'run', Verifier(self.root), Efforts([]), model='claude-cli:opus', agents=1, sessions=1,
                         turns=2, effort_schedule=('medium',)).problem('01', ENTRY, declaration(ENTRY, START))


class GolfLengthFirstTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def prompts(self, **kw):
        script = Script([])
        GolfPipeline(self.root/'run', Verifier(self.root), script, model='claude-cli:opus', agents=1, sessions=1,
                     turns=2, **kw).problem('01', ENTRY, declaration(ENTRY, START))
        return script.prompts

    def test_length_first_puts_length_before_heartbeats_in_every_prompt(self):
        prompts = self.prompts(length_first=True)
        self.assertTrue(prompts)
        for p in prompts:
            self.assertIn('PRIORITY FOR THIS RUN: the SHORTEST proof', p); self.assertIn('LENGTH FIRST:', p)

    def test_without_length_first_the_prompt_is_unchanged(self):
        for p in self.prompts():
            self.assertNotIn('SHORTEST proof', p); self.assertNotIn('LENGTH FIRST', p)


class GolfMemoryTests(unittest.TestCase):
    """rma/reduction/memory.py: what one run learns is stored per theorem and reused by the next."""
    setUp, tearDown = GolfTests.setUp, GolfTests.tearDown

    def run_with(self, script, memory, run='run', **kw):
        from rma.reduction.memory import GolfMemory
        kw.setdefault('agents', 1); kw.setdefault('sessions', 1); kw.setdefault('turns', 3)
        verifier = Verifier(self.root/run); (self.root/run/'out').mkdir(parents=True, exist_ok=True)
        pipe = GolfPipeline(self.root/run/'out', verifier, script, model='claude-cli:opus',
                            memory=GolfMemory(memory), **kw)
        return verifier, pipe.problem('01', ENTRY, declaration(ENTRY, START))

    def first_run(self, memory):
        script = Script([reply([{'tool': 'measure', 'body': '@1'}, {'tool': 'measure', 'body': '@2'},
                                {'tool': 'note', 'text': 'grind costs 900 hb here'}], 'by fail', 'by trivial'),
                         reply([{'tool': 'done', 'summary': ''}])])
        (self.root/'r1').mkdir()
        return self.run_with(script, memory, run='r1')

    def test_a_run_stores_measures_notes_wins_and_a_summary(self):
        from rma.reduction.memory import GolfMemory
        self.first_run(self.root/'mem')
        rec = GolfMemory(self.root/'mem').load('demo')
        self.assertEqual(sorted(t['ok'] for t in rec['tried'].values()), [False, True])
        self.assertEqual([n['text'] for n in rec['notes']], ['grind costs 900 hb here'])
        self.assertEqual(len(rec['wins']), 1); self.assertEqual(rec['wins'][0]['after'], 'by trivial')
        self.assertEqual(rec['wins'][0]['plan'], 'plan')
        self.assertIn('summary', rec['reports'][0]['source'])

    def test_the_next_run_sees_the_memory_and_does_not_recompile_known_failures(self):
        self.first_run(self.root/'mem')
        script = Script([reply([{'tool': 'measure', 'body': '@1'}, {'tool': 'measure', 'body': '@2'}],
                               'by fail', 'by trivial')])
        (self.root/'r2').mkdir()
        verifier, result = self.run_with(script, self.root/'mem', run='r2', turns=2)
        first = script.prompts[0]
        self.assertIn('MEMORY of this theorem', first); self.assertIn('grind costs 900 hb here', first)
        self.assertIn('FAILED in an earlier run', script.prompts[1])
        self.assertNotIn('by fail\n', [c[0] for c in verifier.calls])        # answered from memory, no compile
        self.assertTrue(result['improved'])            # a stored winner is re-measured, gated and promoted again

    def test_leave_one_out_hides_the_theorems_own_memory(self):
        self.first_run(self.root/'mem')
        script = Script([]); (self.root/'r3').mkdir()
        self.run_with(script, self.root/'mem', run='r3', turns=1, loo=True)
        self.assertNotIn('grind costs 900 hb here', script.prompts[0])
        self.assertNotIn('MEMORY of this theorem', script.prompts[0])

    def test_wins_on_other_theorems_become_worked_examples(self):
        from rma.reduction.memory import GolfMemory
        mem = GolfMemory(self.root/'mem')
        mem.add_win('other', 'by\n  grind', 'by\n  exact foo', before_LH=[5, 900], after_LH=[4, 30], gain=1.5)
        mem.add_lesson('Try `exact foo` before grind.', ['other'])
        text = mem.render('demo', 'by trivial', lambda L, H: 0.0)
        self.assertIn('`other` +1.50 points', text); self.assertIn('exact foo', text)
        self.assertIn('Try `exact foo` before grind.', playbook_for('demo', mem.lessons()))
        self.assertNotIn('Try `exact foo`', playbook_for('other', mem.lessons(), loo=True))


class GolfPatchFormatTests(unittest.TestCase):
    """--golf-candidate-format patch (RADA v1): candidates as anchored edits of the shown best."""
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def run_golf(self, script, **kw):
        kw.setdefault('agents', 1); kw.setdefault('sessions', 1); kw.setdefault('turns', 3)
        base = Path(tempfile.mkdtemp(dir=self.root))      # one verifier tree and run per call
        pipe = GolfPipeline(base/'run', Verifier(base), script, model='claude-cli:opus', **kw)
        return pipe, pipe.problem('01', ENTRY, declaration(ENTRY, START))

    @staticmethod
    def patch_reply(actions, *patches):
        return ('plan\n```json\n' + json.dumps({'actions': actions}) + '\n```\n'
                + ''.join('```patch\n' + json.dumps(p) + '\n```\n' for p in patches))

    def test_apply_patches_anchors_each_edit_once(self):
        from rma.reduction.golf import apply_patches
        self.assertEqual(apply_patches('a b c', json.dumps([{'replaced_text': 'b', 'replacement': 'B'},
                                                            {'replaced_text': 'B c', 'replacement': 'x'}])), 'a x')
        self.assertEqual(apply_patches('a b', json.dumps({'replaced_text': 'b', 'replacement': ''})), 'a ')
        for bad in ('[{', json.dumps([]), json.dumps([{'replaced_text': 'z', 'replacement': 'y'}]),
                    json.dumps([{'replaced_text': 'a', 'replacement': 1}])):
            with self.assertRaises(ValueError):
                apply_patches('a a b', bad)
        with self.assertRaisesRegex(ValueError, 'occurs 2 times'):
            apply_patches('a a b', json.dumps([{'replaced_text': 'a', 'replacement': 'c'}]))

    def test_parse_patch_reply_numbers_lean_and_patch_blocks_together(self):
        from rma.reduction.golf import BadPatch, parse_patch_reply
        text = (self.patch_reply([{'tool': 'measure', 'body': '@1'}],
                                 [{'replaced_text': 'exact h', 'replacement': 'trivial'}])
                + '```lean\nby trivial\n```\n' + '```patch\n[{"replaced_text": "nope", "replacement": "x"}]\n```\n')
        actions, blocks = parse_patch_reply(text, START)
        self.assertEqual(actions, [{'tool': 'measure', 'body': '@1'}])
        self.assertEqual(blocks[0], START.rstrip().replace('exact h', 'trivial') + '\n')
        self.assertEqual(blocks[1], 'by trivial\n')
        self.assertIsInstance(blocks[2], BadPatch)
        self.assertIn('occurs 0 times', blocks[2])

    def test_lean_format_keeps_golfs_prompt_and_patch_format_swaps_only_the_contract(self):
        from rma.reduction.golf import BRIEF, TOOLS_LEAN, TOOLS_PATCH
        self.assertEqual(BRIEF.count(TOOLS_LEAN), 1)
        lean = Script([]); self.run_golf(lean, turns=1)
        patch = Script([]); self.run_golf(patch, turns=1, candidate_format='patch')
        self.assertIn(TOOLS_LEAN, lean.prompts[0]); self.assertNotIn('```patch block', lean.prompts[0])
        self.assertTrue(lean.prompts[0].endswith('then the ```lean blocks.'))
        self.assertIn(TOOLS_PATCH, patch.prompts[0]); self.assertNotIn(TOOLS_LEAN, patch.prompts[0])
        self.assertTrue(patch.prompts[0].endswith('then the candidate blocks.'))
        self.assertEqual(patch.prompts[0].replace(TOOLS_PATCH, TOOLS_LEAN).replace('candidate blocks.', '```lean blocks.'),
                         lean.prompts[0])

    def test_a_patch_candidate_is_measured_gated_and_promoted(self):
        script = Script([self.patch_reply([{'tool': 'measure', 'body': '@1'}],
                                          [{'replaced_text': 'have h : True := True.intro\n  exact h',
                                            'replacement': 'trivial'}])])
        _, result = self.run_golf(script, candidate_format='patch')
        self.assertTrue(result['improved'])
        self.assertEqual(result['proof'], declaration(ENTRY, 'by\n  trivial\n'))
        self.assertIn('PROMOTED', script.prompts[1])
        self.assertIn('by\n  trivial', script.prompts[1].split('CURRENT BEST (promoted')[1])

    def test_a_patch_that_does_not_apply_is_rejected_with_its_reason(self):
        script = Script([self.patch_reply([{'tool': 'measure', 'body': '@1'}],
                                          [{'replaced_text': 'not in the proof', 'replacement': 'x'}])])
        _, result = self.run_golf(script, candidate_format='patch', turns=2)
        self.assertFalse(result['improved'])
        self.assertIn('rejected: patch block did not apply: patch 1: its replaced_text occurs 0 times', script.prompts[1])

    def test_unknown_candidate_format_is_rejected(self):
        with self.assertRaises(ValueError):
            GolfPipeline(self.root/'run', Verifier(self.root), Script([]), model='claude-cli:opus', candidate_format='diff')


class GolfAdaptiveFormatTests(unittest.TestCase):
    """--golf-candidate-format adaptive: golf as is while the best is long; patches with variants once it is short."""
    setUp, tearDown = GolfPatchFormatTests.setUp, GolfPatchFormatTests.tearDown
    run_golf, patch_reply = GolfPatchFormatTests.run_golf, staticmethod(GolfPatchFormatTests.patch_reply)

    def run_entry(self, script, entry, **kw):
        kw.setdefault('agents', 1); kw.setdefault('sessions', 1); kw.setdefault('turns', 2); kw.setdefault('stagger', 0)
        base = Path(tempfile.mkdtemp(dir=self.root))
        pipe = GolfPipeline(base/'run', Verifier(base), script, model='claude-cli:opus', candidate_format='adaptive', **kw)
        return pipe, pipe.problem('01', entry, declaration(entry, START)), base

    def test_a_long_proof_keeps_golfs_own_prompt(self):
        lean = Script([]); self.run_golf(lean, turns=1)
        adaptive = Script([]); self.run_entry(adaptive, ENTRY, turns=1)    # no proof_length: the start IS the reference
        self.assertEqual(adaptive.prompts[0], lean.prompts[0])

    def test_a_short_proof_puts_local_agents_on_variant_patches_and_keeps_length_agents_on_lean(self):
        from rma.reduction.golf import TOOLS_LEAN, TOOLS_PATCH_VARIANTS
        short = dict(ENTRY, proof_length=1000)                            # the start is ~1% of the reference
        script = Script([]); self.run_entry(script, short, agents=2, foci=['local', 'length'], turns=1)
        by_agent = {k: next(p for p in script.prompts if f'This is agent {k},' in p) for k in (0, 1)}
        self.assertIn(TOOLS_PATCH_VARIANTS, by_agent[0]); self.assertTrue(by_agent[0].endswith('then the candidate blocks.'))
        self.assertIn(TOOLS_LEAN, by_agent[1]); self.assertTrue(by_agent[1].endswith('then the ```lean blocks.'))

    def test_the_switch_ratio_decides_the_phase(self):
        from rma.reduction.golf import VARIANTS
        short = dict(ENTRY, proof_length=1000)
        low = Script([]); self.run_entry(low, short, foci=['local'], turns=1, switch_ratio=0.001)
        self.assertNotIn(VARIANTS, low.prompts[0])                        # 1% of the reference is above 0.1%
        with self.assertRaises(ValueError):
            GolfPipeline(self.root/'run', Verifier(self.root), Script([]), model='claude-cli:opus',
                         candidate_format='adaptive', switch_ratio=1.5)

    def test_variant_patches_are_measured_the_best_promoted_and_the_turn_records_its_format(self):
        short = dict(ENTRY, proof_length=1000)
        script = Script([self.patch_reply([{'tool': 'measure', 'body': '@1'}, {'tool': 'measure', 'body': '@2'}],
                                          [{'replaced_text': 'exact h', 'replacement': 'fail'}],
                                          [{'replaced_text': 'have h : True := True.intro\n  exact h',
                                            'replacement': 'trivial'}])])
        _, result, base = self.run_entry(script, short, foci=['local'])
        self.assertTrue(result['improved'])
        self.assertEqual(result['proof'], declaration(short, 'by\n  trivial\n'))
        row = json.loads((base/'run/problems/01/golf/a0s0.jsonl').read_text().splitlines()[0])
        self.assertEqual(row['format'], 'variants')
        self.assertIn('[1] measure: FAILED', row['results']); self.assertIn('PROMOTED', row['results'])


class GolfLessonsTests(unittest.TestCase):
    """--golf-lessons extended adds the mined general lessons to the cached playbook and nothing else."""
    setUp, tearDown = GolfPatchFormatTests.setUp, GolfPatchFormatTests.tearDown
    run_golf = GolfPatchFormatTests.run_golf

    def test_base_keeps_the_prompt_and_extended_only_adds_the_lessons(self):
        from rma.reduction.golf import EXTRA_LESSONS
        base = Script([]); self.run_golf(base, turns=1)
        ext = Script([]); self.run_golf(ext, turns=1, lessons='extended')
        added = ''.join('\n- ' + text for text, _ in EXTRA_LESSONS)
        self.assertNotIn(EXTRA_LESSONS[0][0], base.prompts[0])
        self.assertIn(added, ext.prompts[0])
        self.assertEqual(ext.prompts[0].replace(added, '', 1), base.prompts[0])

    def test_the_extra_lessons_name_no_theorem_and_unknown_settings_are_refused(self):
        from rma.reduction.golf import EXTRA_LESSONS
        self.assertTrue(all(sources == () for _, sources in EXTRA_LESSONS))
        with self.assertRaises(ValueError):
            GolfPipeline(self.root/'run', Verifier(self.root), Script([]), model='claude-cli:opus', lessons='all')

    def test_distilled_adds_only_the_rules_the_original_triggers(self):
        from rma.reduction.golf import SHORT_LESSONS
        ext = Script([]); self.run_golf(ext, turns=1, lessons='extended')
        dis = Script([]); self.run_golf(dis, turns=1, lessons='distilled')       # the demo original triggers nothing
        self.assertEqual(dis.prompts[0], ext.prompts[0])
        busy = dict(ENTRY, src='theorem demo : True := by\n  have h : True := True.intro\n  specialize h\n  exact h\n')
        script = Script([]); (self.root/'busy_trees').mkdir()
        pipe = GolfPipeline(self.root/'busy', Verifier(self.root/'busy_trees'), script, model='claude-cli:opus',
                            agents=1, sessions=1, turns=1, lessons='distilled')
        pipe.problem('01', busy, declaration(busy, 'by\n  have h : True := True.intro\n  specialize h\n  exact h\n'))
        bookkeeping = next(text for trigger, text, _ in SHORT_LESSONS[1:] if trigger and 'specialize' in trigger)
        self.assertIn(SHORT_LESSONS[0], script.prompts[0]); self.assertIn(bookkeeping, script.prompts[0])
        self.assertEqual(sum(text in script.prompts[0] for _, text, _ in SHORT_LESSONS[1:]), 1)

    def test_a_rule_is_shown_only_when_its_trigger_matches(self):
        from rma.reduction.golf import LONG_LESSONS, SHORT_LESSONS, distilled_for
        span = next(text for trigger, text, _ in LONG_LESSONS[1:] if trigger and 'span_induction' in trigger)
        calc = next(text for trigger, text, _ in LONG_LESSONS[1:] if trigger == r'\bcalc\b')
        out = distilled_for('x', 2000, proof='  induction h using Submodule.span_induction\n  simp')
        self.assertIn(span, out); self.assertNotIn(calc, out)
        recursive = distilled_for('A.diamond', 300, proof='  exact diamond h1 h2')     # {self}: calls itself
        self.assertIn(next(t for tr, t, _ in SHORT_LESSONS[1:] if tr == '{self}'), recursive)
        self.assertEqual(distilled_for('x', 300, proof='  trivial'), '')

    def test_fast_start_shows_the_money_left_and_hands_out_the_triggered_rules(self):
        from rma.reduction.backend import Ledger
        from rma.reduction.golf import FAST_START_PATCH_RULE, FAST_START_RULES, SHORT_LESSONS
        body = 'by\n  have h : True := True.intro\n  specialize h\n  refine ⟨h⟩\n  exact h\n'
        busy = dict(ENTRY, src='theorem demo : True := ' + body)
        fired = [text for trigger, text, _ in SHORT_LESSONS[1:] if trigger and ('specialize' in trigger or 'refine' in trigger)]
        def run(body=body, **kw):
            busy = dict(ENTRY, src='theorem demo : True := ' + body)
            script = Script([reply([{'tool': 'note', 'text': 'x'}])]); script.scope = '01'
            root = Path(tempfile.mkdtemp(dir=self.root)); (root/'trees').mkdir()
            script.ledger = Ledger(root/'usage.jsonl', 100, 5.0, 20.0, scope_limit=3.0)
            pipe = GolfPipeline(root/'run', Verifier(root/'trees'), script, model='claude-cli:opus', agents=1,
                                sessions=1, turns=2, lessons='distilled', stagger=0, **kw)
            pipe.problem('01', busy, declaration(busy, body))
            return script
        fast, slow = run(fast_start=True), run()
        self.assertIn(FAST_START_RULES, fast.prompts[0]); self.assertNotIn(FAST_START_RULES, slow.prompts[0])
        self.assertIn('This is agent 0. Budget for this problem: about US$3.00 of 3.00 left, about 25 more model calls',
                      fast.prompts[0])
        self.assertNotIn('turn 1/2', fast.prompts[0]); self.assertIn('turn 1/2', slow.prompts[0])
        head = fast.prompts[0].split('Focus:')[0]
        self.assertIn('FIRST TURN: combine the skeletons of ALL these TRIGGERED rules into ONE skeleton', head)
        self.assertIn('send it to `fill`', head)
        for rule in ('NEST, do not concatenate', 'SMALL holes', 'NO GUESSED NAMES outside the holes'):
            self.assertIn(rule, head)
        self.assertIn('```lean\nby\n  exact fun H1 H2 => ⟨_, rfl, by sorry, by sorry⟩\n```', head)   # the term-mode rule
        self.assertTrue(all('- ' + text in head for text in fired)); self.assertGreater(len(fired), 1)
        self.assertNotIn('FIRST TURN', fast.prompts[1]); self.assertNotIn('FIRST TURN', slow.prompts[0])
        self.assertNotIn(FAST_START_PATCH_RULE, fast.prompts[0])
        patch = run(fast_start=True, candidate_format='patch')
        self.assertIn(FAST_START_PATCH_RULE, patch.prompts[0])
        self.assertIn('at least one more candidate as a ```patch of the current best', patch.prompts[0])
        plain = run(fast_start=True, body='by\n  have h : True := True.intro\n  specialize h\n  exact h\n')
        self.assertIn('FIRST TURN: write ONE complete candidate that applies ALL', plain.prompts[0])   # no skeleton

    def test_stable_skeletons_first_and_short_forms_as_golf_targets(self):
        from rma.reduction.backend import Ledger
        from rma.reduction.golf import SKELETONS, STABLE_SKELETONS
        body = 'by\n  have h : True := True.intro\n  cases ih rfl\n  exact h\n'
        key = r'cases ih|ih rfl'
        def run(**kw):
            busy = dict(ENTRY, src='theorem demo : True := ' + body)
            script = Script([]); script.scope = '01'
            root = Path(tempfile.mkdtemp(dir=self.root)); (root/'trees').mkdir()
            script.ledger = Ledger(root/'usage.jsonl', 100, 5.0, 20.0, scope_limit=3.0)
            pipe = GolfPipeline(root/'run', Verifier(root/'trees'), script, model='claude-cli:opus', agents=1,
                                sessions=1, turns=1, lessons='distilled', stagger=0, fast_start=True,
                                candidate_format='patch', **kw)
            pipe.problem('01', busy, declaration(busy, body))
            return script.prompts[0]
        stable, short = run(), run(skeleton_style='short')
        first = lambda p: p.split('FIRST TURN:')[1].split('Focus:')[0]     # the first-turn block only
        shape = lambda k: '\n'.join('  ' + l for l in k.splitlines())
        self.assertNotEqual(SKELETONS[key], STABLE_SKELETONS[key])
        self.assertIn(shape(STABLE_SKELETONS[key]), first(stable)); self.assertNotIn(shape(SKELETONS[key]), first(stable))
        self.assertIn('the skeleton must compile at once', stable)
        self.assertIn('SHORT FORMS to golf toward', stable); self.assertIn(shape(SKELETONS[key]), stable)
        self.assertIn(shape(SKELETONS[key]), first(short)); self.assertIn('FINAL short form', short)
        self.assertNotIn('SHORT FORMS to golf toward', short)
        with self.assertRaises(ValueError):
            GolfPipeline(self.root/'x', Verifier(self.root), Script([]), model='claude-cli:opus', skeleton_style='tiny')

    def test_mixed_skeletons_take_the_chosen_version_per_rule(self):
        from rma.reduction.golf import (FIRST_CALC_SKELETON, MIXED_SKELETONS, PROBE_CALC_SKELETON, SKELETONS,
                                        STABLE_SKELETONS, ProbeFirst, fired_skeletons)
        span, calc, bump = r'span_induction|Basis\.mem_span', r'\bcalc\b', r'ContDiffBump|HasContDiffBump'
        self.assertEqual(MIXED_SKELETONS[span], STABLE_SKELETONS[span]); self.assertNotEqual(MIXED_SKELETONS[span], SKELETONS[span])
        self.assertEqual(MIXED_SKELETONS[calc], (FIRST_CALC_SKELETON, STABLE_SKELETONS[calc], PROBE_CALC_SKELETON))
        self.assertTrue(PROBE_CALC_SKELETON.rstrip().splitlines()[-1].startswith('done'))
        self.assertEqual(MIXED_SKELETONS[bump], SKELETONS[bump])
        for key in (r'cases ih|ih rfl', r'{self}', r'Join|[Dd]iamond|[Cc]onfluen'):   # short form twice, probe-first third
            self.assertEqual(MIXED_SKELETONS[key][:2], (SKELETONS[key],)*2)
            self.assertIsInstance(MIXED_SKELETONS[key][2], ProbeFirst)
        proof = '  induction h using Submodule.span_induction\n  calc _ = _ := rfl\n'
        self.assertEqual(fired_skeletons('x', 2000, proof=proof, style='mixed'),
                         [STABLE_SKELETONS[span], FIRST_CALC_SKELETON])
        self.assertEqual(fired_skeletons('x', 2000, proof=proof, style='mixed', agent=1)[1], STABLE_SKELETONS[calc])
        self.assertEqual(fired_skeletons('x', 2000, proof=proof, style='mixed', agent=3)[1], FIRST_CALC_SKELETON)

    def test_probe_first_versions_keep_their_task_while_the_old_shape_stays(self):
        from rma.reduction.golf import (PROBE_CALC_SKELETON, PROBE_PROGRESS_SKELETON, PROBE_RECURSION_SKELETON,
                                        PROBE_SYMM_SKELETON, fired_skeletons)
        self.assertTrue(PROBE_CALC_SKELETON.pending('x', '  calc _ = _ := rfl'))
        self.assertFalse(PROBE_CALC_SKELETON.pending('x', '  simp only [h]'))
        self.assertTrue(PROBE_PROGRESS_SKELETON.pending('x', '  case app l r ih => exact ih rfl l'))
        self.assertFalse(PROBE_PROGRESS_SKELETON.pending('x', "  case' app l r ih | tapp l _ ih => sorry"))
        self.assertTrue(PROBE_RECURSION_SKELETON.pending('A.diamond', '  exact diamond h'))
        self.assertFalse(PROBE_RECURSION_SKELETON.pending('A.diamond', '  induction h generalizing c'))
        self.assertTrue(PROBE_SYMM_SKELETON.pending('x', '  cases h'))
        self.assertFalse(PROBE_SYMM_SKELETON.pending('x', '  apply symm'))
        for k in (PROBE_PROGRESS_SKELETON, PROBE_RECURSION_SKELETON):
            self.assertIn('done', k.splitlines()[-1])
        proof = '  intro a b c h₁ h₂\n  exact ⟨_, diamond h₁ h₂⟩  -- a Join of two reductions\n'
        two = fired_skeletons('A.diamond', 300, proof=proof, style='mixed', agent=2)
        self.assertEqual(two, [PROBE_RECURSION_SKELETON, PROBE_SYMM_SKELETON])   # the done first, symm next turn
        self.assertIn('IN PLACE of all the old arms', PROBE_RECURSION_SKELETON.write); self.assertEqual(PROBE_SYMM_SKELETON.write, '')
        self.assertNotIn(PROBE_RECURSION_SKELETON, fired_skeletons('A.diamond', 300, proof=proof, style='mixed', agent=0))

    def test_mixed_agents_take_one_version_each_of_a_rule(self):
        from rma.reduction.backend import Ledger
        from rma.reduction.golf import FIRST_CALC_SKELETON, PROBE_CALC_SKELETON, STABLE_SKELETONS
        span, calc = r'span_induction|Basis\.mem_span', r'\bcalc\b'
        body = 'by\n  have h : True := True.intro\n  induction h using Submodule.span_induction\n  calc _ = _ := rfl\n'
        busy = dict(ENTRY, src='theorem demo : True := ' + body, proof_length=2000)
        script = Script([reply([{'tool': 'note', 'text': 'x'}])]*6); script.scope = '01'
        (self.root/'trees').mkdir()
        script.ledger = Ledger(self.root/'usage.jsonl', 100, 5.0, 20.0, scope_limit=3.0)
        pipe = GolfPipeline(self.root/'run', Verifier(self.root/'trees'), script, model='claude-cli:opus', agents=3,
                            sessions=1, turns=2, lessons='distilled', stagger=0, fast_start=True,
                            candidate_format='patch', skeleton_style='mixed')
        pipe.problem('01', busy, declaration(busy, body))
        shape = lambda k: '\n'.join('  ' + l for l in k.splitlines())
        turns = {a: [p for p in script.prompts if f'This is agent {a}.' in p] for a in range(3)}
        self.assertEqual([len(turns[a]) for a in range(3)], [2, 2, 2])
        first = {a: next(p for p in turns[a] if 'FIRST TURN' in p) for a in range(3)}
        for a in range(3):
            self.assertIn(shape(STABLE_SKELETONS[span]), first[a])   # one version of span: every agent
        self.assertIn(shape(FIRST_CALC_SKELETON), first[0]); self.assertNotIn(shape(STABLE_SKELETONS[calc]), first[0])
        self.assertIn(shape(STABLE_SKELETONS[calc]), first[1]); self.assertIn(shape(PROBE_CALC_SKELETON), first[2])
        self.assertIn('keep the short forms a skeleton below already uses', first[1])
        self.assertIn('send it to `fill`', first[1]); self.assertNotIn('probe first', first[1])
        self.assertIn('FIRST TURN (probe first, then write)', first[2]); self.assertIn('Send that body to `probe`', first[2])
        self.assertIn('NEXT TURN: put the steps that close the goal it prints in place of `done`', first[2])
        self.assertIn('the collapsed calc (its skeleton, up to `done`) IN PLACE of the old calc', first[2])
        self.assertNotIn('send it to `fill`', first[2]); self.assertIn('NEST, do not concatenate', first[2])
        for a in (0, 1):
            self.assertFalse(any('YOUR TASK while the current best keeps its old shape' in p for p in turns[a]))
        for p in turns[2]:   # the best still has its calc: agent 2 keeps the task and the exemption in every turn
            self.assertIn('YOUR TASK while the current best keeps its old shape', p)
            self.assertIn('measure-every-turn rule and the one-whole-body rule do not apply', p)

    def test_distilled_rules_are_leave_one_out_and_name_no_theorem(self):
        from rma.reduction.golf import LONG_LESSONS, SHORT_LESSONS, _WARMUP, distilled_for
        only_02 = next(text for _, text, sources in SHORT_LESSONS[1:] if sources == (_WARMUP['02'],))
        shared = next(text for _, text, sources in SHORT_LESSONS[1:] if _WARMUP['02'] in sources and len(sources) > 1)
        proof = '  induction x <;> simp [f]\n  case a =>\n    rename_i h\n    exact List.Subset.app h h\n'
        self.assertNotIn(only_02, distilled_for(_WARMUP['02'], 222, proof=proof))   # read off 02 alone: withheld
        self.assertIn(shared, distilled_for(_WARMUP['02'], 222, proof=proof))       # another theorem supports it
        self.assertIn(only_02, distilled_for(_WARMUP['07'], 408, proof=proof))
        self.assertIn(only_02, distilled_for(_WARMUP['02'], 222, loo=False, proof=proof))   # switch off: own rule too
        texts = ' '.join([SHORT_LESSONS[0], LONG_LESSONS[0]] + [t for _, t, _ in SHORT_LESSONS[1:] + LONG_LESSONS[1:]])
        for full in _WARMUP.values():
            self.assertNotIn(full, texts)
            self.assertNotIn(full.split('.')[-1], texts)

    def test_the_leave_one_out_switch_reaches_the_prompt(self):
        from rma.reduction import golf
        own = (r'True\.intro', 'own lesson', ('demo',))
        saved = golf.SHORT_LESSONS
        golf.SHORT_LESSONS = saved + (own,)
        try:
            on = Script([]); self.run_golf(on, turns=1, lessons='distilled')
            off = Script([]); self.run_golf(off, turns=1, lessons='distilled', distilled_loo=False)
        finally:
            golf.SHORT_LESSONS = saved
        self.assertNotIn('- own lesson', on.prompts[0]); self.assertIn('- own lesson', off.prompts[0])


if __name__ == '__main__':
    unittest.main()
