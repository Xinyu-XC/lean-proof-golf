"""`rma reduce --mode golf`: per-problem golf agents that work a proof with the Lean harness as their tools.

This is the process that took the closed track from 84 to 90 by hand, made a pipeline unit so the run is
reproducible, metered and attributable to `rma reduce`:

    read the score -> profile where the heartbeats go -> search the library and the upstream history for
    a lemma that states the goal -> try other proof shapes (term mode, other eliminators, fun_induction)
    -> compile many variants -> keep notes -> check every listed Lean version -> keep only improvements
    the kernel verified.

An AGENT is a sequence of TURNS. One turn is one model call. The call is stateless: its prompt is
rebuilt from a fixed brief (rules, tools, playbook), the problem, the agent's persistent notes, the
current best proof and this session's tool transcript. It returns a JSON list of tool actions, which
this module executes with the real compiler (`LeanVerifier`) and the real sources; the observations
go into the next turn's prompt. The model never runs anything itself, so every compile, every search
and every dollar goes through this code and the run's ledger.

Several agents work one problem concurrently with different focuses (local golf, a different route,
heartbeat profiling) and share the problem's best proof: whatever any agent measures that scores higher
is gated (all locally available listed versions must compile) and promoted at once, so the next turn of
every agent starts from it. A SESSION ends when the agent says `done`, runs out of turns, or the
problem's budget is spent; the next session of that agent starts with a fresh transcript but keeps the
notes, so it does not repeat dead ends.
"""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import inspect
import json
from pathlib import Path
import re
import subprocess
import threading
import time
from rma.budget import count_tokens
from rma.models import ModelRequestError
from .backend import atomic_json, BudgetExceeded
from .core import CorePipeline, accepts
from .lean import Measurement, annotate, declaration, proof_body
from .pipeline import digest
from .score import arena_tokens, listed_versions, parse_official, problem_score

UNIT = 'reduce.golf'

# The fixed part of every prompt, sent as the system prompt. With the problem text it is identical for every
# turn of every agent of a problem, so the transport's prompt cache serves it (0.1x input on the price list).
# length_first (--golf-length-first, scheme 4): the system prompt and every turn put length before heartbeats. Promotion
# still follows the official score, so a shorter candidate that loses more heartbeat points than it gains is not kept.
LENGTH_FIRST = ('PRIORITY FOR THIS RUN: the SHORTEST proof. Length (tokens L) counts for more than heartbeats here: cut '
                'tokens first in every turn, prefer the shorter of two candidates, never lengthen the proof to save '
                'heartbeats, and turn to heartbeats only when no further token can go. The harness still promotes by the '
                'score above, so a shorter candidate is kept when it does not lose more heartbeat points than it gains.\n')
LENGTH_FIRST_TURN = 'LENGTH FIRST: aim every candidate of this turn at fewer tokens than the current best.\n'

BRIEF = """You are a Lean 4 proof golfer working for `rma reduce`. Goal: a proof body (the text after
`:=`) of the given theorem that scores HIGHER under the public Lean Refactor Arena rule than the current
best. You cannot run anything yourself: each reply asks the harness to run tools, and you see their
results next turn. Work like an expert: measure, profile, search, try several variants per turn,
and write down what you learned with `note`.

RULES (a candidate breaking one is rejected before compiling):
- Only the body after `:=` changes; the statement is fixed byte for byte. Tactic (`by ...`) and term
  bodies (`fun h => ...`, `⟨_, rfl⟩`, `h ▸ e`) are both allowed.
- No sorry/admit/axiom/native_decide/unsafe/set_option/macros/new declarations/`#` commands/IO, and no
  search tactics (`exact?`, `simp?`, `hint`, ...) in a candidate. Probes may use `sorry` and search tactics.
- Only declarations BEFORE the target in its file, or in its imports, exist.
- Axioms allowed: propext, Classical.choice, Quot.sound.

TOOLS. Reply with a short plan, then ONE ```json block {"actions": [...]} with 1-6 actions, then any
```lean blocks the actions reference as "@1", "@2", ... (1-based, in order). "body": "best" means the
current best proof.
- {"tool":"measure","body":"@1"}: official-harness compile (#count_heartbeats, axiom audit) on the
  measurement toolchain. Returns ok, tokens L, heartbeats H, score and the change vs best, errors with the
  failing lines marked, linter warnings. A measured candidate that scores higher is checked on the
  other listed versions and PROMOTED automatically.
- {"tool":"probe","body":"@1","heartbeats":false}: unmeasured compile that may contain `sorry` and
  search tactics. Returns errors, goals and `Try this:` suggestions (`exact?`, `apply?`, `rw?`,
  `simp?`, `hint`, `aesop?`). With "heartbeats": true it also reports the heartbeats of what
  elaborated: cut the proof with `sorry` at different points to see where the heartbeats go.
- {"tool":"versions","body":"@1"}: compile on every other locally available listed Lean version.
- {"tool":"grep","pattern":"<regex>","path":"<dir or file, optional>"}: grep -E over the .lean sources
  of the measurement tree (dependencies are under .lake/packages/<name>/). At most 60 hits.
- {"tool":"read","file":"<path>","start":1,"end":120,"rev":"<git rev, optional>"}: lines of a source file
  (at most 200 lines), optionally at a git revision.
- {"tool":"history","pattern":"<text>","path":"<file, optional>","repo":"<.lake/packages/x, optional>"}:
  `git log -S` of the tree, i.e. the commits that added or removed that text (upstream rewrites,
  golf commits, sibling proofs).
- {"tool":"fill","body":"@1"}: SUB-AGENTS close the holes of a skeleton. The body may contain up to 4
  tactic `sorry`s (write `by sorry` in term position). The harness reads the goal at each hole, gives
  each goal to a helper agent that proposes several short closers, keeps the shortest closer that
  compiles in place, then measures the filled proof (promoted if it scores higher). Returns each
  hole's goal and outcome and the filled body. Use it for a new proof shape whose pieces you have
  not written yet; every helper call is paid from this problem's budget.
- {"tool":"note","text":"..."}: append to your persistent notes (kept across sessions; record ideas
  tried, their numbers, why they failed).
- {"tool":"done","summary":"..."}: end this session.
Compiles cost wall-clock time: batch independent variants into one turn (they compile in parallel),
and do not re-measure a body you already measured.

{playbook}
ROUTES to a genuinely different proof when local golf is at its floor:
1. Upstream: grep/history for the theorem and its siblings in this and other files; maintainers'
   rewrites and sibling proofs are ready-made alternative shapes.
2. Library search: probe `exact?`/`apply?`/`rw?` at the goal and subgoals; grep the head symbols.
3. Other induction shapes: fun_induction, `induction ... using <eliminator>`, `.rec`/`casesOn` terms,
   term-mode `match`.
4. Strengthen or weaken: `suffices` a more general statement one library lemma closes.
5. Definitional shortcuts: `show`/`change` to the unfolded form, then `rfl`/`id`/`Iff.rfl`.
"""

# Lessons distilled from this benchmark's earlier hand and pipeline runs. Each names the problems it was
# learned on; a problem never sees the lessons learned on itself (leave-one-out), so a run measures
# transfer of technique, not a replay of that problem's answer.
LESSONS = (
    ('Heartbeats go to search: grind/aesop/simp_all/omega/nlinarith/tauto and big `simp` sets. Replace them '
     'by the lemma or constructor that proves that exact goal, `simp only [...]`, or a narrow closer.',
     ('Cslib.LambdaCalculus.LocallyNameless.Fsub.Typing.progress', 'putnam_1964_b2')),
    ('Every failing alternative inside `first | ...`, `try`, `<;> first` still pays heartbeats for Lean\'s '
     'error message. Close goals in their known order with exactly the right tactic.',
     ('Cslib.LambdaCalculus.LocallyNameless.Fsub.Typing.progress',)),
    ('`‹_›`/`assumption` failures are cheap; a typed mismatch is expensive.', ('Cslib.SKI.parallelReduction_diamond',)),
    ('A specialised lemma beats a generic one (`LinearMap.map_smul` instead of `map_smul` saved 1700 hb once).',
     ('FieldSpecification.WickAlgebra.ι_timeOrderF_superCommuteF_eq_time',)),
    ('Side conditions: `simp (disch := simp only [h1, h2]) only [...]` beats `simp [*]` as discharger.',
     ('FieldSpecification.WickAlgebra.ι_timeOrderF_superCommuteF_eq_time',)),
    ('`$` is one token, a pair of parentheses two. `_` lets Lean infer terms. Inline single-use `have`s.', ()),
    ('A library lemma that states the goal (or a generalisation, used through `▸`, `.mp`, `.imp`, `.trans`, '
     '`Exists.imp`, `And.imp`) beat everything else: search for it with probe `exact?`/`apply?` at the goal '
     'and at every subgoal, and with grep on the head constant.',
     ('putnam_1964_b2', 'Cslib.CCS.bisimilarity_congr_choice', 'CallElimCorrect.extractedOldExprInVars')),
    ('`fun_induction f` on the function in the goal splits into its defining cases with `f` already unfolded: '
     'it can replace `induction x` + `unfold f` + `split`.', ('CallElimCorrect.substOldPostSubset',)),
    ('`h ▸ e` can replace `cases h` / `subst`; term-mode `⟨_, rfl, ...⟩` lets unification find witnesses.',
     ('Core.InitsUpdatesComm',)),
    ('`congr! -closePost N` can replace a chain of `Finsupp.sum_congr`/`congrArg`.',
     ('FieldSpecification.WickAlgebra.ι_timeOrderF_superCommuteF_eq_time',)),
    ('Merge symmetric branches: `refine ⟨?_, ?_⟩ <;> ...`, one shared line for several `cases` arms.',
     ('Cslib.CCS.bisimilarity_congr_choice', 'Binius.BinaryBasefold.fold_advances_evaluation_poly')),
    ('Self-recursion (the theorem calling itself) needs variable indices and costs compile time; usually worse.',
     ('Cslib.SKI.parallelReduction_diamond', 'Cslib.LambdaCalculus.LocallyNameless.Fsub.Typing.progress')),
    ('Several lemma or tactic names differ between listed versions: check a winner with `versions`.', ()),
    ('Ablate lemma lists one entry at a time; Lean\'s unused-simp-argument linter warnings are free deletions.', ()),
)


# --golf-lessons extended: general techniques mined on 2026-10-27 from the 186 promotions and 173 failed candidates of
# seven clean US$3 runs (US$3 per problem from the original proofs). They name no theorem and quote no
# proof, so a run that uses them still carries no proof text in.
EXTRA_LESSONS = (
    ('Check a name before you build on it: a fifth of failed candidates used a lemma, constant or field that does not '
     'exist (unknown identifier / unknown constant / invalid field). Confirm any name you have not seen in this '
     'session with grep or a probe (`exact?`, `#check`) before measuring a candidate that uses it.', ()),
    ('Profile before you cut: probe with "heartbeats": true, cutting branches with `sorry`, to find the step that '
     'costs the heartbeats, then replace that step first. Removing automation and writing the explicit constructor '
     'or term earned the largest gains of all promotions.', ()),
    ('Induct on the hypothesis (`induction h`) instead of `cases` plus hand-applied induction hypotheses: the IHs '
     'arrive instantiated, `‹_›` can then replace `rename_i` and explicit IH arguments. Every such win was a large one.', ()),
    ('After `cases`, goals that are definitional unfoldings need no `simp only [...]` fan-out: close them with '
     '`exact` or a term. Every such win was a large one.', ()),
    ('Merge parallel branches: `exacts [t₁, t₂]` for sibling bullets, `case a | b => ...` for arms with one proof, '
     'one `all_goals` block for a shared closer.', ()),
    ('Adding automation to save tokens rarely pays: in our runs nine such promotions gained 4 points in total. '
     'Price it with the exchange rate first.', ()),
    ('Before naming binders in `case c x y =>` or `induction ... with`, check the constructor\'s arity (probe or '
     'read): "too many variable names provided" is a common, wasted failure.', ()),
    # What the 92.02 proofs of the warm-up added on top of the rules below (2026-11-01). Across those 15 proofs against
    # the originals: `<;>` 120 -> 5, `simp_all` 73 -> 2, `rw` 141 -> 6, `omega` 114 -> 13, `tauto` 16 -> 0.
    ('The best known proofs did not trim automation, they removed it: across 15 theorems `<;>` fell from 120 to 5 uses, '
     '`simp_all` from 73 to 2, `rw` from 141 to 6, `omega` from 114 to 13, `tauto` from 16 to 0. Ask what each such '
     'call is for and whether one library lemma or term states that whole step.', ()),
    ('Before trimming a chain of lemmas, grep the library for one lemma that states the whole step (a monotonicity or '
     'counting lemma such as `Set.ncard_mono`, `Finset.card_le_mul_card_image_of_maps_to`). Replacing a chain beat every '
     'local edit on the long term proofs.', ()),
    ('Newlines are free tokens: `all_goals` / `any_goals` take an indented tactic block, so a block on new lines replaces '
     '`<;>` and saves one token each time.', ()),
    ('Write `f ..` in place of trailing explicit `_` arguments, and drop named arguments `(x := y)` whenever unification '
     'can supply them.', ()),
    ('Dot calls on a value beat a qualified lemma with a named argument: `Finset.univ.dvd_sum` instead of '
     '`Finset.dvd_sum (s := .univ)`. Dotted names lex as one token.', ()),
    ('Term mode saves tokens: a pattern `let ⟨a, b⟩ := e` removes `by`, `obtain` and `exact`. A `( : T)` ascription does '
     'not keep T as the term type for a later `▸`; `show T from e` does.', ()),
    ('Move a conversion step to the `▸` site, where the expected type is known: the metavariables unify and the '
     'parentheses and `.trans_eq` around it go away.', ()),
    ('Do not stop at a proof that looks minimal: gains of several points came after notes saying a proof was at its '
     'floor. Before `done`, measure at least three NEW candidates that change the structure of the proof.', ()),
)


# --golf-lessons distilled: what the best known proofs of the 15 warm-up theorems (the 91.60 submission) did that the
# originals did not, written as concrete RULES: a trigger (a regex on the original proof's text: what signals that the
# rule applies) and the action (which library lemma or tactic, used how). The names are general Lean/Mathlib names, never
# a benchmark theorem's or project's own, so every rule applies to any theorem whose proof shows its trigger. The 2026-10-28
# abstract version ("rewrite through the basis representation") was in the prompt of every 06 run and never tried; the
# concrete version names the lemma. Only the rules of the original's length class whose trigger matches the original
# are shown; a rule that does not fire stays out of the prompt. Each rule names the theorems it was read off; with
# leave-one-out a theorem is not shown a rule read off it alone. '{self}' in a trigger stands for the theorem's own name;
# '{long}' fires on every LONG original.
LONG_PROOF_TOKENS = 600
_WARMUP = {'01': 'CallElimCorrect.substOldPostSubset', '02': 'CallElimCorrect.extractedOldExprInVars',
           '03': 'Core.InitsUpdatesComm', '04': "fundamental_theorem_of_variational_calculus'",
           '05': 'Electromagnetism.ElectromagneticPotential.time_deriv_time_deriv_electricField_of_isExtrema',
           '06': 'FieldSpecification.WickAlgebra.ι_timeOrderF_superCommuteF_eq_time',
           '07': 'Cslib.LambdaCalculus.LocallyNameless.Fsub.Typing.progress', '08': 'Cslib.SKI.parallelReduction_diamond',
           '09': 'Cslib.CCS.bisimilarity_congr_choice',
           '10': 'Binius.BinaryBasefold.fiberwise_dist_lt_imp_dist_lt_unique_decoding_radius',
           '11': 'Binius.BinaryBasefold.fold_advances_evaluation_poly', '12': 'interleaved_affine_gaps_imply_tensor_gaps',
           '13': 'putnam_1964_a4', '14': 'putnam_1964_b2', '15': 'putnam_1995_a3'}


def _src(*ids):
    return tuple(_WARMUP[i] for i in ids)


SHORT_LESSONS = (
    'SHORT original (at most %d tokens): usually an induction whose case arms repeat one argument. The best known '
    'proofs of such theorems are a third of the original or less: they changed the induction shape and merged arms '
    'rather than trimming each arm.' % LONG_PROOF_TOKENS,
    (r'induction \w+ <;>\s*simp|unfold \w+\s*\n\s*split',
     '`induction x <;> simp [f]` (or `unfold f` + `split` inside the arms) on a goal about `f … x`: replace it by '
     '`fun_induction f`, one goal per equation of `f`, already unfolded, in the order of `f`\'s definition. Close runs '
     'of identical goals with `iterate n tac` or `all_goals`, and reorder with `rotate_left`.', _src('01', '02')),
    (r'List\.Subset|List\.subset|subset_append|Subset\.app',
     'List inclusion `l₁ ⊆ l₂` of `++`-built lists, proved arm by arm with `List.Subset.app`, `List.Subset.trans`, '
     '`List.subset_append_of_subset_left/right`: prove the stronger sublist relation instead. `apply '
     'List.Sublist.subset` first; then every arm closes with `List.nil_sublist`, `List.Sublist.append` (repeated), '
     '`List.Sublist.refl`, `List.Sublist.cons₂` or `assumption`, e.g. `any_goals repeat apply List.Sublist.append` '
     'then `any_goals assumption`.', _src('02')),
    (r'^\s*case ',
     'Three or more `case` arms that repeat one script (`right; obtain ⟨t\', _⟩ := …; exists …; grind`): fold them into '
     '`case\' a x | b y | c z => <shared script>`, `all_goals` / `any_goals` or `iterate n (…)`; let `first | tac₁ | '
     'tac₂` absorb the step that differs, and `rotate_left` bring same-shaped goals together. Structured arms (`with | c x '
     'y => …`, `case c x y =>`) pay for every constructor name and binder: when arms share scripts, run the unstructured '
     '`induction` / `cases`, reach the arms in their order with `rotate_left` and `iterate n (…)` blocks, name what a '
     'block needs with `rename_i` inside it, and close the rest with one shared `all_goals`.', _src('01', '07', '08')),
    (r'case left|case right|follow_fst|follow_snd',
     'Two mirrored halves (`case left` / `case right`, `follow_fst` / `follow_snd`, forth and back): prove one half and '
     'get the other from a symmetry lemma through `▸` (`symm`, `X.symm`, a `…symm…` lemma stating that one direction '
     'suffices), or `apply symm` so the mirrored goals reuse the same script.', _src('08', '09')),
    (r'{self}',
     'The proof calls the theorem itself on smaller arguments: replace the recursion by `induction h generalizing …`; '
     'the induction hypotheses arrive instantiated and termination needs no argument.', _src('08')),
    (r'cases ih|ih rfl',
     'Every arm does `cases ih rfl der with | inl … | inr …` after `generalize … at der`: run `induction id der <;> '
     'subst_vars` (keeps `der`), split once with `obtain v | ⟨_, h⟩ := ih rfl ‹_›` in one shared arm, pick the step '
     'constructor with `first | apply C₁ | apply C₂ | …`, and finish with `any_goals apply_rules` / `all_goals grind`. '
     'Close a step goal (`∃ t\', t ⭢ t\'`) with its constructor (`exact ⟨_, .STEP v h⟩`), not `exists X` then `grind`: '
     'proofs that let grind search for the step took 4.7-29K heartbeats, proofs with constructor terms under 4K.',
     _src('07')),
    (r'rename_i|specialize|^\s*exists \w',
     'Bookkeeping (`rename_i`, `intros x h` then `exact h`, `specialize`, `exists w; constructor`): use `‹_›`, '
     '`assumption\'`, anonymous constructors `⟨_, h, .refl _⟩`, dot constructors `.inl` / `.par`, `obtain rfl := h`, '
     '`rintro -` for an unused hypothesis, `subst_vars`.', _src('01', '02', '07', '08', '09')),
    (r'refine ⟨|And\.intro|^\s*exists ',
     'A proof that is `intro`s plus `refine ⟨…⟩` / `constructor` and applications of named lemmas: write it as one term '
     '`fun h₁ h₂ => ⟨_, rfl, lemma (other h₁) $ h₂, e ▸ by …⟩`; `▸` replaces `rw`, one `have := …` is reused as `this`.',
     _src('03', '09')),
    (r'Join|[Dd]iamond|[Cc]onfluen',
     'The goal relates two results symmetrically (`Join R a b`, a diamond or confluence statement): after `cases` on the '
     'second derivation the mirrored arms are the first ones with the sides swapped, so `apply symm` (or `.symm`) turns '
     'them into goals the first block already closes. Prepare each arm\'s witness under ONE name (`obtain h := h₁.par '
     'h₂`, `obtain rfl := LEMMA _ h`) and close every arm with one `all_goals exact ⟨_, h, by constructor⟩`.',
     _src('08')),
    (r'induction \w+ generalizing',
     'Before keeping an induction, grep for a stronger form of the lemma used in its step (a `…Comm`, plural `…s` or '
     'primed `…\'` version): with it the induction often disappears.', _src('03')),
)

LONG_LESSONS = (
    'LONG original (more than %d tokens): usually a hand-built argument with named `have` blocks, `calc` chains and '
    'comments. The best known proofs of such theorems are a tenth to a quarter of the original; the big gains came from '
    'REPLACING the argument by library results, not from shortening its steps.' % LONG_PROOF_TOKENS,
    (r'span_induction|Basis\.mem_span',
     'Induction over membership in a span (`Submodule.span_induction`, `Basis.mem_span`) where the module has a basis '
     '`B`: drop the induction, and its zero / add / smul arms with it. Write each element through its coordinates with '
     'Mathlib `Basis.linearCombination_repr` (`rw [← B.linearCombination_repr x]`), expand with `simp only '
     '[Finsupp.linearCombination_apply, Finsupp.sum_mul, Finsupp.mul_sum, map_finsuppSum, Algebra.smul_mul_assoc, '
     'mul_smul_comm, map_smul]`, then `congr! -closePost N` (raise N until only the basis-vector goal is left) and prove '
     'that one case.', _src('06')),
    (r'ContDiffBump|HasContDiffBump',
     'A bump or test function built by hand (`ContDiffBump` radii, `pos_of_mem_ball`, support inclusions) to show that a '
     'function vanishes: take Mathlib `exists_contDiff_tsupport_subset` on an open set where the integrand is positive '
     '(`Filter.Tendsto.eventually_const_lt`, used as `hcont.continuousAt.eventually_const_lt hpos`), unpack it with '
     '`choose`, and conclude with '
     '`Continuous.integral_pos_of_hasCompactSupport_nonneg_nonzero`. Reduce `f x = 0` to `¬ 0 < ⟪f x, f x⟫` through '
     '`inner_self_eq_zero` and `real_inner_self_nonneg` (or their primed `\'` versions when the project has its own '
     'inner-product class); continuity side goals by `fun_prop`.', _src('04')),
    (r'Set\.Finite|Function\.Injective|Infinite',
     'Pigeonhole done by hand (a finite range, `by_contra` with `Function.Injective`, an infinite domain): one call to '
     'Mathlib `Set.Finite.exists_lt_map_eq_of_forall_mem` (`hfin.exists_lt_map_eq_of_forall_mem hmem : ∃ i j, i < j ∧ '
     'f i = f j`), the finite set from `Set.Finite.pi\'` and `Set.finite_Icc` over the bounded coordinates.', _src('13')),
    (r'∩ \w+ ≠ ∅|ᶜ|Intersecting',
     'A family of sets whose members pairwise intersect, with a counting goal (`card P = 2 ^ (n - 1)` style): Mathlib\'s '
     '`Set.Intersecting` has the extremal results, e.g. `Set.Intersecting.is_max_iff_card_eq` (a maximal intersecting '
     'family has half of all subsets). Show maximality and apply it instead of pairing sets with complements.',
     _src('14')),
    (r'sInf',
     'A minimiser extracted from an infimum by hand (`Set.image_nonempty`, `Nat.sInf_mem`, `Set.mem_image`, `rcases`): '
     'one line, `obtain ⟨⟨g, hg⟩, -, h⟩ : sInf _ ∈ _ := Nat.sInf_mem $ Set.univ_nonempty.image _`.', _src('10')),
    (r'biUnion',
     'A cardinality bound through a hand-built `Finset.biUnion` cover and `Finset.card_biUnion`: use '
     '`Finset.card_le_mul_card_image` (every fibre has at most n elements) with `Finset.card_le_card_of_surjOn` for the '
     'fibre bound, chained in term mode.', _src('10')),
    (r'\bcalc\b',
     'A `calc` chain whose steps are rewrites (`rw`, `simp`, `congr`, `conv`): delete the chain. Unfold the operators '
     'once (`unfold`, `delta`), collect every lemma the steps use into ONE `simp only [...] at *` (side conditions: '
     '`simp (disch := fun_prop) only [...]`), and close with `ring1`, `field_simp` or a second `simp only`. A ten-step '
     'chain usually becomes two `simp only` calls.', _src('05', '11')),
    (r'\.of_le|Differentiable|ContDiff',
     'Regularity re-derived at every use (`.of_le (…)`, repeated `…_differentiable …` arguments): derive it once from '
     'the strongest hypothesis (`have h3 := contDiff_infty.1 hA 3`) and weaken with `.of_succ` / `.of_le`; leave the '
     'remaining differentiability side goals to `fun_prop` or `simp (disch := fun_prop)`.', _src('05')),
    (r'(cases|induction) \w+ with\s*\n\s*\| zero|strong_induction',
     'Induction on ℕ that peels the first cases off by hand (`induction n with | zero | succ`, then `cases` again to '
     'reach the real base): use `Nat.le_induction` from the base, or `Nat.strong_induction_on` as a term '
     '`n.strong_induction_on fun m ih => if h : m < k then … else …`.', _src('12', '13')),
    (r'∣|dvd',
     'Divisibility shown by digit or residue computation: coprimality does it in one chain, '
     '`(Int.isCoprime_iff_gcd_eq_one (n := m)).2 rfl |>.pow_right |>.dvd_of_dvd_mul_right` applied to a combination '
     'built with `Int.dvd_sub`, `Int.dvd_add`, `Finset.dvd_sum`, `Int.dvd_mul_right`, closed by `ring1`.', _src('15')),
    (r'∑',
     'A sum or identity computed in several places: prove one universally quantified helper (`have u : ∀ a b i, … := '
     'by …`) once and feed it to `simp only [u]`.', _src('15')),
    (r'--|\blet\s|\bset\s',
     'Delete comments, `let` / `set` abbreviations and single-use named `have`s; write `have h x y := term` without a '
     'type when the term fixes it; inline the rest with `$`, `▸`, `.trans`, `.mp`.', _src('05', '10', '11')),
    (r'by_contra',
     'Contradiction set up by hand (`by_contra h`, then `have hp : 0 < … := …`): reach the same goal with one `apply` of '
     'a composed iff / order lemma, e.g. `apply inner_self_eq_zero.1 ∘ real_inner_self_nonneg.eq_of_not_lt` then '
     '`intro hpos`.', _src('04')),
    (r'obtain ⟨[^⟩\n]*(,[^⟩\n]*){4,}⟩',
     'A many-component `obtain ⟨φ, h₁, h₂, h₃, h₄⟩ := …` whose parts are used once: `choose _ h using …` and project '
     '`h.1`, `h.2.1` where needed. Write arguments as dot calls with `_` for what Lean infers (`hf.inner\' _ _ '
     'continuous_const`, not `Continuous.inner\' (𝕜 := ℝ) f (fun _ => f x) hf continuous_const`), leading-dot '
     'constructors (`.smul_right ⟨…⟩`) where the expected type fixes the namespace, `$` instead of parentheses, and '
     '`by fun_prop` for continuity arguments.', _src('04', '05', '10')),
    ('{long}',
     'The statement may be a library theorem in disguise. On its first turn the route agent greps the head symbols of '
     'the conclusion under .lake/packages/mathlib (e.g. `integral_pos`, `exists_lt_map_eq`, `Intersecting`, '
     '`card_le_mul`) and probes `exact?` / `apply?` on the goal after `funext` / `intro`; replacing a 100-line '
     'construction by one to three library calls produced the largest gains.', _src('04', '10', '13', '14')),
)


# The proof shape of each route rule as a `fill` skeleton: CAPITALISED words stand for this proof's own names, each
# `sorry` is a hole the `fill` helpers close. A fast-start first turn combines the skeletons of the triggered rules into
# one skeleton (at most three holes) and sends it to `fill`: in the 2026-10-28 runs the agents, told the rules in
# words, rarely carried a route out (02 never wrote the sublist relation; 06 switched to the basis but kept the calc).
# The first skeleton run (2026-10-28, 02 at 94.49) failed where holes were too big (06 left the whole basis-vector case
# as one hole; helpers pasted the old calc) or lines outside the holes guessed arm names (08): the first-turn text
# now asks to nest skeletons, keep holes small and keep arm names inside holes; the calc and recursion skeletons
# split their last steps into small holes. After the second skeleton run (77.16) the endpoints were 1.2-2.8x the best
# proofs' length on the same routes (02 24/19 tokens, 04 151/87, 06 559/208, 07 376/134, 08 276/149): the skeletons now
# carry the short form of those routes (04's composed contradiction and `choose`, 06's calc as simp only calls, 07's one
# shared arm, 08's unstructured arms with `apply symm`), and the first turn asks for the final short form.
SKELETONS = {
    r'induction \w+ <;>\s*simp|unfold \w+\s*\n\s*split':
        'intro H            -- `rintro -` when H is not needed\n'
        'fun_induction F    -- F: the function the goal is about\n'
        'all_goals sorry',
    r'List\.Subset|List\.subset|subset_append|Subset\.app':
        'rintro -\n'
        'apply List.Sublist.subset\n'
        'fun_induction F\n'
        'any_goals apply List.nil_sublist\n'
        'any_goals repeat apply List.Sublist.append\n'
        'all_goals sorry',
    r'case left|case right|follow_fst|follow_snd':
        'refine SYMM_LEMMA ▸ ⟨_, INTRO, ?_⟩   -- one direction; the lemma gives the other\n'
        'sorry',
    r'{self}':
        'intro A B C H1 H2\n'
        'induction H1 generalizing C   -- unstructured: the IHs replace the recursive calls\n'
        'all_goals cases H2\n'
        'any_goals exact ⟨_, .refl _, by constructor⟩   -- the trivial joins at once\n'
        'sorry               -- per arm: obtain rfl := IRREDUCIBLE _ h / obtain h := h₁.par h₂, then one shared closer',
    r'Join|[Dd]iamond|[Cc]onfluen':
        'apply symm          -- after the first block: the mirrored arms become the first ones\n'
        'sorry\n'
        'all_goals exact ⟨_, H, by constructor⟩   -- H prepared under one name in every arm',
    r'cases ih|ih rfl':
        'generalize eq : [] = Γ at der\n'
        'induction id der <;> subst_vars\n'
        'case\' C1 l r ih ihr | C2 l _ ih | C3 ih _ =>   -- EVERY arm whose IH gives value-or-step, in ONE arm\n'
        '  obtain v | ⟨_, h⟩ := ih rfl ‹_› <;> try\n'
        '    right\n'
        '    try first | cases l.CANONICAL_FORM_1 v | cases l.CANONICAL_FORM_2 v\n'
        '    all_goals constructor <;> first | apply STEP_1 | apply STEP_2 | constructor\n'
        'any_goals apply_rules\n'
        'all_goals sorry     -- side goals: grind; a step goal: its constructor term, not `exists X; grind`',
    r'refine ⟨|And\.intro|^\s*exists ':
        'exact fun H1 H2 => ⟨_, rfl, by sorry, by sorry⟩',
    r'span_induction|Basis\.mem_span':
        'rewrite [← B.linearCombination_repr Y, ← B.linearCombination_repr X]\n'
        'simp only [Finsupp.linearCombination_apply, Finsupp.sum_mul, Finsupp.mul_sum, map_finsuppSum,\n'
        '  Algebra.smul_mul_assoc, mul_smul_comm, LinearMap.map_smul, AlgHom.map_smul_of_tower, BASIS_ELEMENT_LEMMAS]\n'
        'congr! -closePost 8\n'
        '-- the basis-vector case WITHOUT the old calc: its rewrites as two or three simp only calls\n'
        'conv_lhs => simp (disch := simp_all only [SIDE_FACTS]) only [↓EXPANSION_LEMMA, LEMMAS_OF_THE_CALC_STEPS]\n'
        'simp only [REASSOCIATION_LEMMAS, SIGN_LEMMA, ← smul_sub]\n'
        'by_cases H : SPLIT  -- the original\'s final case split\n'
        '· sorry\n'
        '· sorry',
    r'ContDiffBump|HasContDiffBump':
        'funext x\n'
        'apply inner_self_eq_zero\'.1 ∘ real_inner_self_nonneg\'.eq_of_not_lt\'   -- unprimed in plain Mathlib\n'
        'intro hpos\n'
        'choose _ h using exists_contDiff_tsupport_subset $\n'
        '  (HCONT.inner\' _ _ continuous_const).continuousAt.eventually_const_lt hpos\n'
        'apply (HG _ $ .smul_right ⟨h.2.2.1, h.2.1⟩ contDiff_const).not_gt\n'
        'simp_rw [inner_smul_right\']\n'
        'apply (h.2.2.1.continuous.mul $ by fun_prop).integral_pos_of_hasCompactSupport_nonneg_nonzero h.2.1.mul_right\n'
        '· sorry             -- nonnegativity, from the support\n'
        '· sorry             -- nonzero at the point',
    r'Set\.Finite|Function\.Injective|Infinite':
        'obtain ⟨i, j, hij, he⟩ := (Set.Finite.pi\' fun _ => Set.finite_Icc LO HI).exists_lt_map_eq_of_forall_mem\n'
        '  (f := WINDOW) (by sorry)\n'
        'sorry',
    r'∩ \w+ ≠ ∅|ᶜ|Intersecting':
        'have hmax := (Set.Intersecting.is_max_iff_card_eq HINTER).mp (by sorry)\n'
        'sorry',
    r'sInf':
        'obtain ⟨⟨g, hg⟩, -, h⟩ : sInf _ ∈ _ := Nat.sInf_mem $ Set.univ_nonempty.image _\n'
        'sorry',
    r'\bcalc\b':
        '-- in place of the whole calc (inside the hole another skeleton leaves for that case, if any); no\n'
        '-- intermediate `_ = …` terms survive: every step becomes lemmas in a simp only list\n'
        'unfold OPERATORS    -- the operators the calc steps unfold\n'
        'conv_lhs => simp (disch := simp_all only [SIDE_FACTS]) only [↓FIRST_REWRITE, LEMMAS_OF_THE_CALC_STEPS]\n'
        'simp only [LEMMAS_FOR_THE_REST, fun A B => by sorry]   -- a needed equation proved inline as a simp argument\n'
        'by_cases H : SPLIT  -- only if the original ends in a case split; drop otherwise\n'
        '· sorry             -- ring1 / field_simp / congr 1 + the sign lemma\n'
        '· sorry',
    r'\.of_le|Differentiable|ContDiff':
        'have h3 := contDiff_infty.1 HA 3   -- once; weaken with .of_succ / .of_le\n'
        'sorry',
    r'(cases|induction) \w+ with\s*\n\s*\| zero|strong_induction':
        'induction N, HN using Nat.le_induction with\n'
        '| base => sorry\n'
        '| succ n hn ih => sorry',
    r'∣|dvd':
        'exact (Int.isCoprime_iff_gcd_eq_one (n := M)).2 rfl |>.pow_right |>.dvd_of_dvd_mul_right (by sorry)',
    r'∑':
        'have u : ∀ A B I, SUM_IDENTITY := by sorry\n'
        'simp only [u] at H\n'
        'sorry',
}

# --golf-skeletons stable (default): the first-turn skeletons of the second skeleton run (explicit arguments, compile at
# once); the short forms above become golf targets for the later patch turns. In the short-form run (2026-10-28, 76.90)
# fill refused 9 of 15 first skeletons for errors outside the holes (`_` left metavariables, a stuck instance,
# fun_prop failed): the best proofs' short forms were found by iterating, not in one shot. --golf-skeletons short
# uses the short forms in the first turn (that run).
STABLE_SKELETONS = dict(SKELETONS, **{
    r'{self}':
        'intro A B C H1 H2\n'
        'induction H1 generalizing C <;> cases H2   -- the induction hypotheses replace the recursive calls\n'
        'all_goals sorry     -- or close the trivial arms first (`any_goals exact ⟨_, .refl _, by constructor⟩`)',
    r'cases ih|ih rfl':
        'generalize eq : [] = Γ at der\n'
        'induction id der <;> subst_vars\n'
        'all_goals sorry',
    r'span_induction|Basis\.mem_span':
        'rw [← B.linearCombination_repr X, ← B.linearCombination_repr Y]\n'
        'simp only [Finsupp.linearCombination_apply, Finsupp.sum_mul, Finsupp.mul_sum, map_finsuppSum,\n'
        '  Algebra.smul_mul_assoc, mul_smul_comm, map_smul]\n'
        'congr! -closePost 8\n'
        'sorry               -- the single basis-vector case',
    r'ContDiffBump|HasContDiffBump':
        'funext x\n'
        'apply inner_self_eq_zero.1 ∘ real_inner_self_nonneg.eq_of_not_lt   -- primed names for a project class\n'
        'intro hpos\n'
        'choose _ h using exists_contDiff_tsupport_subset (HCONT.continuousAt.eventually_const_lt hpos)\n'
        'apply (HG _ (by sorry)).not_gt\n'
        'sorry               -- Continuous.integral_pos_of_hasCompactSupport_nonneg_nonzero',
    r'\bcalc\b':
        '-- in place of the whole calc (inside the hole another skeleton leaves for that case, if any):\n'
        'unfold OPERATORS    -- the operators the calc steps unfold\n'
        'simp (disch := fun_prop) only [LEMMAS_THE_CALC_STEPS_USE] at *   -- copy every lemma name the calc steps use\n'
        'by_cases H : SPLIT  -- only if the original ends in a case split; drop otherwise\n'
        '· sorry             -- ring1 / field_simp / a second simp only\n'
        '· sorry',
})
# --golf-skeletons mixed (user's choice, 2026-10-29): per rule, the version that scored best where it fired: the short
# forms for the rules that fire on 04, 07 and 08 (test function, value-or-step arm, recursion, symmetric relation) and
# the first versions for the rules that fire on 02 and 06 (fun_induction and sublist: one version throughout; span:
# the first version; calc: the first and second versions). Chosen by rule, so a new theorem showing a pattern gets
# the same skeleton. A tuple holds several versions of one rule: agent k of a problem takes version k mod len, so the
# agents try them side by side and the gate keeps the best measured proof. The third version of the calc, value-or-step,
# recursion and symmetric-relation rules is probe-first (ProbeFirst). calc: in the eight fast-start runs no 06
# candidate of ~430 dropped the calc (one whole body per turn, a patch would quote its 30 lines, +0.1 patches inside it
# won every turn); the two US$10 whole-body runs did, at agent turn 7, by probing the rewrite chain with `done`,
# reading the goal it printed and closing it in the next turn; the probe-first agent did it at its third turn of the
# first US$3 run (06 77.57). 07 / 08: their turn-1 skeletons were refused for guessed names and closers outside the
# holes (a `case'` binding in the wrong position, `by constructor <;> assumption`), and 08's `apply symm` route came
# only at agent turn 4 after US$3.98; a probe of the induction head lists every arm with its real hypothesis names.
# Each version says what its probe body holds (`write`): told only to stop at the first `done`, the 06 agent of the
# second run stopped before the calc and pasted the old calc back (06 63.85; 07 73.08 and 08 74.38 took their routes).
class ProbeFirst(str):
    """A version for one agent that probes before it writes: the agent writes the whole body with `write` (the
    skeleton in place of the old part, up to its `done`), sends it to `probe` (the error lists the goals left there,
    with their hypothesis names), then does `task` and measures the whole body. While `pending(name, best body)` holds
    (the best keeps the old shape) the agent may write whole bodies and probe without measuring."""

    def __new__(cls, skeleton, write, task, pending):
        self = super().__new__(cls, skeleton)
        self.write, self.task, self.pending = write, task, pending
        return self


FIRST_CALC_SKELETON = ('unfold OPERATORS    -- the operators the calc steps unfold\n'
                       'simp (disch := fun_prop) only [LEMMAS_THE_CALC_STEPS_USE] at *\n'
                       'sorry               -- ring1 / field_simp / a second simp only')
PROBE_CALC_SKELETON = ProbeFirst(
    '-- in place of the whole calc, inside the case it proves:\n'
    'have H := SIDE_LEMMA ARGS   -- each fact a calc step proves on the way, named once\n'
    'simp only [EVERY_LEMMA_THE_CALC_STEPS_USE, H]   -- the rewrites of all the steps, in one call\n'
    'done                -- probe: the error prints the goal left; close it in the next turn',
    'the collapsed calc (its skeleton, up to `done`) IN PLACE of the old calc: never paste the old calc back, and '
    'put `done` only where that skeleton has it',
    'put the steps that close the goal it prints in place of `done` (the original\'s final case split, ring1 / '
    'module / a second simp only)',
    lambda name, body: bool(re.search(r'\bcalc\b', body)))
PROBE_PROGRESS_SKELETON = ProbeFirst(
    'generalize eq : [] = CTX at DER\n'
    'induction id DER <;> subst_vars\n'
    'done                -- probe: the error lists every arm with its hypotheses, in binding order',
    'only the induction head (its skeleton, up to `done`) IN PLACE of all the old arms',
    'write ONE `case\'` arm for every arm whose induction hypothesis gives value-or-step, binding by the positions '
    'the error shows (`_` for the others), and close each step goal with its constructor term',
    lambda name, body: "case'" not in body)
PROBE_RECURSION_SKELETON = ProbeFirst(
    'intro A B C H1 H2\n'
    'induction H1 generalizing C <;> cases H2   -- unstructured: no `with` arms, no guessed names\n'
    'done                -- probe: the error lists every arm left, in order, with its hypotheses',
    'only the unstructured induction head (its skeleton, up to `done`) IN PLACE of all the old arms',
    'close the trivial arms at once (`any_goals exact ⟨_, .refl _, by constructor⟩`), then each kind of arm with one '
    'closer, using the order and the hypothesis names the error shows (`rename_i`, `rotate_left`, `iterate n`)',
    lambda name, body: _fires('{self}', name, body))
PROBE_SYMM_SKELETON = ProbeFirst(
    '-- next turn, at the first mirrored arm of the list the probe printed:\n'
    'apply symm          -- the mirrored goal becomes one the first block closes: one closer serves both halves\n'
    'all_goals exact ⟨_, H, by constructor⟩   -- H prepared under one name in every arm',
    '',
    'reach the first mirrored arm (`rotate_left` / `iterate n`) and `apply symm` there, so one closer serves both '
    'halves',
    lambda name, body: not re.search(r'\bsymm\b', body))
MIXED_SKELETONS = dict(SKELETONS, **{
    r'span_induction|Basis\.mem_span': STABLE_SKELETONS[r'span_induction|Basis\.mem_span'],
    r'\bcalc\b': (FIRST_CALC_SKELETON, STABLE_SKELETONS[r'\bcalc\b'], PROBE_CALC_SKELETON),
    r'cases ih|ih rfl': (SKELETONS[r'cases ih|ih rfl'],)*2 + (PROBE_PROGRESS_SKELETON,),
    r'{self}': (SKELETONS[r'{self}'],)*2 + (PROBE_RECURSION_SKELETON,),
    r'Join|[Dd]iamond|[Cc]onfluen': (SKELETONS[r'Join|[Dd]iamond|[Cc]onfluen'],)*2 + (PROBE_SYMM_SKELETON,),
})
SKELETON_STYLES = ('stable', 'short', 'mixed')
SKELETON_TABLES = {'stable': STABLE_SKELETONS, 'short': SKELETONS, 'mixed': MIXED_SKELETONS}


def _version(entry, agent: int):
    """Agent `agent`'s version of a skeleton entry: one of a tuple's versions in turn, else the entry itself."""
    return entry[agent % len(entry)] if isinstance(entry, tuple) else entry


def _fires(trigger, name: str, proof: str, long=False) -> bool:
    if trigger == '{long}':
        return long
    return bool(trigger) and bool(re.search(trigger.replace('{self}', re.escape(name.split('.')[-1]) + r'\b'),
                                            proof, re.M))


def fired_rules(name: str, ref_tokens: int, *, loo=True, proof='') -> list:
    """The rules of the original's length class (`ref_tokens` Arena tokens) whose trigger matches theorem `name`'s
    original proof `proof`. With `loo` a rule read off `name` alone is withheld (leave-one-out); without it the rules
    read off `name`'s own best proof are included."""
    long = ref_tokens > LONG_PROOF_TOKENS
    return [text for trigger, text, sources in (LONG_LESSONS if long else SHORT_LESSONS)[1:]
            if (not loo or set(sources) - {name}) and _fires(trigger, name, proof, long)]


def fired_skeletons(name: str, ref_tokens: int, *, loo=True, proof='', style='short', agent=0) -> list:
    """Agent `agent`'s first-turn skeletons of the fired rules that have one, in rule order: SKELETONS (style
    'short'), STABLE_SKELETONS (style 'stable') or MIXED_SKELETONS (style 'mixed')."""
    table = SKELETON_TABLES.get(style, SKELETONS)
    long = ref_tokens > LONG_PROOF_TOKENS
    return [_version(table[trigger], agent) for trigger, text, sources in (LONG_LESSONS if long else SHORT_LESSONS)[1:]
            if trigger in table and (not loo or set(sources) - {name}) and _fires(trigger, name, proof, long)]


def short_forms(name: str, ref_tokens: int, *, loo=True, proof='') -> list:
    """The short forms (SKELETONS) of the fired rules whose stable first-turn skeleton differs: golf targets."""
    long = ref_tokens > LONG_PROOF_TOKENS
    return [SKELETONS[trigger] for trigger, text, sources in (LONG_LESSONS if long else SHORT_LESSONS)[1:]
            if SKELETONS.get(trigger) not in (None, STABLE_SKELETONS.get(trigger))
            and (not loo or set(sources) - {name}) and _fires(trigger, name, proof, long)]


def distilled_for(name: str, ref_tokens: int, *, loo=True, proof='') -> str:
    """The PLAYBOOK part for the fired rules ('' when none fires); `ref_tokens` picks the length-class preamble."""
    fired = fired_rules(name, ref_tokens, loo=loo, proof=proof)
    if not fired:
        return ''
    own = LONG_LESSONS if ref_tokens > LONG_PROOF_TOKENS else SHORT_LESSONS
    return ('RULES read off the best known proofs (concrete: the lemma or tactic to use). ' + own[0]
            + '\nTRIGGERED by this proof (its text shows the pattern): the route agent tries these FIRST, before local '
              'golf:\n' + '\n'.join('- ' + t for t in fired))


# --golf-fast-start: in the US$3 runs of 2026-10-25..28 the first promotion on 02/04/06/07 came after 40-70% of the
# budget (call ~9-12 of 13-25): the prompt said "session 1/8, turn 1/14" while the money allowed ~7 turns per agent,
# so first turns only grepped, read and probed (in 21 problem runs only 2 first turns measured a candidate). Fast start
# shows the money left instead of the turn counter, asks for a measured candidate in every turn, and has every agent
# combine ALL triggered rules into one candidate in its first turn (the best known proofs combine them: fun_induction
# with the sublist relation, the basis representation with the collapsed calc). Its first run (2026-10-28) hit early
# (first gain at call 1-4) but paid 22% more per call: every turn wrote two or three whole bodies. With the patch
# format, FAST_START_PATCH_RULE allows one whole body per turn and asks for the other candidates as patches.
FAST_START_RULES = (
    'BUDGET RULES (money, not turns, ends this problem; the budget line at the end of every prompt says how much is '
    'left):\n'
    '- Every turn measures at least one complete candidate (`measure`); your first turn measures at least two. Send '
    'grep, read, probe and history in the same turn as a candidate, never alone: a turn that measures nothing is a '
    'wasted call.\n'
    '- Batch independent variants into one turn (they compile in parallel and cost no extra call).')
FAST_START_PATCH_RULE = ('- At most ONE ```lean whole body per turn; every further candidate is a ```patch of the CURRENT BEST '
                         '(a whole body costs its full length in output, a patch only the lines it changes).')
FAST_START_CALL_USD = 0.12       # mean booked cost of one golf call in the US$3 sim runs, until this run has its own


def playbook_for(name: str, stored=(), *, loo=True, extra=()) -> str:
    """The PLAYBOOK section for theorem `name`: the built-in LESSONS (plus `extra`, e.g. EXTRA_LESSONS) and the
    memory's stored lessons (`stored`, rows of lessons.jsonl). With `loo` the lessons learned on `name` are withheld."""
    rows = list(LESSONS) + list(extra) + [(r['text'], tuple(r.get('sources', ()))) for r in stored]
    kept = [text for text, sources in rows if not (loo and name in sources)]
    return ('PLAYBOOK (what paid on this benchmark; price every idea with the exchange rate first):\n'
            + '\n'.join('- ' + t for t in kept))


FOCI = ('Focus: golf the CURRENT best proof locally: ablate steps and lemma lists, narrow simp sets and '
        'dischargers, cheaper closers, `$`/`_`/inlining, merge branches.',
        'Focus: find a DIFFERENT proof route (ROUTES 1-5): upstream and sibling proofs, library lemmas that '
        'state the goal, other induction shapes, then golf the new route.',
        'Focus: PROFILE first (probe with "heartbeats": true, cutting the proof with sorry) to find which '
        'steps cost the heartbeats, then attack the most expensive step with cheaper alternatives.',
        'Focus: LENGTH is where the points are: restructure for fewer tokens (term mode, one library lemma '
        'instead of a block, merged branches, `<;>`, anonymous constructors, dropped type ascriptions), '
        'accepting heartbeats when the exchange rate says the trade pays.',
        'Focus: REWRITE from scratch for length. Do not edit the current best line by line: design the '
        'shortest plausible proof SKELETON (the key library lemmas, the induction/cases shape, term mode where '
        'possible) with each subgoal you cannot close at once left as a tactic `sorry`, check the skeleton with '
        'probe, then send it to `fill` so helper agents close every hole, and measure. Aim for L <= {target} '
        'tokens; a skeleton that cannot get there is not worth filling.',
        'Focus: HEARTBEATS of the current best without giving back its length. Profile it (probe with '
        '"heartbeats": true), then cut each expensive automation call (`grind`, `simp_all`, `aesop`, a wide '
        '`simp`, a `<;>` fan-out) out as a tactic `sorry` hole and send the body to `fill`: the helpers close '
        'each hole and fill keeps the closer with the best SCORE (tokens and heartbeats), so a cheap explicit '
        'closer replaces the expensive one.')
FOCUS_NAMES = {'local': 0, 'route': 1, 'profile': 2, 'length': 3, 'rewrite': 4, 'speed': 5}


def foci_for(agents: int, len_left: float, hb_left: float) -> list[str]:
    """One focus per agent, chosen by where the remaining points are: `len_left`/`hb_left` are the points
    still available on each axis (100/3 x L/R and 100/3 x H/RH). A third agent profiles heartbeats only when
    that axis holds at least half as many points as length; otherwise it works on length too."""
    third = FOCI[2] if hb_left >= 0.5*len_left else FOCI[3]
    order = [FOCI[0], FOCI[1], third, FOCI[3] if third is FOCI[2] else FOCI[2]]
    return [order[k % len(order)] for k in range(agents)]

JSON_BLOCK = re.compile(r'```json\s*\n(.*?)```', re.S)
LEAN_BLOCK = re.compile(r'```(?:lean4?|Lean)\s*\n(.*?)```', re.S)

# --golf-candidate-format patch (RADA v1, anchored patches): a candidate may be a ```patch block, a JSON list of
# edits of the CURRENT BEST the turn was shown, instead of a whole ```lean body. The harness rebuilds the body, so
# every tool still receives a whole body; a patch that does not apply rejects its action with the reason.
CANDIDATE_BLOCK = re.compile(r'```(lean4?|Lean|patch)\s*\n(.*?)```', re.S)
TOOLS_LEAN = ('TOOLS. Reply with a short plan, then ONE ```json block {"actions": [...]} with 1-6 actions, then any\n'
              '```lean blocks the actions reference as "@1", "@2", ... (1-based, in order). "body": "best" means the\n'
              'current best proof.\n')
TOOLS_PATCH = """TOOLS. Reply with a short plan, then ONE ```json block {"actions": [...]} with 1-6 actions, then any
candidate blocks the actions reference as "@1", "@2", ... (1-based, in order). "body": "best" means the
current best proof.
CANDIDATE BLOCKS. A candidate is a ```patch block (for a candidate that changes a few places of the CURRENT
BEST) or a ```lean block holding a whole proof body (for one that rewrites most of it). "@k" names the k-th
candidate block, ```patch or ```lean, counted in order of appearance in your reply.
A ```patch block holds a JSON list of edits to the CURRENT BEST proof:
[{"replaced_text": "<verbatim, unique substring of the current best>", "replacement": "<new text>"}, ...]
The harness applies the edits of each ```patch block, on their own, to the CURRENT BEST, in order, each to the
result of the edits before it, and uses the resulting body. Rules:
1. Each replaced_text must occur exactly once in the text it is applied to: copy it verbatim, with its
   indentation and line breaks (in JSON a line break is written \\n).
2. Everything outside the replaced texts stays byte-identical.
"""
TAIL_LEAN, TAIL_PATCH = 'then the ```lean blocks.', 'then the candidate blocks.'
# --golf-candidate-format adaptive: golf as is while the best proof is long, RADA patches with several variants per
# spot once it has shrunk. In our clean US$3 runs (2026-10-25) promotions changed a median 6-33 lines while
# the best was above 60% of the original length and a median 1 line (70% of them 1-2 lines) below it.
VARIANTS = """VARIANTS. When you edit one spot of the CURRENT BEST, send 3-5 alternative edits of that same spot (other
tactics, other argument lists, other orderings), each in its own ```patch block with its own measure action. The
harness compiles them in parallel and promotes the best; a variant that fails costs only its compile.
"""
TOOLS_PATCH_VARIANTS = TOOLS_PATCH + VARIANTS
# Foci whose work is local editing of the current best: they switch to patches + variants in the fine phase.
PATCH_FOCI = ('local', 'speed', 'profile')
CANDIDATE_FORMATS = ('lean', 'patch', 'adaptive')


class BadPatch(str):
    """A ```patch block that did not apply: an action naming it is rejected with this message."""


def apply_patches(base: str, text: str) -> str:
    """One ```patch block applied to `base`: each replaced_text must occur exactly once in the text so far
    (the solver's anchoring rule, core.apply_patch). Raises ValueError naming the first patch that fails."""
    try:
        data = json.loads(text)
    except ValueError as exc:
        raise ValueError(f'the patch block is not valid JSON ({exc})')
    if isinstance(data, dict):
        data = data.get('patches', [data] if 'replaced_text' in data else None)
    if not isinstance(data, list) or not data:
        raise ValueError('a patch block must be a JSON list of {"replaced_text", "replacement"} objects')
    cur = base
    for k, p in enumerate(data, 1):
        if not (isinstance(p, dict) and isinstance(p.get('replaced_text'), str) and p['replaced_text']
                and isinstance(p.get('replacement'), str)):
            raise ValueError(f'patch {k} needs a non-empty "replaced_text" and a "replacement" string')
        found = cur.count(p['replaced_text'])
        if found != 1:
            raise ValueError(f'patch {k}: its replaced_text occurs {found} times in the current best '
                             '(after the patches before it); it must occur exactly once')
        cur = cur.replace(p['replaced_text'], p['replacement'], 1)
    return cur


def parse_patch_reply(text: str, base: str) -> tuple[list[dict], list[str]]:
    """(actions, candidate bodies) of a reply in the patch format: ```lean blocks as whole bodies, ```patch
    blocks applied to `base` (the CURRENT BEST shown in that turn's prompt), in order of appearance."""
    actions, _ = parse_reply(text)
    blocks = []
    for kind, body in CANDIDATE_BLOCK.findall(text):
        if kind.lower().startswith('lean'):
            blocks.append(body.rstrip() + '\n')
            continue
        try:
            blocks.append(apply_patches(base.rstrip(), body).rstrip() + '\n')
        except ValueError as exc:
            blocks.append(BadPatch(f'patch block did not apply: {exc}'))
    return actions, blocks


def parse_reply(text: str) -> tuple[list[dict], list[str]]:
    """(actions, lean blocks) of one agent reply. The LAST json block holds the actions."""
    blocks = JSON_BLOCK.findall(text)
    if not blocks:
        raise ValueError('no ```json block with {"actions": [...]} found')
    data = json.loads(blocks[-1])
    actions = data.get('actions') if isinstance(data, dict) else data
    if not isinstance(actions, list) or not all(isinstance(a, dict) and 'tool' in a for a in actions):
        raise ValueError('"actions" must be a list of {"tool": ...} objects')
    return actions[:6], [b.rstrip() + '\n' for b in LEAN_BLOCK.findall(text)]


def clip(text: str, n: int) -> str:
    text = str(text)
    return text if len(text) <= n else text[:n] + f' …[{len(text)-n} chars cut]'


class GolfPipeline(CorePipeline):
    """`rma reduce --mode golf`; shares state.json, scoring and export with `--mode rma`."""

    def __init__(self, root: Path, verifier, backend, *, model, agents=3, sessions=2, turns=16,
                 context_tokens=40000, compile_jobs=4, timeout_factor=3.0, timeout_floor=300,
                 knowledge=None, playbook=None, memory=None, loo=False, stagger=600, foci=None, fill_n=3,
                 candidate_format='lean', switch_ratio=0.6, lessons='base', distilled_loo=True, fast_start=False,
                 skeleton_style='stable', seed_notes=None, no_first_turn=False, long_proof=None, length_first=False,
                 effort_schedule=None):
        super().__init__(root, verifier, backend, model=model, context_budget=context_tokens, rounds=1,
                         compile_jobs=compile_jobs, timeout_factor=timeout_factor, timeout_floor=timeout_floor,
                         knowledge=knowledge, playbook=playbook)
        self.agents, self.sessions, self.turns = max(1, agents), max(1, sessions), max(1, turns)
        self.context_tokens = int(context_tokens)
        # memory: a GolfMemory (rma/reduction/memory.py) read at the start of every problem and written by every
        # measure, note and promotion; loo: leave-one-out replay (no own-theorem memory or lessons).
        self.memory, self.loo = memory, loo
        self.stagger = float(stagger or 0)
        # foci: explicit focus names per agent (FOCUS_NAMES), cycled; None chooses them by remaining points.
        # fill_n: alternatives each `fill` helper proposes for its hole.
        unknown = [f for f in (foci or ()) if f not in FOCUS_NAMES]
        if unknown:
            raise ValueError(f'unknown golf focus {unknown}; choose from {sorted(FOCUS_NAMES)}')
        self.foci, self.fill_n = list(foci or ()), max(1, int(fill_n))
        # candidate_format: 'lean' (whole bodies, golf as is), 'patch' (RADA v1: anchored edits of the best) or
        # 'adaptive' (lean while the best is longer than switch_ratio x the original proof; below it, agents with a
        # PATCH_FOCI focus write patches with 3-5 variants per spot and the others keep whole bodies).
        if candidate_format not in CANDIDATE_FORMATS:
            raise ValueError(f'unknown golf candidate format {candidate_format!r}; choose from {CANDIDATE_FORMATS}')
        if not 0 < float(switch_ratio) <= 1:
            raise ValueError(f'switch_ratio must be in (0, 1], got {switch_ratio}')
        self.candidate_format, self.switch_ratio = candidate_format, float(switch_ratio)
        # lessons: 'base' (golf's built-in LESSONS, the prompt as before), 'extended' (+ EXTRA_LESSONS) or
        # 'distilled' (extended + the length-class lessons of distilled_for).
        if lessons not in ('base', 'extended', 'distilled'):
            raise ValueError(f'unknown golf lessons {lessons!r}; choose base, extended or distilled')
        self.lessons, self.distilled_loo = lessons, bool(distilled_loo)
        # fast_start: FAST_START_RULES, the money left in place of the turn counter, one triggered rule per agent
        # for its first turn.
        self.fast_start = bool(fast_start)
        # skeleton_style: 'stable' (first-turn skeletons that compile at once, short forms as later golf targets),
        # 'short' (the short forms in the first turn) or 'mixed' (MIXED_SKELETONS: per rule the chosen version, one
        # per agent where a rule has several).
        if skeleton_style not in SKELETON_STYLES:
            raise ValueError(f'unknown skeleton style {skeleton_style!r}; choose {" or ".join(SKELETON_STYLES)}')
        self.skeleton_style = skeleton_style
        # seed_notes: {theorem: notes} of an earlier stage of the same scheme; no_first_turn: a later stage golfs the
        # proof it was given, so it skips the fast start's whole-candidate task.
        self.seed_notes, self.no_first_turn = seed_notes or {}, bool(no_first_turn)
        # long_proof: (tokens, effort): a start proof of at least `tokens` arena tokens is golfed at `effort`; on long
        # proofs replies often spend all of max_tokens on reasoning and write nothing (putnam_2007_a1: 14 of 14 at high).
        if long_proof and long_proof[1] not in ('low', 'medium', 'high', 'xhigh', 'max'):
            raise ValueError(f'unknown effort {long_proof[1]!r} for long proofs')
        self.long_proof = (int(long_proof[0]), long_proof[1]) if long_proof else None
        self.length_first = bool(length_first)
        # effort_schedule: the effort of each turn of a session, the last one repeated; a problem golfed at the
        # long-proof effort keeps it on every turn. Empty: every turn at the backend's effort.
        if any(e not in ('low', 'medium', 'high', 'xhigh', 'max') for e in effort_schedule or ()):
            raise ValueError(f'unknown effort in the schedule {effort_schedule!r}')
        self.effort_schedule = tuple(effort_schedule or ())

    # ------------------------------------------------------------------ the per-problem run
    def problem(self, pid: str, entry: dict, initial: str, *, official=None, resume=False, max_rounds=None,
                deadline=None):
        folder = self.root/'problems'/pid; (folder/'golf').mkdir(parents=True, exist_ok=True)
        statefile = folder/'state.json'
        backend = self.dispatch(pid)
        lock = threading.RLock()

        # Versions: the measurement toolchain (pin) and the other local listed ones (checkable).
        versions, local = listed_versions(entry), self.local_versions(entry)
        if not versions:
            versions = [local[0] if local and local[0] else 'local']; local = [versions[0]] + local[1:]
        want = getattr(self, 'measure_versions', {}).get(pid)
        if want is None:
            pin = 0
        elif want in local and want in versions:
            pin = local.index(want)
        else:
            raise ValueError(f'{pid}: --measure-version {want} is not a configured, listed toolchain')
        checkable = [i for i, v in enumerate(local) if i != pin and v in versions]
        unverified = [v for v in versions if v not in local]
        timing = {'baseline_seconds': None}

        def limit():
            base = timing['baseline_seconds']
            if not base:
                return None
            cap = getattr(self.verifier, 'timeout', None)
            derived = max(self.timeout_floor, self.timeout_factor*float(base))
            return min(float(cap), derived) if cap else derived

        def compile(body, **kw):
            kw.setdefault('version', pin)
            if limit() and accepts(self.verifier, 'timeout'):
                kw.setdefault('timeout', limit())
            if not accepts(self.verifier, 'messages'):
                kw.pop('messages', None)
            if not accepts(self.verifier, 'probe'):
                kw.pop('probe', None)
            m = self.verifier.verify(entry, body, **kw)
            if not m.tokens_arena:
                m.tokens_arena = arena_tokens(body)
            return m

        # Baseline or resume: the same state.json fields as --mode rma, so export and resume interoperate.
        initial_body = proof_body(entry['statement'], initial)
        if statefile.exists():
            if not resume:
                raise ValueError(f'{pid} exists; use --resume')
            state = json.loads(statefile.read_text())
            if state['initial_hash'] != digest(initial_body):
                raise ValueError('Resume baseline changed')
            baseline, best = Measurement(**state['baseline']), Measurement(**state['best'])
            bestbody = state['best_body']
            check = compile(bestbody, measure=False)
            if not check.valid or check.proof_sha256 != best.proof_sha256:
                raise ValueError('Saved best proof failed resume integrity verification')
            timing['baseline_seconds'] = state.get('baseline_seconds') or baseline.seconds or None
            state['stop_reason'] = None
        else:
            baseline = compile(initial_body)
            atomic_json(folder/'baseline.measurement.json', baseline.summary())
            (folder/'baseline.log').write_text(baseline.log)
            if not baseline.valid:
                raise ValueError(f'Baseline does not compile for {pid}; see log')
            timing['baseline_seconds'] = baseline.seconds or None
            bestbody, best = initial_body, baseline
            state = {'mode': 'golf', 'initial_hash': digest(initial_body), 'baseline': asdict(baseline),
                     'best_body': bestbody, 'best': asdict(best), 'round': 0, 'seen': [digest(bestbody)],
                     'history': [], 'attempts': [], 'stop_reason': None, 'pool': [],
                     'baseline_seconds': timing['baseline_seconds']}
        if 'baseline_versions' not in state:
            state['baseline_versions'] = [local[pin]] + [local[i] for i in checkable
                                                         if compile(initial_body, measure=False, version=i).valid]
        long_start = bool(self.long_proof and backend is not self.backend
                          and (baseline.tokens_arena or 0) >= self.long_proof[0])
        if long_start:
            backend.effort = self.long_proof[1]          # this problem's view only; the others keep --effort
        schedule = () if long_start else self.effort_schedule
        if schedule and 'effort' not in inspect.signature(backend.__call__).parameters:
            raise ValueError('--golf-effort-schedule needs a backend that takes the effort of each call')
        ref_tokens = int(entry.get('proof_length') or 0) or baseline.tokens_arena
        if official:
            ref_hb, basis = parse_official(official)['ref_heartbeats'], 'official reference row'
        else:
            if 'reference_heartbeats' not in state:
                try:
                    original = compile(proof_body(entry['statement'], entry['src']))
                    state['reference_heartbeats'] = original.heartbeats if original.valid else None
                except ValueError:
                    state['reference_heartbeats'] = None
            ref_hb, basis = state['reference_heartbeats'], 'original proof measured locally'
        if not ref_hb:
            raise ValueError(f'No reference heartbeat count for {pid}: the problem score is undefined')
        golf = state.setdefault('golf', {'notes': [], 'sessions': {}, 'measured': {}})
        if not golf['notes']:
            golf['notes'] = list(self.seed_notes.get(entry['name'], []))
        cur = {'body': bestbody, 'm': best}

        def axes(m, passed=None):
            return problem_score(tokens=m.tokens_arena, heartbeats=m.heartbeats, ref_tokens=ref_tokens,
                                 ref_heartbeats=ref_hb, listed=len(versions),
                                 passed=len(versions)-len(unverified) if passed is None else passed)

        def scores():
            improved = digest(cur['body']) != state['initial_hash']
            ok_base = len([v for v in versions if v in state['baseline_versions']])
            ok_best = len([v for v in versions if v in local]) if improved else ok_base
            bounds = lambda m, ok: {'lower': axes(m, ok).as_dict(), 'upper': axes(m, ok+len(unverified)).as_dict()}
            return {'baseline': bounds(baseline, ok_base), 'best': bounds(cur['m'], ok_best),
                    'listed_versions': versions, 'verified_versions': [v for v in versions if v in local],
                    'unverified_versions': unverified, 'ref_tokens': ref_tokens, 'ref_heartbeats': ref_hb,
                    'reference_basis': basis}

        def checkpoint():
            with lock:
                state.update(best_body=cur['body'], best=asdict(cur['m']), score=scores())
                atomic_json(statefile, state)

        # What the agents compare is the score with every listed version passing: a promoted proof passed
        # every local one (the gate) and versions without a local tree are the same unknown for every
        # candidate, so counting them as failed would only shift all numbers (08 read 69.3 vs 77.7 served).
        def golf_score(m):
            return axes(m, len(versions)).score

        def best_score():
            return golf_score(cur['m'])

        checkpoint()
        rate_tok, rate_hb = 100/(3*ref_tokens), 10000/(3*ref_hb)
        foci = ([FOCI[FOCUS_NAMES[self.foci[k % len(self.foci)]]] for k in range(self.agents)] if self.foci else
                foci_for(self.agents, 100/3*best.tokens_arena/ref_tokens, 100/3*best.heartbeats/ref_hb))
        focus_names = [next(n for n, i in FOCUS_NAMES.items() if FOCI[i] == f) for f in foci]
        foci = [f.replace('{target}', str(int(0.75*best.tokens_arena))) for f in foci]
        mem, name, source = self.memory, entry['name'], f'{self.root.name}/{pid}'

        def score_of(L, H):
            return problem_score(tokens=L, heartbeats=H, ref_tokens=ref_tokens, ref_heartbeats=ref_hb,
                                 listed=len(versions), passed=len(versions)).score
        problem_text = (
            f'PROBLEM {pid}: `{entry["name"]}` in {entry.get("file_path") or "(PutnamBench row)"} '
            f'(corpus {entry["source"]}).\n'
            f'Listed Lean versions: {", ".join(versions)}; measured on {local[pin]}; other local trees: '
            f'{[local[i] for i in checkable] or "none"}; no local tree (unchecked): {unverified or "none"}.\n'
            f'Score = (100*(1-L/{ref_tokens}) + 100*(1-H/{ref_hb}) + zero-shot%)/3. Exchange rate: 1 token = '
            f'{rate_tok:.4f} points, 100 heartbeats = {rate_hb:.4f} points; losing one listed version costs '
            f'{100/(3*len(versions)):.2f} points.\n'
            f'Statement (fixed):\n```lean\n{entry["statement"]}\n```\n'
            f'Original proof ({ref_tokens} tokens, {ref_hb} heartbeats), for reference:\n```lean\n'
            f'{clip(proof_body(entry["statement"], entry["src"]), 6000)}```\n')
        if self.length_first:
            problem_text += '\n' + LENGTH_FIRST
        if mem:
            # Frozen for the whole problem so the system prompt stays byte-identical (cached) across turns.
            problem_text += '\n' + mem.render(name, cur['body'], score_of, loo=self.loo) + '\n'
        if self.knowledge:
            from .knowledge import render as render_knowledge
            problem_text += '\nWorked examples from OTHER problems:\n' + render_knowledge(self.knowledge, entry,
                                                                                         current=cur['body'])

        def best_text(body, m):
            return (f'CURRENT BEST (promoted; L={m.tokens_arena}, H={m.heartbeats}, score {golf_score(m):.3f}):\n'
                    f'```lean\n{body.rstrip()}\n```\n')

        stop = {'reason': None}
        measured = golf['measured']          # digest -> short result, shared by all agents of the problem
        if mem and not self.loo:
            # Earlier runs' results answer a repeated measure for free -- except a valid body that beats the
            # current best, which must be measured (and gated) again to be promoted.
            for key, line in mem.seed(name, score_of).items():
                t = None if key in measured else line
                if t and not (t.startswith('ok') and float(t.split('score ')[1].split()[0]) > best_score() + 1e-9):
                    measured[key] = t

        # ------------------------------------------------------------------ tools
        def resolve(ref, blocks):
            if ref in (None, 'best', 'current'):
                return cur['body']
            ref = str(ref)
            if re.fullmatch(r'@\d+', ref):
                k = int(ref[1:])
                if not 1 <= k <= len(blocks):
                    raise ValueError(f'{ref} does not name one of the {len(blocks)} lean blocks')
                if isinstance(blocks[k-1], BadPatch):
                    raise ValueError(str(blocks[k-1]))
                return blocks[k-1]
            return ref

        def promote(body, m, agent, plan=''):
            """Gate (every other local listed version compiles) then make `body` the problem's best."""
            fails = []
            jobs = [(i, body) for i in checkable]
            if jobs:
                with ThreadPoolExecutor(max_workers=min(self.compile_jobs, len(jobs))) as pool:
                    checks = list(pool.map(lambda j: (j[0], compile(j[1], measure=False, version=j[0])), jobs))
                fails = [local[i] for i, c in checks if not c.valid]
            if fails:
                return f'NOT promoted: fails on {fails}'
            with lock:
                if golf_score(m) <= best_score() + 1e-9:
                    return 'NOT promoted: another agent promoted a better proof meanwhile'
                before = best_score()
                old = {'body': cur['body'], 'LH': [cur['m'].tokens_arena, cur['m'].heartbeats]}
                cur['body'], cur['m'] = body, m
                state['seen'].append(digest(body))
                state['attempts'].append({'tag': f'golf-{agent}-{len(state["attempts"])}', 'unit': UNIT,
                                          'status': 'promoted', 'score': golf_score(m), 'from': before,
                                          'tokens': m.tokens_arena, 'heartbeats': m.heartbeats,
                                          'at': time.time()})
                checkpoint()
            if mem:
                mem.add_win(name, old['body'], body, before_LH=old['LH'], after_LH=[m.tokens_arena, m.heartbeats],
                            gain=golf_score(m) - before, plan=plan, source=f'{source}/agent {agent}')
            return f'PROMOTED (score {before:.3f} -> {golf_score(m):.3f}; all {len(checkable)+1} local versions ok)'

        def measure_tool(body, agent, plan=''):
            key = digest(body)
            if key in measured:
                return 'already measured: ' + measured[key]
            m = compile(body, messages=True)
            if not m.valid:
                errs = annotate(declaration(entry, body), m.errors) if m.errors else clip(m.log[-1500:], 1500)
                out = f'FAILED ({"timeout" if m.timed_out else "does not compile"}):\n{clip(errs, 2400)}'
            else:
                s, b = golf_score(m), best_score()
                lines = len(declaration(entry, body).splitlines())   # rel_line counts from the statement
                own = [w['message'] for w in m.warnings if 1 <= w.get('rel_line', 0) <= lines]   # this body's only
                out = (f'ok L={m.tokens_arena} H={m.heartbeats} score {s:.3f} ({s-b:+.3f} vs best)'
                       + (f'; warnings: {clip("; ".join(own[:5]), 800)}' if own else ''))
                if s > b + 1e-9:
                    out += '\n' + promote(body, m, agent, plan)
            with lock:
                measured[key] = clip(out.splitlines()[0], 300)
            if mem and not m.timed_out:          # a timeout says nothing about the body; do not store it
                mem.add_tried(name, body, ok=m.valid, heartbeats=m.heartbeats if m.valid else None,
                              error=None if m.valid else (out.splitlines()[1:2] or [''])[0], source=f'{source}/agent {agent}')
            return out

        def probe_tool(body, heartbeats):
            m = compile(body, measure=bool(heartbeats), messages=True, probe=True)
            lines = len(declaration(entry, body).splitlines())   # rel_line counts from the statement
            infos = [f'line {x["rel_line"]}: {x["text"]}' for x in m.messages if x['severity'] == 'information'
                     and 1 <= x['rel_line'] <= lines and not x['text'].startswith('Used ')]
            errs = [f'line {x["rel_line"]}: {x["text"]}' for x in m.messages if x['severity'] == 'error'
                    and 1 <= x['rel_line'] <= lines]
            head = (f'heartbeats {m.heartbeats}; ' if heartbeats else '') + ('timeout; ' if m.timed_out else '')
            return clip(head + 'errors:\n' + ('\n'.join(errs) or 'none') + '\ninfo:\n' + ('\n'.join(infos) or 'none'),
                        5000)

        def versions_tool(body):
            if not checkable:
                return 'no other local listed version'
            with ThreadPoolExecutor(max_workers=min(self.compile_jobs, len(checkable))) as pool:
                checks = list(pool.map(lambda i: (i, compile(body, measure=False, version=i)), checkable))
            return '\n'.join(f'{local[i]}: ' + ('ok' if c.valid else 'FAIL ' + clip(
                '; '.join(e['message'] for e in c.errors[:2]) or c.log[-400:], 700)) for i, c in checks)

        repo = self.verifier.repos[entry['source']][pin]

        def inside(path):
            p = (repo/(path or '.')).resolve()
            if not (p == repo or p.is_relative_to(repo)):
                raise ValueError('path escapes the source tree')
            return p

        def grep_tool(pattern, path):
            target = inside(path)
            argv = ['grep', '-rnE', '--include=*.lean', '--exclude-dir=build', '--exclude-dir=.git', '-m', '20',
                    pattern, str(target)]
            try:
                p = subprocess.run(argv, capture_output=True, text=True, timeout=180)
            except subprocess.TimeoutExpired:
                return 'grep timed out (narrow the path)'
            lines = [clip(l.replace(str(repo)+'/', ''), 240) for l in p.stdout.splitlines()]
            return '\n'.join(lines[:60]) + (f'\n… {len(lines)-60} more hits' if len(lines) > 60 else '') or 'no hits'

        def read_tool(path, start, end, rev):
            start = max(1, int(start or 1)); end = min(int(end or start+120), start+199)
            if rev:
                p = subprocess.run(['git', '-C', str(repo), 'show', f'{rev}:{path}'], capture_output=True,
                                   text=True, timeout=60)
                if p.returncode:
                    return clip(p.stderr, 400)
                text = p.stdout
            else:
                text = inside(path).read_text(errors='replace')
            lines = text.splitlines()
            return '\n'.join(f'{i:>5}| {lines[i-1]}' for i in range(start, min(end, len(lines))+1)) or 'empty range'

        def history_tool(pattern, path, sub):
            where = inside(sub) if sub else repo
            argv = ['git', '-C', str(where), 'log', '--oneline', '-n', '20', '-S', pattern] + (['--', path] if path else [])
            try:
                p = subprocess.run(argv, capture_output=True, text=True, timeout=300)
            except subprocess.TimeoutExpired:
                return 'git log timed out (give a path)'
            return clip(p.stdout or p.stderr or 'no commits', 3000)

        HOLE = re.compile(r'\bsorry\b')
        HELPER = ('You are a helper of a Lean 4 proof golfer. You close ONE goal of a proof skeleton for the best '
                  f'score: 1 token costs {rate_tok:.4f} points and 100 heartbeats cost {rate_hb:.4f} points, so prefer '
                  'short closers that elaborate cheaply (a named lemma or term over `grind`/`aesop`/`simp_all` when '
                  'the trade pays). Reply with up to {n} alternative tactic scripts, shortest first, each in its own '
                  '```lean block and nothing else of substance. A script replaces the hole exactly where it stands '
                  '(it may span several lines; do not indent the first line). No sorry/admit/native_decide/search '
                  'tactics (exact?, simp?, ...). Only the theorem\'s file context and imports exist.\n\n')

        def fill_tool(body, agent, plan=''):
            body = body.strip()
            spots = [m.start() for m in HOLE.finditer(body)]
            if not spots:
                return 'rejected: no tactic `sorry` hole in the body'
            if len(spots) > 4:
                return f'rejected: {len(spots)} holes; at most 4'
            # Goal of hole k: compile with hole k as `done` (the others stay `sorry`); its "unsolved goals"
            # error lists every goal open at that point, and the FIRST one is what `sorry` there would close.
            # One compile per hole: after a failed `done` Lean admits all open goals, so later holes see none.
            head = len(declaration(entry, body)) - len(body) - 1
            text = declaration(entry, body)
            lines_at = [text[:head + pos].count('\n') + 1 for pos in spots]
            def goal_of(k):
                b = body[:spots[k]] + 'done' + body[spots[k]+5:]
                m = compile(b, measure=False, messages=True, probe=True)
                errs = [x for x in m.messages if x['severity'] == 'error' and x['rel_line'] <= lines_at[k]]
                if m.timed_out:
                    return k, None, ['timeout']
                here = [x for x in errs if x['rel_line'] == lines_at[k] and 'unsolved goals' in x['text']]
                stray = [f'line {x["rel_line"]}: {clip(x["text"], 400)}' for x in errs if x not in here]
                g = here[0]['text'].split('unsolved goals', 1)[1].strip() if here else None
                return k, (re.split(r'\n\n(?=case |\S+ ?:|⊢)', g)[0] if g else None), stray
            with ThreadPoolExecutor(max_workers=max(1, min(self.compile_jobs, len(spots)))) as pool:
                found = list(pool.map(goal_of, range(len(spots))))
            goals = {k: g for k, g, _ in found if g}
            stray = sorted({e for _, _, es in found for e in es})
            if stray:
                return ('skeleton does not elaborate outside its holes (fix these lines or move them into a `sorry` '
                        'hole, where helpers see the goal):\n' + '\n'.join(stray[:6]))
            def marked(k):
                out, last = [], 0
                for j, pos in enumerate(spots):
                    out.append(body[last:pos] + (f'«HOLE {j+1}»' if j == k else 'sorry')); last = pos + 5
                return ''.join(out) + body[last:]
            def place(text, pos, closer):
                """`text` with the `sorry` at `pos` replaced by `closer`, later lines indented to the hole's column."""
                col = pos - (text.rfind('\n', 0, pos) + 1)
                lines = closer.strip('\n').splitlines() or ['done']
                return text[:pos] + lines[0] + ''.join('\n' + ' '*col + l for l in lines[1:]) + text[pos+5:]
            def helper(k):
                if k not in goals:
                    return k, []              # the hole has no goal left: `sorry` there is dead code
                prompt = (f'SKELETON (your hole is «HOLE {k+1}»; other holes stay sorry):\n```lean\n{marked(k)}\n```\n'
                          f'GOAL at «HOLE {k+1}»:\n```\n{clip(goals[k], 4000)}\n```\n')
                reply = call(HELPER.replace('{n}', str(self.fill_n)) + problem_text, prompt)
                return k, [b.strip() for b in LEAN_BLOCK.findall(reply or '') if b.strip()][:self.fill_n]
            with ThreadPoolExecutor(max_workers=len(spots)) as pool:
                proposals = dict(pool.map(helper, range(len(spots))))
            # Each hole on its own: a candidate passes when the skeleton (other holes still sorry) has no error.
            chosen, report = {}, []
            for k in range(len(spots)):
                if k not in goals:                   # `done` succeeded there: nothing left to prove
                    chosen[k] = 'skip'; report.append(f'hole {k+1}: no goal there (filled with skip)'); continue
                cands = sorted(set(proposals.get(k, [])), key=arena_tokens)
                # Each candidate is measured in place (the other holes still sorry, the same for every candidate
                # of this hole), so the heartbeats compare closers of this hole on one footing.
                def ok(c):
                    try:
                        r = compile(place(body, spots[k], c), measure=True, messages=True, probe=True)
                    except ValueError as exc:
                        return c, str(exc), None
                    e = [x['text'] for x in r.messages if x['severity'] == 'error']
                    return c, (clip(e[0], 200) if e else ('timeout' if r.timed_out else None)), r.heartbeats
                with ThreadPoolExecutor(max_workers=max(1, min(self.compile_jobs, len(cands) or 1))) as pool:
                    tried = list(pool.map(ok, cands))
                good = [(c, h) for c, e, h in tried if e is None]
                # Best score, not fewest tokens: a closer 3 tokens longer that saves 600 heartbeats wins on 01.
                pick = max(good, key=lambda ch: score_of(arena_tokens(place(body, spots[k], ch[0])), ch[1] or 0)
                           if ch[1] else -arena_tokens(ch[0]), default=None)
                chosen[k] = pick[0] if pick else None
                # an open hole shows its whole goal (as its helper saw it): the agent closes it next
                report.append(f'hole {k+1}: goal {clip(goals[k], 300 if pick else 4000)!r}; ' + ('; '.join(
                    f'{"OK" if e is None else "fail"} {clip(c, 120)!r}' + (f' (H={h})' if e is None and h else '')
                    + ('' if e is None else f' ({e})') for c, e, h in tried) or 'helper proposed nothing'))
            filled = body
            for k in sorted(chosen, reverse=True):     # right to left keeps the earlier offsets valid
                if chosen[k] is not None:
                    filled = place(filled, spots[k], chosen[k])
            left = sum(1 for k in chosen if chosen[k] is None)
            tail = (f'{left} hole(s) still open; filled body so far:' if left else
                    'all holes filled; measure: ' + measure_tool(filled, agent, plan) + '\nfilled body:')
            return clip('\n'.join(report), 5000 + 4000*left) + '\n' + tail + f'\n```lean\n{filled}\n```'

        def run_action(a, blocks, agent, plan=''):
            tool = a.get('tool')
            try:
                if tool == 'measure':
                    return measure_tool(resolve(a.get('body'), blocks), agent, plan)
                if tool == 'fill':
                    return fill_tool(resolve(a.get('body'), blocks), agent, plan)
                if tool == 'probe':
                    return probe_tool(resolve(a.get('body'), blocks), a.get('heartbeats'))
                if tool == 'versions':
                    return versions_tool(resolve(a.get('body'), blocks))
                if tool == 'grep':
                    return grep_tool(str(a['pattern']), a.get('path'))
                if tool == 'read':
                    return read_tool(str(a['file']), a.get('start'), a.get('end'), a.get('rev'))
                if tool == 'history':
                    return history_tool(str(a['pattern']), a.get('path'), a.get('repo'))
                if tool == 'note':
                    with lock:
                        golf['notes'].append(f'[agent {agent}] ' + clip(a.get('text', ''), 1500))
                    checkpoint()
                    if mem:
                        mem.add_note(name, clip(a.get('text', ''), 1500), source=f'{source}/agent {agent}')
                    return 'noted'
                if tool == 'done':
                    return 'session ended'
                return f'unknown tool {tool!r}'
            except (ValueError, OSError, KeyError, subprocess.SubprocessError) as exc:
                return f'rejected: {clip(exc, 600)}'

        # ------------------------------------------------------------------ the agent loop
        playbook = playbook_for(name, mem.lessons() if mem else (), loo=self.loo,
                                extra=EXTRA_LESSONS if self.lessons != 'base' else ())
        if self.lessons == 'distilled':
            rules = distilled_for(name, ref_tokens, loo=self.distilled_loo, proof=initial_body)
            playbook += '\n' + rules if rules else ''
        fired = fired_rules(name, ref_tokens, loo=self.distilled_loo, proof=initial_body) if self.lessons == 'distilled' else []
        skeletons = [fired_skeletons(name, ref_tokens, loo=self.distilled_loo, proof=initial_body,
                                     style=self.skeleton_style, agent=a) if self.lessons == 'distilled' else []
                     for a in range(self.agents)]
        targets = (short_forms(name, ref_tokens, loo=self.distilled_loo, proof=initial_body)
                   if self.lessons == 'distilled' and self.fast_start and self.skeleton_style == 'stable' else [])
        # mixed: an agent that took ProbeFirst versions probes before it writes; its tasks and its exemption from the
        # measure-every-turn and one-whole-body rules go in its own prompt (the system prompt stays the same for all
        # agents, so it stays one cache entry)
        probe_first = [[k for k in skeletons[a] if isinstance(k, ProbeFirst)] if self.fast_start and not self.no_first_turn else []
                       for a in range(self.agents)]
        lean_blocks = lambda ks: '\n'.join('```lean\nby\n' + '\n'.join('  ' + l for l in k.splitlines()) + '\n```'
                                           for k in ks)
        if targets:
            playbook += ('\nSHORT FORMS to golf toward once a route compiles (later turns, as ```patch edits of the '
                         'current best; the best known proofs have these shapes):\n' + lean_blocks(targets))

        def budget_line():
            """The money left for this problem as calls and turns, or None without a capped ledger."""
            led, scope = getattr(backend, 'ledger', None), getattr(backend, 'scope', None)
            cap = getattr(led, 'scope_limit', None)
            if led is None or cap is None or scope is None:
                return None
            rows = [e for e in led.entries() if e.get('scope') == scope]
            done = [float(e['reserved_usd']) for e in rows if e.get('settled')]
            mean = sum(done)/len(done) if done else (led.mean_settled() or FAST_START_CALL_USD)
            left = max(0.0, cap - sum(done) - (len(rows) - len(done))*mean)
            calls = int(left/mean)
            return (f'Budget for this problem: about US${left:.2f} of {cap:.2f} left, about {calls} more model calls '
                    f'shared by {self.agents} agents (helper calls of `fill` included), so about '
                    f'{calls//max(self.agents, 1)} more turns for you at US${mean:.2f} per call. ')
        if BRIEF.count(TOOLS_LEAN) != 1:
            raise ValueError('the golf brief no longer holds the TOOLS paragraph the patch formats replace')
        reply_lean = 'Reply with a short plan, the ```json actions block, ' + TAIL_LEAN
        contracts = {'lean': (BRIEF, reply_lean),
                     'patch': (BRIEF.replace(TOOLS_LEAN, TOOLS_PATCH), reply_lean.replace(TAIL_LEAN, TAIL_PATCH)),
                     'variants': (BRIEF.replace(TOOLS_LEAN, TOOLS_PATCH_VARIANTS), reply_lean.replace(TAIL_LEAN, TAIL_PATCH))}

        def format_for(agent, m):
            """This turn's candidate contract: 'lean', 'patch' or 'variants' (patches with 3-5 variants per spot)."""
            if self.candidate_format != 'adaptive':
                return self.candidate_format
            if m.tokens_arena > self.switch_ratio * ref_tokens or focus_names[agent] not in PATCH_FOCI:
                return 'lean'
            return 'variants'

        def prompt_for(agent, session, turn, transcript):
            """(system, prompt, the best body the prompt shows, the contract): patches apply to that body."""
            notes = '\n'.join(golf['notes'][-40:]) or '(none yet)'
            with lock:
                body_shown, m_shown = cur['body'], cur['m']
            fmt = format_for(agent, m_shown)
            brief, reply_line = contracts[fmt]
            patches = fmt in ('patch', 'variants')
            rules = FAST_START_RULES + ('\n' + FAST_START_PATCH_RULE if patches else '')
            system = (brief.replace('{playbook}', playbook) + ('\n' + rules if self.fast_start else '')
                      + '\n' + problem_text)   # cached
            first = ''
            if self.fast_start and fired and session == 0 and turn == 0 and not self.no_first_turn:
                more = ' as a ```patch of the current best' if patches else ''
                if skeletons[agent] and probe_first[agent]:
                    first = ('FIRST TURN (probe first, then write): combine the skeletons of ALL these TRIGGERED rules '
                             'into ONE whole ```lean body of the route, with this proof\'s own names for the CAPITALISED '
                             'placeholders and ' + '; '.join(k.write for k in probe_first[agent] if k.write)
                             + ' (skeleton lines after a `done` are for the next turn). Send that body to `probe`, not to `fill` or `measure`: the error at `done` '
                             'prints the goals left there, with their hypothesis names. NEXT TURN: '
                             + '; '.join(k.task for k in probe_first[agent]) + '; then `measure` the whole body, and '
                             'probe again while it fails.\n')
                elif skeletons[agent]:
                    first = ('FIRST TURN: combine the skeletons of ALL these TRIGGERED rules into ONE skeleton of the '
                             'route (they address different parts of the proof: combine them, do not pick one). Put in '
                             'this proof\'s own names for the CAPITALISED placeholders, keep at most THREE tactic '
                             '`sorry` holes, and send it to `fill` (helpers close each hole; the filled proof is '
                             'measured). Also measure at least one more candidate' + more + '. '
                             + {'short': 'Write the skeleton in its FINAL short form (dot calls, `_`, `$`, no name used '
                                         'only once, no `with` arms): the budget may not leave the turns to golf it '
                                         'afterwards.\n',
                                'stable': 'Write arguments out where Lean might not infer them: the skeleton must compile '
                                          'at once. Shorten it in the later turns, with patches toward the SHORT FORMS in '
                                          'RULES.\n',
                                'mixed': 'The skeleton must compile at once: keep the short forms a skeleton below already '
                                         'uses, and write arguments out where you add your own lines.\n'}[self.skeleton_style])
                if skeletons[agent]:
                    first += ('HOW TO COMBINE (the failures of earlier runs):\n'
                              '- NEST, do not concatenate: when one skeleton leaves the main case as a hole and another '
                              'rule says how to prove that case (e.g. the collapsed calc), write that second skeleton '
                              'INSIDE the hole.\n'
                              '- SMALL holes: a helper writes one to five lines per hole. Never leave the old long argument '
                              'as one hole; write its collapsed form in the skeleton and leave only its last steps as '
                              'holes.\n'
                              '- NO GUESSED NAMES outside the holes: the names `induction` / `cases` give to arm '
                              'hypotheses are unknown until you see the goals, so any line that uses them goes inside a '
                              'hole (helpers see the goal). `fill` refuses a skeleton with any error outside its holes.\n'
                              'RULES:\n'
                              + '\n'.join('- ' + t for t in fired) + '\nSKELETONS:\n'
                              + lean_blocks(skeletons[agent]) + '\n\n')
                else:
                    first = ('FIRST TURN: write ONE complete candidate that applies ALL of these TRIGGERED rules '
                             'together to the original proof (they address different parts of it: combine them, do '
                             'not pick one) and measure it, together with at least one more candidate' + more + ':\n'
                             + '\n'.join('- ' + t for t in fired) + '\n\n')
            tasks = [k.task for k in probe_first[agent] if k.pending(name, body_shown)]
            if tasks:
                first += ('YOUR TASK while the current best keeps its old shape: ' + '; '.join(tasks) + ' (probe the '
                          'whole body ending in `done`, read the goals the error prints, write, measure). For you the '
                          'BUDGET RULES\' measure-every-turn rule and the one-whole-body rule do not apply: write whole '
                          '```lean bodies, and a turn may only probe.\n\n')
            head = (first + f'{foci[agent]}\n' + (LENGTH_FIRST_TURN if self.length_first else '')
                    + f'\nNOTES (all agents, all sessions):\n{clip(notes, 12000)}\n\n' + best_text(body_shown, m_shown))
            money = budget_line() if self.fast_start else None
            tail = ((f'\nThis is agent {agent}. ' + money) if money else
                    f'\nThis is agent {agent}, session {session+1}/{self.sessions}, turn {turn+1}/{self.turns}. ') + reply_line
            room = self.context_tokens - count_tokens(system + head + tail)
            shown = []
            for k, t in enumerate(reversed(transcript)):
                full = f'--- turn {t["turn"]+1}: you asked\n{clip(t["reply"], 4000)}\n--- results\n{t["results"]}\n'
                short = f'--- turn {t["turn"]+1}: ' + '; '.join(clip(r, 160) for r in t['results'].split('\n[')[:6]) + '\n'
                piece = full if k < 3 else short
                need = count_tokens(piece)
                if need > room:
                    break
                shown.append(piece); room -= need
            return (system, head + '\nTHIS SESSION SO FAR:\n' + (''.join(reversed(shown)) or '(first turn)\n') + tail,
                    body_shown, fmt)

        try:
            takes_system = 'system' in inspect.signature(backend.__call__).parameters
        except (TypeError, ValueError):
            takes_system = False

        inflight = {'n': 0}
        # Staggered start: agent 0's first call writes the cached system prompt; the others wait for it (at
        # most `stagger` seconds) so they read that cache instead of each writing it again.
        warm = threading.Event()
        if not self.stagger or self.agents == 1:
            warm.set()

        def call(system, prompt, effort=None):
            """One model call. A reservation the problem's cap refuses while OTHER agents' calls are in flight
            is retried once they settle (their holds are released down to the metered cost); the problem stops
            only when nothing is in flight and the cap still refuses."""
            attempt = 0
            while attempt < 30:                  # at most ~10 minutes of waiting for other calls to settle
                with lock:
                    inflight['n'] += 1
                try:
                    kw = {'effort': effort} if effort else {}
                    return (backend(UNIT, prompt, system=system, **kw) if takes_system
                            else backend(UNIT, system + '\n' + prompt, **kw))
                except BudgetExceeded:
                    with lock:
                        others = inflight['n'] - 1
                    if not others or stop['reason']:
                        stop['reason'] = 'budget_exhausted'
                        return None
                except ModelRequestError as exc:
                    return f'(model call failed: {clip(exc, 300)})'
                finally:
                    with lock:
                        inflight['n'] -= 1
                attempt += 1
                time.sleep(20)
            stop['reason'] = 'budget_exhausted'
            return None

        def agent_run(agent):
            for session in range(self.sessions):
                key = f'a{agent}s{session}'
                info = golf['sessions'].setdefault(key, {'turns': 0, 'status': 'running'})
                if info['status'] == 'finished':
                    continue
                info['status'] = 'running'           # an interrupted or budget-stopped session resumes here
                path = folder/'golf'/f'{key}.jsonl'
                transcript = [json.loads(l) for l in path.read_text().splitlines()] if path.exists() else []
                for turn in range(len(transcript), self.turns):
                    if stop['reason'] or (deadline and time.time() > deadline):
                        info['status'] = 'interrupted' if not stop['reason'] else stop['reason']
                        checkpoint(); return
                    system, prompt, body_shown, fmt = prompt_for(agent, session, turn, transcript)
                    if agent:
                        warm.wait(self.stagger)
                    effort = schedule[min(turn, len(schedule) - 1)] if schedule else None
                    reply = call(system, prompt, effort)
                    warm.set()
                    if reply is None:                # the problem's budget cannot pay for another call
                        info['status'] = 'budget_exhausted'; checkpoint(); return
                    try:
                        actions, blocks = (parse_reply(reply) if fmt == 'lean'
                                           else parse_patch_reply(reply, body_shown))
                        plan = reply.split('```json')[0].strip()
                        compiles = [a for a in actions if a.get('tool') in ('measure', 'probe', 'versions', 'fill')]
                        others = [a for a in actions if a not in compiles]
                        with ThreadPoolExecutor(max_workers=max(1, min(self.compile_jobs, len(compiles) or 1))) as pool:
                            outs = dict(zip(map(id, compiles), pool.map(lambda a: run_action(a, blocks, agent, plan), compiles)))
                        outs.update({id(a): run_action(a, blocks, agent, plan) for a in others})
                        results = '\n'.join(f'[{k+1}] {a.get("tool")}: {outs[id(a)]}' for k, a in enumerate(actions))
                        finished = any(a.get('tool') == 'done' for a in actions)
                    except (ValueError, json.JSONDecodeError) as exc:
                        results, finished = f'[1] could not read your reply: {clip(exc, 300)}', False
                    row = {'turn': turn, 'reply': reply, 'results': results, 'at': time.time(),
                           'best_score': best_score(), 'format': fmt, **({'effort': effort} if effort else {})}
                    transcript.append(row)
                    with path.open('a') as f:
                        f.write(json.dumps(row, ensure_ascii=False) + '\n')
                    info['turns'] = turn + 1
                    checkpoint()
                    if finished:
                        break
                info['status'] = 'finished'; checkpoint()

        with ThreadPoolExecutor(max_workers=self.agents) as pool:
            def run(agent):
                try:
                    agent_run(agent)
                finally:
                    warm.set()                       # an agent 0 with nothing to do never blocks the others
            list(pool.map(run, range(self.agents)))
        state['stop_reason'] = stop['reason'] or ('deadline' if deadline and time.time() > deadline else 'sessions_done')
        state['round'] = state.get('round', 0) + 1
        checkpoint()
        if mem:
            turns = sum(v.get('turns', 0) for v in golf['sessions'].values())
            mem.add_report(name, f'Run {source}: {turns} turns, stop {state["stop_reason"]}; score '
                                 f'{golf_score(baseline):.3f} -> {best_score():.3f} (L/H {baseline.tokens_arena}/'
                                 f'{baseline.heartbeats} -> {cur["m"].tokens_arena}/{cur["m"].heartbeats}). Notes of the run:\n'
                                 + '\n'.join(golf['notes'][-12:]), source=f'{source} summary')
        return self.result(pid, entry, state, folder)
