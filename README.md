# Compiler-guided Lean proof golf on OpenRouter

Our harness for the closed-source LLM track of the Lean Refactor Arena. It shortens a proof and makes it cheaper to
compile without changing its statement, and the proof must still compile on every toolchain the problem lists. Lean
checks every candidate. The model proposes edits, and the scores are computed locally with the Arena's formula.

This is the code of our tech report *Why Pay Twice for the Same Context? An LLM Harness for Lean Proof Golf with
Delta Conversations and Category-Specialized Agents* (Xinyu Guo\*, Zelin Zhao\*, Cassie S. Mitchell and Yongxin Chen; \* equal contribution;
competition track of the NeurIPS 2026 Workshop on AI for Verifiable Coding).

The `rma` package builds on Research Math Agents (RMA; Zhao et al., [arXiv:2605.22875](https://arxiv.org/abs/2605.22875)):
https://github.com/sjtuytc/ResearchMathAgent.

- **Model:** `anthropic/claude-opus-5.5`, and nothing else. There are no embedding models, rerankers or judges.
- **Provider:** OpenRouter only. Every call is `POST https://openrouter.ai/api/v1/messages`, OpenRouter's
  Anthropic-compatible Messages endpoint, with the key as a Bearer token. The code has no other model transport.
- **Budget:** at most US$3 of OpenRouter spend per problem, at list prices. Every call counts, including retries,
  truncated replies and discarded candidates. The cap is enforced before each call is sent (see Budget).

## How it works

`scripts/run.sh` runs four steps. Steps 1, 2 and 4 make no model call.

1. **Preprocess.** `scripts/preprocess.py` takes the benchmark's own proofs and drops comments and blank lines. It
   then searches rule-based edits: drop lines, lemmas or type ascriptions, and close blocks with one tactic. The search
   stops after a fixed number of compiles per problem. An edit is kept only if Lean accepts it on every listed
   version.
2. **Score the start.** `scripts/make_base.py` compiles each start proof on every listed version and counts
   heartbeats on the newest listed version, where the Arena counts them. It measures the reference proof the same way.
3. **Golf by category.** `scripts/golf_mix.py` gives each category the recipe that worked best for it in our comparison
   of earlier schemes (`scripts/scheme5_mix.py`):

   | category | recipe |
   |---|---|
   | strata | model, then the LLM-free search |
   | cslib | model, then the cslib category search (`scripts/category_search.py`, 30 min per problem) |
   | physlib, leanpool | model up to US$1.50, LLM-free search, model with the rest of the US$3 |
   | arklib | model, then the LLM-free search |
   | putnambench | model with length first in the prompt, then the LLM-free search |

   The model stages run golf (`rma/reduction/golf.py`). Three agents (foci: speed, length, local) work in up to 8
   sessions of 14 turns. They read the current best proof, probe and measure candidates or patches in Lean, and leave
   notes for each other. A candidate is promoted only when it scores higher by the Arena's formula and compiles on
   every listed version. On top of that recipe we add:
   - **Delta prompts.** Each agent session is one conversation. Later turns send only what is new, the last message
     carries a cache mark, and earlier thinking is never sent back.
   - **Effort.** Start proofs of 2000 or more tokens run at medium effort; all other problems run at high.
   - **Category tailoring.** CSLib's agents work on length, with length first in the prompt. PhysLib's agents work on
     heartbeats and start from a per-tactic heartbeat profile of the start proof, measured with no model call.
   - **Measured version.** Each problem is measured on its newest listed toolchain. A category's problems are split
     into sub-runs by that version (keys `category` and `category@version`), each with that version's tree first.
4. **Submission.** `scripts/make_submission.py` takes, per problem, the scheme's proof when its re-check on every
   listed version scores at least as high as the start, and the start proof otherwise. It also checks that the
   statement is unchanged and applies the upload filter (`scripts/upload_filter.py`).

## Budget

`rma/reduction/backend.py` (the `Ledger`) and `rma/reduction/openrouter_backend.py` enforce the budget:

- **Before a call is sent,** the ledger reserves an upper bound of its cost: prompt bytes (never fewer than its
  tokens) at the most expensive input price, plus `max_tokens` at the output price. `max_tokens` bounds thinking and
  answer together.
- **The cap.** A call whose reservation does not fit in what is left of the problem's US$3 is not sent. Near the cap
  `--fit-output 6000` shrinks `max_tokens` so the reservation still fits.
- **The model stages of a problem share the cap.** A later stage gets US$3 minus the most any problem spent in the
  earlier stages.
- **After a reply,** the call is settled to the higher of OpenRouter's own bill (`usage.cost`) and the list price of
  the tokens it reports.
- **Failed and refused calls.** A failed or lost request keeps its whole reservation. HTTP 429/503/529 is refused
  before any work, is not billed, and is sent again.
- **List prices:** the higher of `GET /models` and the prices pinned on 2026-10-24 for `anthropic/claude-opus-5.5`.
  Per million tokens: input $4, output $20, cache write $5, cache read $0.20.

`scripts/budget_summary.py work/golf` adds every call in every stage's `usage.jsonl` to its problem. It writes
`work/golf/budget_per_problem.csv` with the spend and call count per problem, prints the total, mean and maximum,
and exits 1 if any problem is over US$3. Each stage folder also has `budget.md` and `budget.json`.

## Environment

| | version |
|---|---|
| OS | Linux x86_64 (we ran on a 128-core machine) |
| Python | 3.13.12; dependencies pinned in `requirements.lock` |
| elan | 4.2.4; each tree's `lean-toolchain` pulls its Lean version |
| Lean trees | one per (corpus, toolchain) in the benchmark's `version_info`, at the commits below |

| corpus | repository | toolchain | commit |
|---|---|---|---|
| strata | https://github.com/strata-org/Strata | v4.31.0 | `33faa3268be189ae1891bd7c061471e1fa8aad82` |
| strata | | v4.27.0 | `4348c65a93a3b57b1a4541991ed2d2fcdd9fa35d` |
| strata | | v4.26.0 | `451e5f047bafa010d178856db76c00029bfa4d7f` |
| physlib | https://github.com/leanprover-community/physlib | v4.34.1 | `9b22984adeb0ed3d15e8ccc9cd5aea2c790b5687` |
| physlib | | v4.34.0 | `58d73ebd01edb1c5caa3ea5db07b0245afe93cb0` |
| cslib | https://github.com/leanprover/cslib | v4.34.1 | `7c8f6c0f67015df29b152fdcffaf7850db2e9185` |
| cslib | | v4.33.1 | `98e395a701f2027a413ad24729e1a11a6c772eb4` |
| cslib | | v4.31.0 | `8ea71c8df91acd63285515a04da952b23b78d266` |
| cslib | | v4.30.0 | `c7944a9fb44c3298f1a960a5e574ab23a6ab8ed5` |
| arklib | https://github.com/Verified-zkEVM/ArkLib | v4.34.0 | `fa14552d40e793f2ea26e65c440306aae0c08a26` |
| arklib | | v4.33.1 | `3f3f045dd295834c262bd6f0d9dfdfee07cc8e76` |
| arklib | | v4.31.0 | `c1712f6c496d0aef04f09bae42aec13811b3273f` |
| arklib | | v4.30.0 | `e6d77b18ca1334a91faf4d1ccf9f96d854d58ba4` |
| leanpool | https://github.com/Vilin97/lean-pool | v4.35.0-rc3 | `630eb920bd1ec60f18dbd4e70f2d942f45725b04` |
| leanpool | | v4.34.0 | `38b8ba36899903cb7d3a42bb9f8a3f5c70fdb05f` |
| putnambench | https://github.com/trishullab/PutnamBench at `b9e18f601faeb68e52726a41a275ca65ada978af` | v4.27.0 | Mathlib `a3a10db0e9d66acbebf76c5e6a135066525ac900` |
| putnambench | | v4.26.0 | Mathlib `2df2f0150c275ad53cb3c90f7c98ec15a56a1a67` |

PutnamBench problems compile as header plus statement, so their trees only provide Mathlib. A PutnamBench tree is
the PutnamBench checkout with `lean-toolchain` and the Mathlib tag set to that version. `setup_trees.py` checks that
Mathlib resolves to the commit `version_info` lists.

## Running it

```bash
# 1. Python (3.13) and the pinned dependencies
python3.13 -m venv .venv && .venv/bin/pip install -r requirements.lock -e .
cp env.example.sh env.sh            # edit the paths if needed
source env.sh

# 2. The benchmark: the Arena's Benchmark tab (https://huggingface.co/spaces/delta-lab-ai/lean-refactor-arena),
#    saved as work/data/benchmark.jsonl
#    (60 problems; the copy we used has md5 026f569d3141806a9b39f2e23593ab15)
mkdir -p work/data && cp /path/to/benchmark.jsonl work/data/benchmark.jsonl

# 3. The Lean trees at the pinned commits (hours, about 100 GB); writes work/repos.args
python scripts/setup_trees.py --dest /path/to/lean_sources

# 4. The OpenRouter key, in a file that holds it alone (env.sh exports it; it is never printed or logged)
#    ~/.config/openrouter_key, then: source env.sh

# 5. The run (resumable: a finished step or stage is skipped when the script is run again)
scripts/run.sh
```

**Output:**

- `work/submission.jsonl`: one `{"name", "proof"}` row per benchmark problem, in the Arena's upload format.
- `work/budget_summary.txt` and `work/golf/budget_per_problem.csv`: the spend.
- `work/golf/results.jsonl`: per problem, the local scores (`L`, `H`, `zs`, `score`), the gain over the start,
  the spend, the time and the compiles.
- `work/golf/<sub-run>/stage_<k>/`: every model stage's prompts and replies (`api/<call>/request.json`,
  `response.json`), its ledger (`usage.jsonl`), golf's per-problem state and `compliance.json`.

Every model stage runs `rma reduce --compliance arena-closed`. That gate refuses to start a stage unless:

- every model is `openrouter:*` and the base URL is `openrouter.ai`;
- the per-problem cap is at most US$3;
- the ledger and the golf memory belong to the stage, and the memory starts empty;
- no knowledge, hints or scores from other runs are passed in.

`scripts/golf_mix.py` with no `--execute` prints the plan: the sub-runs, their stages and the exact golf
commands. It spends nothing.

### Wall clock

- **Preprocessing:** about 4 core-hours per problem.
- **Golf (step 3):** runs all sub-runs at once. With `CORES=16-127` the model stages take a few hours, and the cslib
  category search adds up to 30 minutes per problem.

### A free rehearsal

`tests/fake_openrouter.py` stands in for OpenRouter on localhost. Every golf turn is answered with a note and no
candidate. A rehearsal runs the whole pipeline with real Lean and spends nothing:

```bash
python -m tests.fake_openrouter --port 18765 &
export RMA_OPENROUTER_BASE_URL=http://127.0.0.1:18765 RMA_ALLOW_TEST_ENDPOINT=1 OPENROUTER_API_KEY=fake
LRA_WORK=/tmp/rehearsal PREPROCESS_ARGS="--compiles 20" SCHEME_ARGS="--compile-scale 0.02 --category-minutes 1" scripts/run.sh
```

`LRA_WORK` needs its own `data/benchmark.jsonl` (a few rows) and `repos.args`. The compliance gate accepts the local
URL only with `RMA_ALLOW_TEST_ENDPOINT=1`, and records the run as not submittable.

## Benchmark data

This repository holds no benchmark problems. The 60 problems are published by the Lean Refactor Arena (the Benchmark
tab of https://huggingface.co/spaces/delta-lab-ai/lean-refactor-arena); they are excerpts of third-party Lean
projects and stay under those projects' licenses. Download the benchmark there and save it as
`work/data/benchmark.jsonl` (step 2 above).

## Tests

No model, network or key is needed:

```bash
python -m unittest tests.test_golf_mix tests.test_reduce_openrouter tests.test_reduce_golf tests.test_reduce_score \
    tests.test_reduce_metering tests.test_reduce_local_search
```

Three dry-run tests of the command line (`CliDryRunTests`) read a small benchmark file that is not redistributed
here, and are skipped without it. To run them, save 15 or more rows of the Arena's benchmark as
`tests/data/benchmark.jsonl`, and one `{"name", "proof"}` row per problem, with `proof` equal to the row's `src`, as
`tests/data/original_submission.jsonl`.

## Layout

| path | what |
|---|---|
| `scripts/run.sh` | the four steps above |
| `scripts/golf_mix.py` | our method: sub-runs, delta conversations (`DeltaOpenRouterBackend`), tailoring |
| `scripts/scheme5_mix.py`, `scheme1_alternate.py`, `scheme2_model.py`, `scheme4_length_first.py` | the per-category recipes and the stage runner they share |
| `scripts/preprocess.py`, `category_search.py` | the LLM-free searches |
| `scripts/make_base.py`, `verify_results.py`, `make_submission.py`, `upload_filter.py` | scoring, re-checking, the submission |
| `scripts/budget_summary.py`, `budget_report.py` | budget accounting per run and per stage |
| `scripts/setup_trees.py` | the pinned Lean trees |
| `rma/reduction/golf.py` | the golf agents: prompts, tools, promotion |
| `rma/reduction/openrouter_backend.py` | the OpenRouter transport and its budget contract |
| `rma/reduction/backend.py` | the reservation ledger |
| `rma/reduction/compliance.py` | the `arena-closed` gate |
| `rma/reduction/lean.py`, `score.py` | compiling, heartbeats, the Arena's scoring formula |
| `tests/` | unit tests and the fake OpenRouter server |

## Citation

```bibtex
@misc{guo2026leangolf,
  title  = {Why Pay Twice for the Same Context? An LLM Harness for Lean Proof Golf with Delta Conversations and Category-Specialized Agents},
  author = {Guo, Xinyu and Zhao, Zelin and Mitchell, Cassie S. and Chen, Yongxin},
  year   = {2026},
  note   = {Competition track, NeurIPS 2026 Workshop on AI for Verifiable Coding}
}
```

The `rma` package builds on RMA:

```bibtex
@article{zhao2026rma,
  title={RMA: Context-Orchestrated Research Math Agents},
  author={Zhao, Zelin and Yuan, Bo and Zhu, Yuchen and Choi, Jaemoo and Chen, Yongxin},
  journal={arXiv preprint arXiv:2605.22875},
  year={2026}
}
```

## License

MIT; see `LICENSE`. The benchmark problems are not part of this repository and are not covered by this license.
