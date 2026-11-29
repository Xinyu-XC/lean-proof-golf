#!/usr/bin/env python3
"""Scheme 4, length first: the model alone up to US$3 per problem from the preprocessed proofs, like scheme 2, with two
changes. A start proof of 2000 or more arena tokens is golfed at medium effort, the others at high (as in scheme 1), and
the prompt puts length before heartbeats (--golf-length-first: the system prompt and every turn). Promotion still follows
the official score.

  source env.sh
  python scripts/scheme4_length_first.py            # prints the plan; runs nothing
  python scripts/scheme4_length_first.py --execute  # runs it; spends OpenRouter money

Output, under --out: stage_1/, final.jsonl, verify_<k>.log, results.jsonl, row.json.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scheme1_alternate import main
from scheme2_model import ModelOnly


class LengthFirst(ModelOnly):
    LONG_PROOF = (2000, 'medium')
    EXTRA_MODEL_ARGS = ('--golf-length-first',)

    def row_text(self) -> dict:
        return dict(super().row_text(), **{'scheme': 'scheme 4: long proofs at medium, length first',
                                           'uses_llm': 'yes (start proofs of 2000+ tokens at medium effort, the rest at high)',
                                           'candidates': 'model: golf.py writes candidates or patches; the prompt puts length before heartbeats'})

    def plan(self) -> dict:
        return dict(super().plan(), differs_from_scheme_2=['start proofs of 2000+ arena tokens at medium effort',
                                                           'prompt: length before heartbeats (system prompt and every turn)'])


if __name__ == '__main__':
    sys.exit(main(LengthFirst, 'scheme4_length_first'))
