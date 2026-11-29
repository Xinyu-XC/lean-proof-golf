#!/usr/bin/env python3
"""Scheme 2, model only: golf.py from the start proofs up to the US$3 cap. Our method runs it (and scheme 3, this model
stage followed by the full LLM-free search) as per-category recipes.

  source env.sh
  python scripts/scheme2_model.py            # prints the plan; runs nothing
  python scripts/scheme2_model.py --execute  # runs it; spends OpenRouter money

Output, under --out: stage_1/, final.jsonl, verify_<k>.log, results.jsonl, row.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scheme1_alternate import AlternateScheme, main


class ModelOnly(AlternateScheme):
    STAGES = ((1, 'model'),)
    MODEL_STAGES, SEARCH_STAGES = (1,), ()
    LONG_PROOF = None                    # scheme 2 ran at high effort on every problem

    def row_text(self) -> dict:
        return {'scheme': 'scheme 2: model only', 'uses_llm': 'yes', 'candidates': 'model: golf.py writes candidates or patches',
                'candidates_per_round': '1 to 6 actions a turn', 'max_rounds': '14 turns per agent per session, at most 8 sessions',
                'ordering': 'none', 'spend_cap': f'US${self.args.total_usd:g} per problem'}

    def plan(self) -> dict:
        n = len(self.entries)
        return {'problems': n, 'start': str(self.args.start), 'stages': [f'stage 1: model, cap US${self.args.total_usd:g} per problem',
                                                                          'final: re-check on every listed version, write row.json'],
                'most_it_can_spend_usd': self.args.total_usd * n, 'cores': self.args.cores, 'out': str(self.out),
                'stage_1_command': ' '.join(self.model_command(1, self.args.start, self.args.total_usd, None))}

    def execute(self):
        self.out.mkdir(parents=True, exist_ok=True)
        self.model(1, self.args.start, self.args.total_usd)
        print(json.dumps(self.report(self.recheck()), ensure_ascii=False, indent=1))


if __name__ == '__main__':
    sys.exit(main(ModelOnly, 'scheme2_model'))
