"""The Arena's upload filter as we read Tracks & Rules (2026-11-01): patterns a submitted proof may not contain. A proof
that hits one is refused at upload and scores zero, so the schemes report it instead of shipping it."""
from __future__ import annotations

import re

PATTERNS = [r'#\s*eval\b', r'#\s*reduce\b', r'\bIO\b', r'\bunsafe\s+(def|fun|theorem|lemma)\b', r'\bextern\b',
            r'\binitialize\b', r'@\[\s*implemented[_]?[Bb]y\b', r'@\[\s*extern\b', r'\bsorry\b', r'\bsorryAx\b',
            r'\badmit\b', r'\baxiom\b', r'\bnative_decide\b', r'\bofReduceBool\b', r'\bofReduceNat\b', r'\brun_cmd\b',
            r'\brun_elab\b', r'\brun_tacq?\b', r'\bby_elabq?\b', r'\brun_meta\b', r'\bd?simproc(?:_decl|_pattern)?\b',
            r'\beval%', r'\bunsafe(?:Base|E)?IO\b', r'\+\s*native\b|\bnative\s*:=\s*true\b', r'#\s*exit\b',
            r'#\s*count_heartbeats\b', r'(?m)^\s*attribute\b', r'\b(macro|macro_rules|elab|elab_rules|notation|syntax)\b',
            r'\bderiving\s+instance\b', r'(?m)^\s*(def|abbrev|instance|structure|inductive|class|opaque)\b']
# Any heartbeat API but the maxHeartbeats option.
HEARTBEAT = re.compile(r"[\w.'!?«»]*heartbeat[\w'!?«»]*", re.I)


def strip_comments(text: str) -> str:
    return re.sub(r'--[^\n]*', '', re.sub(r'/-.*?-/', ' ', text, flags=re.S))


def forbidden(proof: str) -> list[str]:
    """The forbidden patterns `proof` (statement + proof) hits, comments left out; [] when it may be uploaded."""
    body = strip_comments(proof)
    hits = [p for p in PATTERNS if re.search(p, body)]
    return hits + [m.group() for m in HEARTBEAT.finditer(body) if m.group().split('.')[-1] != 'maxHeartbeats']
