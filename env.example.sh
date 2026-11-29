# Copy to env.sh, fill in the paths, then `source env.sh` before any command in README.md.
export LRA_CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export LRA_WORK="$LRA_CODE/work"                         # benchmark, repos.args, start/base, the run's output
export PYTHON="$LRA_CODE/.venv/bin/python"               # python3.13 -m venv .venv && .venv/bin/pip install -r requirements.lock -e .
export ELAN_HOME="$HOME/.elan"                           # elan 4.2.4; each tree's lean-toolchain pulls its own Lean
export PATH="$ELAN_HOME/bin:$PATH"
export LAKE="$ELAN_HOME/bin/lake"
export OLEAN_CACHE="$LRA_WORK/olean_cache"               # local-disk olean copies of the trees (built on first use)
export TMPDIR="$LRA_WORK/tmp"; mkdir -p "$TMPDIR"
# The OpenRouter key, read from a file that holds it alone; it only travels in a request header.
export OPENROUTER_API_KEY="$(cat "$HOME/.config/openrouter_key" 2>/dev/null)"
unset RMA_OPENROUTER_BASE_URL RMA_ALLOW_TEST_ENDPOINT    # test-only overrides; a compliant run refuses them
