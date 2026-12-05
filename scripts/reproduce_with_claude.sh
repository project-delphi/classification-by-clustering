#!/usr/bin/env bash
# Hand the full reproduction to Claude Code in headless mode.
#
#   ./scripts/reproduce_with_claude.sh            # full run (2-3 h)
#   SMOKE=1 ./scripts/reproduce_with_claude.sh    # smoke-only variant (~5 min)
#
# The agent may only run make/uv/quarto and a few read-only shell commands, and may
# write only REPRODUCTION_REPORT.md: it cannot edit source, configs or the paper.
set -euo pipefail
cd "$(dirname "$0")/.."

PROMPT_FILE=prompts/reproduce.md
if [[ "${SMOKE:-0}" == "1" ]]; then
  PROMPT="$(cat "$PROMPT_FILE")

OVERRIDE: run only steps 1, 2 and 7 (environment, smoke test, report). Skip data download beyond what the smoke config needs, and say in the report that this was a smoke reproduction."
else
  PROMPT="$(cat "$PROMPT_FILE")"
fi

mkdir -p results
LOG="results/claude_reproduce_$(date +%Y%m%d_%H%M%S).jsonl"

claude -p "$PROMPT" \
  --permission-mode dontAsk \
  --allowedTools \
    "Read" "Glob" "Grep" \
    "Write(REPRODUCTION_REPORT.md)" "Edit(REPRODUCTION_REPORT.md)" \
    "Bash(make *)" "Bash(uv *)" "Bash(quarto *)" \
    "Bash(uname *)" "Bash(sysctl *)" "Bash(nproc)" "Bash(date *)" "Bash(date)" \
    "Bash(mkdir -p results*)" "Bash(mv results results_previous_*)" \
    "Bash(tail *)" "Bash(tee *)" "Bash(grep *)" "Bash(cat *)" "Bash(ls *)" "Bash(wc *)" \
  --output-format stream-json --verbose \
  | tee "$LOG" \
  | python3 -c '
import json, sys
for line in sys.stdin:
    try:
        ev = json.loads(line)
    except ValueError:
        continue
    if ev.get("type") == "result":
        print("\n=== result ===\n" + str(ev.get("result", "")))
    elif ev.get("type") == "assistant":
        for block in ev.get("message", {}).get("content", []):
            if block.get("type") == "text":
                print(block["text"], flush=True)
'
echo "Transcript: $LOG"
