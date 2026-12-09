#!/bin/sh
# A stand-in for `python capri_ref.py ...` in tests: it is given as the interpreter, speaks the
# protocol of docs/engines.md with fixed answers, and writes its arguments and every request to
# requests.log next to itself. A request that holds FAKE-ERROR is refused, and one that holds
# FAKE-STOP ends the fake with status 3 and no answer.
log="$(dirname "$0")/requests.log"
printf 'args %s\n' "$*" >> "$log"
while IFS= read -r line; do
  printf '%s\n' "$line" >> "$log"
  case "$line" in
    *FAKE-ERROR*) printf '%s\n' '{"error": "the model is on fire"}' ;;
    *FAKE-STOP*) exit 3 ;;
    *'"op":"info"'*) printf '%s\n' '{"ok": {"chat_template": "{% if tools %}<tool_call>{% endif %}", "eos_token": "<|eos|>"}}' ;;
    *'"op":"render"'*) printf '%s\n' '{"ok": "<|user|>rendered<|assistant|>"}' ;;
    *'"op":"generate"'*) printf '%s\n' '{"ok": {"pieces": ["<tool_call>", "{\"name\": \"web_search\", \"arguments\": {\"query\": \"x\"}}", "</tool_call>", "<|eos|>"], "p_call": [0.75, 0.0, 0.0, 0.0], "text": "<tool_call>{\"name\": \"web_search\", \"arguments\": {\"query\": \"x\"}}</tool_call>", "stopped": true, "prompt_tokens": 7, "seconds": 0.126}}' ;;
    *) printf '%s\n' '{"error": "no such op"}' ;;
  esac
done
