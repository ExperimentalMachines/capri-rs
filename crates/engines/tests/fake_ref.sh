#!/bin/sh
# A stand-in for `python capri_ref.py ...` in tests: it is given as the interpreter, speaks the
# protocol of docs/engines.md with fixed answers, and writes its arguments and every request to
# requests.log next to itself. A request that holds FAKE-ERROR is refused, one that holds
# FAKE-CASE is refused as that case's own failure, and one that holds FAKE-STOP ends the fake
# with status 3 and no answer.
log="$(dirname "$0")/requests.log"
printf 'args %s\n' "$*" >> "$log"
while IFS= read -r line; do
  printf '%s\n' "$line" >> "$log"
  case "$line" in
    *FAKE-ERROR*) printf '%s\n' '{"error": "the model is on fire"}' ;;
    *FAKE-CASE*) printf '%s\n' '{"error": "RuntimeError: this prompt is too long", "case": true}' ;;
    *FAKE-STOP*) exit 3 ;;
    *'"op":"describe"'*) printf '%s\n' '{"ok": {"library": "transformers", "version": "4.0", "build": "torch 2.0", "device": "cpu", "dtype": "float32", "n_ctx": 128000}}' ;;
    *'"op":"info"'*) printf '%s\n' '{"ok": {"chat_template": "{% if tools %}<tool_call>{% endif %}", "eos_token": "<|eos|>"}}' ;;
    *'"op":"render"'*) printf '%s\n' '{"ok": "<|user|>rendered<|assistant|>"}' ;;
    *'"op":"generate"'*) printf '%s\n' '{"ok": {"pieces": ["<tool_call>", "{\"name\": \"web_search\", \"arguments\": {\"query\": \"x\"}}", "</tool_call>", "<|eos|>"], "p_call": [0.75, 0.0, 0.0, 0.0], "call_margin": [1.5, -20.25, null, -3.0], "text": "<tool_call>{\"name\": \"web_search\", \"arguments\": {\"query\": \"x\"}}</tool_call>", "stopped": true, "prompt_tokens": 7, "seconds": 0.126}}' ;;
    *) printf '%s\n' '{"error": "no such op"}' ;;
  esac
done
