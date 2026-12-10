#!/usr/bin/env python3
"""The Python half of capri: the reference's chat template and the unquantised reference model.

The Rust capri starts this as a child and talks to it in JSON lines; the protocol is in
docs/engines.md. Everything else capri does is in Rust.

    python capri_ref.py --reference REPO [--template FILE] [--template-kwargs JSON] [--device auto] [--dtype float32]

One answer line on stdout for every line on stdin, blank lines included, so the two sides never
lose step. Everything else this process or its libraries print goes to stderr.
"""
import argparse, json, math, os, sys, time

# capri/parse.py's CALL_OPENERS: tried in this order when a request names no call token.
CALL_OPENERS = ("<|tool_call_start|>", "<tool_call>", "<|tool_call>")


class CaseFailed(Exception):
    """The model was there and this prompt still got no reply. The next prompt may get one."""


def margin(logits, call_id):
    """One step's logits -> the call token's logit minus the largest other logit, as a Python float.

    Each logit is read as it is (float32); the difference is taken in float64, as the engines
    that step logits themselves take it. None when it is not a number.
    """
    rest = logits.clone()
    rest[call_id] = float("-inf")
    m = logits[call_id].item() - rest.max().item()
    return m if math.isfinite(m) else None


class Reference:
    """`capri.cli.render`, and `capri.engines.HF` with what `cli.run_engine` does around an engine."""

    def __init__(self, repo, tok, template, kwargs, device, dtype):
        self.repo, self.tok, self.template, self.kwargs = repo, tok, template, kwargs
        self.device, self.dtype = device, dtype
        self.torch = self.model = None

    def info(self):
        """The template source the call opener is looked for in: `template or tok.chat_template or ""`."""
        source = self.template or self.tok.chat_template or ""
        if not isinstance(source, str):
            raise TypeError(f"the tokenizer's chat template is a {type(source).__name__}, not one template")
        return {"chat_template": source, "eos_token": self.tok.eos_token}

    def render(self, messages, tools):
        return self.tok.apply_chat_template(messages, tools=tools, add_generation_prompt=True, tokenize=False,
                                            chat_template=self.template, **self.kwargs)

    def token_id(self, s):
        ids = self.tok.convert_tokens_to_ids([s])
        return ids[0] if ids and ids[0] != self.tok.unk_token_id else None

    def decode(self, ids):
        return self.tok.decode(ids, skip_special_tokens=False)

    def resolve_device(self):
        """`auto` as `HF.__init__` reads it."""
        import torch
        if self.device == "auto":
            self.device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
        return self.device

    def describe(self):
        """What will answer the prompts, without loading it: torch is imported, the weights are not."""
        import torch, transformers
        from transformers import AutoConfig
        n_ctx = getattr(AutoConfig.from_pretrained(self.repo), "max_position_embeddings", None)
        return {"library": "transformers", "version": transformers.__version__, "build": f"torch {torch.__version__}",
                "device": self.resolve_device(), "dtype": self.dtype,
                "n_ctx": n_ctx if isinstance(n_ctx, int) and not isinstance(n_ctx, bool) and n_ctx > 0 else None}

    def load(self):
        """The model, on the first prompt: `info` and `render` never import torch."""
        if self.model is None:
            import torch
            from transformers import AutoModelForCausalLM
            device = self.resolve_device()
            print(f"capri_ref: loading {self.repo} as {self.dtype} on {device}", file=sys.stderr, flush=True)
            model = AutoModelForCausalLM.from_pretrained(self.repo, dtype=getattr(torch, self.dtype)).to(device).eval()
            self.torch, self.device, self.model = torch, device, model
        return self.model

    def generate(self, prompt, max_new, call_token, stop_strings):
        """One prompt, greedily, as a Generation.

        The probabilities are `HF.generate`'s: a float32 softmax over the vocabulary, not the
        float64 one the engines that step logits themselves use. A row built from this Generation
        is then the row `cli.run_engine` builds, to the last bit of `p_call`. `call_margin` is
        new here: `margin` of the logits `HF.generate` takes its probabilities from.

        Where this parts from Python: with no stop string that is one token `HF.generate` dies on
        a bare StopIteration; this says what is missing. A probability that is not a number is an
        error here, where Python would write `NaN` into the row, which is not JSON. And whatever
        the model raises on this prompt is a CaseFailed: the run goes on, where Python's stops.
        """
        call_id = self.token_id(call_token) if call_token else next(
            (i for o in CALL_OPENERS if (i := self.token_id(o)) is not None), None)
        stop_ids = {i for s in stop_strings if s and (i := self.token_id(s)) is not None}
        if not stop_ids:
            raise ValueError(f"none of the stop strings {stop_strings} is one token of {self.repo}")
        ids = self.tok(prompt, add_special_tokens=False).input_ids
        model, t = self.load(), self.torch
        t0 = time.time()
        try:
            with t.no_grad():
                g = model.generate(
                    t.tensor([ids], device=self.device), attention_mask=t.ones(1, len(ids), dtype=t.long, device=self.device),
                    max_new_tokens=max_new, do_sample=False, num_beams=1, repetition_penalty=1.0,
                    temperature=None, top_p=None, top_k=None, eos_token_id=sorted(stop_ids),
                    pad_token_id=next(iter(stop_ids)), output_logits=True, return_dict_in_generate=True)
            out = g.sequences[0, len(ids):].tolist()
            p = [t.softmax(l[0].float(), -1)[call_id].item() if call_id is not None else None for l in g.logits]
            margins = [margin(l[0].float(), call_id) if call_id is not None else None for l in g.logits]
            if any(x is not None and not math.isfinite(x) for x in p):
                raise ValueError("p(call) is not a number")
        except Exception as e:
            raise CaseFailed(f"{type(e).__name__}: {e}" if str(e) else type(e).__name__) from e
        seconds = time.time() - t0
        return {
            "pieces": [self.decode([i]) for i in out], "p_call": p, "call_margin": margins,
            "text": self.decode([i for i in out if i not in stop_ids]),
            "stopped": bool(out) and out[-1] in stop_ids, "prompt_tokens": len(ids), "seconds": seconds,
        }


def _is(kind):
    return lambda v: isinstance(v, kind) and not isinstance(v, bool)


def _list_of(ok):
    return lambda v: isinstance(v, list) and all(ok(x) for x in v)


_none = lambda v: v is None
_either = lambda a, b: lambda v: a(v) or b(v)

# op -> its fields, each with the test a value must pass and what to call a value that fails it.
OPS = {
    "info": {},
    "describe": {},
    "render": {"messages": (_list_of(_is(dict)), "a list of messages"),
               "tools": (_either(_none, _list_of(_is(dict))), "a list of tools or null")},
    "generate": {"prompt": (_is(str), "a string"), "max_new": (_is(int), "an integer"),
                 "call_token": (_either(_none, _is(str)), "a string or null"),
                 "stop_strings": (_list_of(_either(_none, _is(str))), "a list of strings")},
}


def answer(ref, line):
    """One request line -> the value to answer with. Raises with the message for `{"error": ...}`."""
    try:
        request = json.loads(line)
    except ValueError as e:  # bad JSON, or bytes that are not UTF-8
        raise ValueError(f"the request is not a JSON line: {e}") from None
    if not isinstance(request, dict):
        raise ValueError(f"the request is a JSON {type(request).__name__}, not an object")
    op = request.get("op")
    if not isinstance(op, str) or op not in OPS:
        raise ValueError(f"unknown op {op!r}: expected one of {', '.join(OPS)}")
    fields = OPS[op]
    for name, (ok, what) in fields.items():
        if name not in request:
            raise ValueError(f"{op}: {name!r} is missing")
        if not ok(request[name]):
            raise ValueError(f"{op}: {name!r} must be {what}")
    return getattr(ref, op)(**{name: request[name] for name in fields})


def serve(ref, lines, out):
    """Answer every line until the input ends. No request ends the loop: what fails is answered as an error."""
    for line in iter(lines.readline, b""):
        try:
            reply = json.dumps({"ok": answer(ref, line)}, allow_nan=False)
        except CaseFailed as e:
            reply = json.dumps({"error": str(e), "case": True})
        except Exception as e:
            message = f"{type(e).__name__}: {e}" if str(e) else type(e).__name__
            reply = json.dumps({"error": message})
        out.write(reply.encode() + b"\n")
        out.flush()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--reference", required=True, help="HF repo or local dir of the unquantised source model")
    ap.add_argument("--template", help="Jinja chat template file (default: the reference's)")
    ap.add_argument("--template-kwargs", default="{}", help='e.g. \'{"enable_thinking": false}\'')
    ap.add_argument("--device", default="auto", help="auto, cpu, mps, cuda")
    ap.add_argument("--dtype", default="float32")
    a = ap.parse_args(argv)
    # The protocol owns stdout. Keep a private handle on it and point descriptor 1 at stderr, so a
    # print from transformers, torch or a C library under them cannot land between two answers.
    sys.stdout.flush()
    out = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    try:
        kwargs = json.loads(a.template_kwargs)
        if not isinstance(kwargs, dict):
            raise ValueError("expected a JSON object")
    except ValueError as e:
        sys.exit(f"capri_ref: --template-kwargs {a.template_kwargs!r}: {e}")
    try:  # read as UTF-8 whatever the locale says; cli.main's Path.read_text follows the locale
        template = open(a.template, encoding="utf-8").read() if a.template else None
    except OSError as e:
        sys.exit(f"capri_ref: --template: {e}")
    from transformers import AutoTokenizer
    try:
        tok = AutoTokenizer.from_pretrained(a.reference)
    except Exception as e:
        sys.exit(f"capri_ref: cannot load the tokenizer of {a.reference}: {e}")
    try:
        serve(Reference(a.reference, tok, template, kwargs, a.device, a.dtype), sys.stdin.buffer, out)
    except BrokenPipeError:  # the Rust side went away; there is nobody left to answer
        pass


if __name__ == "__main__":
    main()
