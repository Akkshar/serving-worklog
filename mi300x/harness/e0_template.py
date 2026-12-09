#!/usr/bin/env python3
"""#7 part 2 (MI300X), PROTOCOL v1.4: E0's expected prompt lengths. For each prompt of prompts.json, the number
of tokens the model's own chat template gives for it as one user message (add_generation_prompt, enable_thinking
False). A server that applied the template reports exactly this as usage.prompt_tokens (analysis/e0.py's check).

Part 1 computed these in analysis/e0.py with the vLLM venv's transformers, from the laptop's model folders. M3 isn't on
the laptop, so run-e0-mi300x.sh runs this script inside the vLLM image (its transformers, as part 1 used vLLM's), on
the model folder the servers load, and keeps the result in each run folder as template.json. With PLATFORM=mi300x,
e0.py reads template.json instead of loading the tokenizer.
The call is e0.py's template_len, unchanged. If the tokenizer has no chat template of its own, the folder's
chat_template.jinja (or chat_template.json's "chat_template") is passed instead, and template_source says which. The
check itself shows whether the servers used the same template.
Standard library and transformers only (the image's python).
Usage: e0_template.py <model_dir> <prompts.json>     prints the JSON
"""
import json
import pathlib
import sys


def main(argv):
    if len(argv) != 2:
        sys.exit(__doc__)
    model, prompts = pathlib.Path(argv[0]), json.loads(pathlib.Path(argv[1]).read_text())["prompts"]
    import transformers
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(model))
    kw, source = {}, "tokenizer"
    if not getattr(tok, "chat_template", None):
        if (model / "chat_template.jinja").exists():
            kw, source = {"chat_template": (model / "chat_template.jinja").read_text()}, "chat_template.jinja"
        elif (model / "chat_template.json").exists():
            kw = {"chat_template": json.loads((model / "chat_template.json").read_text())["chat_template"]}
            source = "chat_template.json"
        else:
            sys.exit(f"e0_template.py: {model} has no chat template (tokenizer, chat_template.jinja, chat_template.json)")
    tokens = {}
    for p in prompts:
        ids = tok.apply_chat_template([{"role": "user", "content": p["text"]}], add_generation_prompt=True,
                                      tokenize=True, enable_thinking=False, **kw)
        if hasattr(ids, "keys"):  # transformers 5 returns a BatchEncoding
            ids = ids["input_ids"]
        tokens[p["id"]] = len(ids)
    print(json.dumps({"model_dir": str(model), "transformers": transformers.__version__,
                      "tokenizer_class": type(tok).__name__, "template_source": source, "enable_thinking": False,
                      "tokens": tokens}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
