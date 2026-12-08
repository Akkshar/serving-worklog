#!/usr/bin/env python3
"""#7 serving worklog: weight bytes per model, from the safetensors headers (PROTOCOL section 5, roofline fraction).

Reads only each file's JSON header (tensor name, dtype, shape, data offsets); no tensor data is loaded. Writes
model-bytes.json to data/derived (common.DERIVED, so DERIVED_DIR redirects it for trial runs, as for every other
script; run.sh never sets it), or to the path given as the first argument, with, per model:
- read_per_step_bytes: PROTOCOL v1.2's weight bytes per decode step (section 5): every tensor except the input
  embedding table (a decode step reads one row of it), with the LM head counted once whether or not it is tied;
- on_disk_bytes: sum of every tensor's byte size, v1's definition, kept for reference (section 13);
- groups: bytes by tensor group (input embedding, LM head, transformer layers, other);
- tie_word_embeddings from config.json, and whether the checkpoint also stores a separate lm_head tensor.

Part 2 (PROTOCOL v1.5 DRAFT): bootstrap.sh runs this on the VM, where the models are, as
  weights.py <out> M2=<model dir> M3=<model dir>
(explicit models replace the laptop's two), and pull-from-vm.sh brings <out> back as data/mi300x-step0/model-bytes.json
for e1.py. M3 (Qwen3.8-27B) is a vision-language checkpoint with a multi-token-prediction head: two more groups,
vision (tensors under "visual.") and mtp (under "mtp."), which a text decode step doesn't read (no image input; no
speculative decoding, so the MTP head is idle). Both stay out of read_per_step_bytes and in on_disk_bytes. Part 1's
models have neither group, so their numbers don't change. Standard library only (the VM's system python3).
"""
import json
import pathlib
import struct
import sys

MODELS = {
    "M1": pathlib.Path.home() / "models/Qwen3-1.7B",
    "M2": pathlib.Path.home() / "models/Qwen2.5-7B-Instruct-AWQ",
}
DTYPE_BYTES = {"BF16": 2, "F16": 2, "F32": 4, "I32": 4, "I64": 8, "U8": 1, "I8": 1, "F8_E4M3": 1, "BOOL": 1}


def tensors(model_dir):
    files = sorted(model_dir.glob("*.safetensors"))
    if not files:
        raise SystemExit(f"{model_dir}: no *.safetensors files")
    for f in files:
        with open(f, "rb") as fh:
            (n,) = struct.unpack("<Q", fh.read(8))
            header = json.loads(fh.read(n))
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            a, b = meta["data_offsets"]
            size = 1
            for s in meta["shape"]:
                size *= s
            if size * DTYPE_BYTES[meta["dtype"]] != b - a:
                raise SystemExit(f"{f.name}:{name}: shape x dtype != data offsets")
            yield name, meta["dtype"], b - a


def group(name):
    if name.startswith("visual.") or ".visual." in name:  # before the others: the vision tower has its own layers
        return "vision"
    if name.startswith("mtp.") or ".mtp." in name:
        return "mtp"
    if name.endswith("embed_tokens.weight"):
        return "input_embedding"
    if name.startswith("lm_head."):
        return "lm_head"
    if ".layers." in name:
        return "layers"
    return "other"


def model_bytes(mid, model_dir):
    cfg = json.loads((model_dir / "config.json").read_text())
    groups, dtypes, n = {}, {}, 0
    for name, dt, nbytes in tensors(model_dir):
        g = group(name)
        groups[g] = groups.get(g, 0) + nbytes
        dtypes[dt] = dtypes.get(dt, 0) + nbytes
        n += 1
    tied = bool(cfg.get("tie_word_embeddings", cfg.get("text_config", {}).get("tie_word_embeddings", False)))
    has_lm_head = "lm_head" in groups
    on_disk = sum(groups.values())
    # one decode step: all layers + other (norms) + the LM head once; the input embedding contributes one row only.
    # vision and mtp (part 2's M3) aren't read by a text decode step.
    head = groups["lm_head"] if has_lm_head else groups["input_embedding"]
    read_per_step = groups.get("layers", 0) + groups.get("other", 0) + head
    return {
        "model": mid, "dir": str(model_dir), "revision": (model_dir / "REVISION").read_text().strip()
        if (model_dir / "REVISION").exists() else None,
        "tensors": n, "tie_word_embeddings": tied, "stores_lm_head": has_lm_head,
        "groups": groups, "dtypes": dtypes, "on_disk_bytes": on_disk, "read_per_step_bytes": read_per_step,
        "safetensors_file_bytes": sum(f.stat().st_size for f in model_dir.glob("*.safetensors")),
    }


def main(out, models=None):
    res = {mid: model_bytes(mid, d) for mid, d in (models or MODELS).items()}
    out = pathlib.Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1) + "\n")
    for m in res.values():
        print(m["model"], m["revision"], "tied" if m["tie_word_embeddings"] else "untied",
              "stores lm_head" if m["stores_lm_head"] else "no lm_head tensor",
              {k: f"{v / 1e9:.3f} GB" for k, v in m["groups"].items()},
              f"on_disk {m['on_disk_bytes'] / 1e9:.3f} GB, read/step {m['read_per_step_bytes'] / 1e9:.3f} GB")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        explicit = dict(a.split("=", 1) for a in sys.argv[2:])
        main(sys.argv[1], {m: pathlib.Path(d) for m, d in explicit.items()} or None)
    else:
        from common import DERIVED  # only here, so the VM's system python3 runs this without numpy (bench/points.py)
        main(DERIVED / "model-bytes.json")
