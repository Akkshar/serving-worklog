#!/usr/bin/env python3
"""#7 part 2 (MI300X), PROTOCOL v1.4: read the frozen settings in pins.json (or the file $PINS names).

  pins.py get <dotted.key>      print one value (e.g. models.M2.kv_tokens); null, true and false as in JSON
  pins.py check [model ...]     exit 1, listing them, if any value is still TBD. With model ids, only those models'
                                entries count (an order that runs M2 only needn't wait for M3's pins)
  pins.py sha256                the pins file's sha256 (recorded in every run.json)
  pins.py suggest <step0_dir>   the values step 0 measured, as a pins fragment (bootstrap.sh writes pins-suggest.json)
  pins.py models-spec [--m2-fallback]
                                "M2=<repo>@<revision> M3=<repo>@<revision>" from the pins, for bootstrap.sh's downloads;
                                --m2-fallback gives M2's fallback checkpoint (BF16) instead of AWQ
  pins.py fill <step0_dir>      fill the pins step 0 measures, by rule, into the pins file (and a copy, pins-filled.json,
                                in <step0_dir>, which pull-from-vm.sh brings back); refuses, writing nothing, if a
                                check fails

Pins are the VM's equivalent of the laptop's frozen constants in bench/run.sh and servers.sh (T_START, FREE_FLOOR,
DRIVER, KV_TOKENS). PROTOCOL v1.4 fixes them in two stages (the user's decision, 2026-12-08):
- at pre-registration, in the commit: every rule and margin, both image digests and every model revision;
- at step 0 on the VM, by `fill`, with no other choice: ROCm and driver versions, the idle temperature, the free VRAM,
  each model's folder (M2: AWQ, or its BF16 fallback if a stack can't start on AWQ in the KV probe) and the KV sizes
  (kv_rule.py's rules). `fill` checks that the images and revisions step 0 used are the pinned ones, that the gate
  sensor is the pinned one, and that the model configs give the pinned bytes; it changes no value already filled.
After that they only change by a new PROTOCOL version.
"""
import hashlib
import json
import os
import pathlib
import sys

PATH = pathlib.Path(os.environ.get("PINS", pathlib.Path(__file__).with_name("pins.json")))


def load():
    return json.loads(PATH.read_text())


def get(d, key):
    for k in key.split("."):
        d = d[k]
    return d


def tbd(d, prefix=""):
    if isinstance(d, dict):
        for k, v in d.items():
            if not k.startswith("_"):
                yield from tbd(v, f"{prefix}{k}.")
    elif d == "TBD":
        yield prefix.rstrip(".")


def suggest_text(p, home):
    s0 = json.loads((home / "step0.json").read_text())
    out = {"rocm_version": s0.get("rocm_version"), "amdgpu_driver_version": s0.get("driver_version"),
           "gate_sensor": s0.get("gate_sensor"), "idle_c": s0.get("idle_c"),
           "free_vram_step0_mib": s0.get("free_mib")}
    if (home / "images.json").exists():
        out["images"] = {s: v.get("pinned_ref") for s, v in json.loads((home / "images.json").read_text()).items()}
    models = json.loads((home / "models.json").read_text()) if (home / "models.json").exists() else {}
    kv = json.loads((home / "kv-probe.json").read_text()) if (home / "kv-probe.json").exists() else {}
    keys = ("hybrid", "kv_tokens", "kv_bytes_per_token", "kv_pool_bytes", "state_slots", "state_bytes_per_seq")
    out["models"] = {}
    for m, v in models.items():
        r = kv.get(m, {}).get("result", {})
        out["models"][m] = {"dir": v.get("dir"), **{k: r[k] for k in keys if k in r}}
        if "error" in r:
            out["models"][m]["kv_rule_error"] = r["error"]
        # the pins' sizes were computed by hand from a config read before pre-registration: they must match the
        # pinned revision's config.json
        pm = p.get("models", {}).get(m, {})
        diff = {k: [pm[k], r[k]] for k in ("hybrid", "kv_bytes_per_token", "state_bytes_per_seq")
                if k in r and isinstance(pm.get(k), (bool, int)) and pm[k] != r[k]}
        if diff:
            out["models"][m]["differs_from_pins"] = diff
    if kv:
        out["kv_probe"] = kv
    if (home / "bandwidth.json").exists():
        out["bandwidth_gb_per_s"] = {f'{r["gib"]:g} GiB': r["gb_per_s"]
                                     for r in json.loads((home / "bandwidth.json").read_text())["results"]}
    return json.dumps(out, indent=1)


FILLED_TOP = ("rocm_version", "amdgpu_driver_version", "idle_c", "free_vram_step0_mib")
FILLED_MODEL = ("dir", "kv_tokens", "kv_pool_bytes", "state_slots")


def models_spec(p, fallback=False):
    out = []
    for m, v in p["models"].items():
        src = v.get("fallback") if (m == "M2" and fallback) else v
        if not src or "TBD" in (src.get("repo"), src.get("revision")) or not src.get("repo") or not src.get("revision"):
            sys.exit(f"pins.py: {PATH} has no pinned repo and revision for {m}{' (fallback)' if src is not v else ''}")
        out.append(f"{m}={src['repo']}@{src['revision']}")
    return " ".join(out)


def fill(p, home):
    """The step-0 pins by rule. Returns (new pins, problems); nothing is written if there are problems."""
    sug = json.loads(suggest_text(p, home))
    new, bad = json.loads(json.dumps(p)), []
    imgs = json.loads((home / "images.json").read_text()) if (home / "images.json").exists() else {}
    for st, ref in p.get("images", {}).items():
        got = imgs.get(st, {}).get("pinned_ref")
        if ref == "TBD":
            bad.append(f"images.{st} is TBD: image digests are pinned at pre-registration, not at step 0")
        elif got != ref:
            bad.append(f"images.{st}: step 0 used {got}, the pins say {ref}")
    if sug.get("gate_sensor") != p.get("gate_sensor"):
        bad.append(f"gate sensor: step 0 read {sug.get('gate_sensor')}, the pins say {p.get('gate_sensor')}")
    models = json.loads((home / "models.json").read_text()) if (home / "models.json").exists() else {}
    for m, pm in p["models"].items():
        got = models.get(m)
        if not got:
            bad.append(f"{m}: not in step 0's models.json")
            continue
        allowed = [(pm.get("repo"), pm.get("revision"))]
        if m == "M2" and pm.get("fallback"):
            allowed.append((pm["fallback"].get("repo"), pm["fallback"].get("revision")))
        if (got.get("repo"), got.get("revision")) not in allowed:
            bad.append(f"{m}: step 0 downloaded {got.get('repo')}@{got.get('revision')}, not a pinned checkpoint")
        sm = sug["models"].get(m, {})
        for k in ("kv_rule_error", "differs_from_pins"):
            if k in sm:
                bad.append(f"{m}: {k} {sm[k]}")
        for k in FILLED_MODEL:
            if k not in pm:
                continue
            v = sm.get(k)
            if v is None:
                bad.append(f"{m}: step 0 gives no {k}")
            elif pm[k] == "TBD":
                new["models"][m][k] = v
            elif pm[k] != v:
                bad.append(f"models.{m}.{k} is already {pm[k]}; step 0 gives {v}")
    for k in FILLED_TOP:
        v = sug.get(k)
        if v is None:
            bad.append(f"step 0 gives no {k}")
        elif p.get(k) == "TBD":
            new[k] = v
        elif p.get(k) != v:
            bad.append(f"{k} is already {p.get(k)}; step 0 gives {v}")
    left = [k for k in tbd(new)]
    if left:
        bad.append(f"still TBD after filling: {', '.join(left)}")
    return new, bad


def main(argv):
    if not argv:
        sys.exit(__doc__)
    p = load()
    if argv[0] == "get":
        v = get(p, argv[1])
        print(json.dumps(v) if v is None or isinstance(v, bool) else v)   # null, true, false as in JSON
        return 0
    if argv[0] == "check":
        models = set(argv[1:])
        missing = [k for k in tbd(p) if not (models and k.startswith("models.") and k.split(".")[1] not in models)]
        if missing:
            print(f"pins.py: {PATH} still has TBD: {', '.join(missing)}")
            return 1
        return 0
    if argv[0] == "sha256":
        print(hashlib.sha256(PATH.read_bytes()).hexdigest())
        return 0
    if argv[0] == "suggest":
        print(suggest_text(p, pathlib.Path(argv[1])))
        return 0
    if argv[0] == "models-spec":
        print(models_spec(p, fallback="--m2-fallback" in argv[1:]))
        return 0
    if argv[0] == "fill":
        home = pathlib.Path(argv[1])
        new, bad = fill(p, home)
        if bad:
            print(f"pins.py fill: nothing written; {len(bad)} problem(s):")
            for x in bad:
                print(f"  - {x}")
            return 1
        text = json.dumps(new, indent=1) + "\n"
        tmp = PATH.with_name(PATH.name + ".tmp")
        tmp.write_text(text)
        tmp.replace(PATH)
        (home / "pins-filled.json").write_text(text)
        print(f"pins.py fill: {PATH} filled from {home}; sha256 {hashlib.sha256(text.encode()).hexdigest()}")
        return 0
    sys.exit(__doc__)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
