#!/usr/bin/env python3
"""CPU test only: a stand-in for the `docker` commands the MI300X harness uses, so it runs end to end on the laptop
with no Docker and no GPU. "Containers" are local processes; "images" are the laptop's two venvs.

Images: any ref containing "vllm" runs with $FAKE_PY_VLLM, any containing "sglang" with $FAKE_PY_SGLANG (the laptop's
.venv-vllm and .venv-sglang pythons, which have the stack, torch, fastapi and uvicorn). Digests and ids are sha256s of
the ref: test values.
- run -d: a vLLM or SGLang server command starts standin_server.py on the same --port and model folder (its chat
  template, for E0), with the KV sizes the command pins (--kv-cache-memory-bytes; --max-total-tokens and --max-mamba-cache-size) and the model's bytes per token and
  per sequence from its config.json. When the command pins none (the KV probe), test values stand in for each stack's
  default: FAKE_PROBE_KV_VLLM / FAKE_PROBE_POOL_VLLM (hybrid), FAKE_PROBE_KV_SGLANG, FAKE_PROBE_SLOTS_SGLANG. Any other
  command runs as given. Output goes to the container's log.
- run --rm: runs the command in the foreground ("python3" is the image's python); -v mounts are applied to the
  arguments by rewriting the container path to the host path.
- exec <name> <command>: runs the command as a local process, the run's -v mounts applied as for run --rm; "python3"
  is the image's python, "vllm" and "sglang" the image venv's console scripts (the native-client cross-check). It runs
  with CUDA_VISIBLE_DEVICES empty and the Hugging Face libraries offline: the laptop's GPU and network stay untouched.
  FAKE_NATIVE_FAIL=1 makes a native client exit 2 at once, as one whose flags the image doesn't take would.
- ps -q, logs [-f], inspect -f '{{.State.Running}}' / '{{.State.ExitCode}}', stop [-t N], rm [-f],
  image inspect [-f '{{.Id}}' / '{{index .RepoDigests 0}}'], pull, version.
State lives in $FAKE_DOCKER_STATE.
"""
import hashlib
import json
import os
import pathlib
import signal
import subprocess
import sys
import time

H = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(H.parent))
import kv_rule  # noqa: E402  (the harness's own, as bootstrap.sh and run-linux.sh use it)

ST = pathlib.Path(os.environ.get("FAKE_DOCKER_STATE", "/tmp/fake-docker"))
VALUE_FLAGS = {"--name", "--network", "--ipc", "--group-add", "--cap-add", "--security-opt", "--device", "-v",
               "--volume", "--entrypoint", "-e", "--env", "-w", "--shm-size", "-p"}


def err(m, rc=1):
    print(f"fake docker: {m}", file=sys.stderr)
    return rc


def image_py(ref):
    for key in ("sglang", "vllm"):  # sglang first: an SGLang image ref may mention vllm, not the reverse here
        if key in ref:
            return os.environ.get(f"FAKE_PY_{key.upper()}")
    return None


def alive(pid):
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    try:  # a zombie is dead for our purposes
        return pathlib.Path(f"/proc/{pid}/stat").read_text().split(") ")[1][0] != "Z"
    except OSError:
        return False


def cpath(name):
    return ST / "containers" / f"{name}.json"


def load(name):
    p = cpath(name)
    if not p.exists():
        return None
    c = json.loads(p.read_text())
    if c["running"] and not alive(c["pid"]):
        c.update(running=False, exit_code=c.get("exit_code", 1))
        save(c)
    return c


def save(c):
    cpath(c["name"]).parent.mkdir(parents=True, exist_ok=True)
    cpath(c["name"]).write_text(json.dumps(c))


def all_containers():
    return [load(p.stem) for p in sorted((ST / "containers").glob("*.json"))] if (ST / "containers").exists() else []


def opt(args, name, default=None):
    return args[args.index(name) + 1] if name in args else default


def parse_run(args):
    flags, i = {"-v": [], "-d": False, "--rm": False}, 0
    while i < len(args) and args[i].startswith("-"):
        a = args[i]
        if a in VALUE_FLAGS:
            if a in ("-v", "--volume"):
                flags["-v"].append(args[i + 1])
            else:
                flags[a] = args[i + 1]
            i += 2
        else:
            flags[a] = True
            i += 1
    return flags, args[i], args[i + 1:]


def map_mounts(argv, mounts):
    pairs = []
    for m in mounts:
        host, ctr = m.split(":")[:2]
        pairs.append((ctr.rstrip("/"), host.rstrip("/")))
    out = []
    for a in argv:
        for ctr, host in pairs:
            if a == ctr or a.startswith(ctr + "/"):
                a = host + a[len(ctr):]
                break
        out.append(a)
    return out


def server_cmd(image, cmd):
    """The stand-in command for a stack's server command, or None if it isn't one. The model's config.json (through
    the mounts) gives its bytes per token and per sequence (kv_rule.py, as on the VM); the command's KV flags give the
    sizes; with no KV flags (the KV probe), the FAKE_PROBE_* test values stand in for each stack's default."""
    py = image_py(image)
    if cmd[:2] == ["vllm", "serve"]:
        stack, model = "vllm", cmd[2]
    elif "sglang.launch_server" in cmd:
        stack, model = "sglang", opt(cmd, "--model-path")
    else:
        return None
    cb = kv_rule.config_bytes(json.loads((pathlib.Path(model) / "config.json").read_text()))
    n_lin = cb["linear_attention_layers"]
    per = cb.get("state_bytes_per_layer", {"ssm": 0, "conv": 0})
    args = ["--kv-bytes-per-token", str(cb["kv_bytes_per_token"]),
            "--ssm-bytes-per-seq", str(n_lin * per["ssm"]), "--conv-bytes-per-seq", str(n_lin * per["conv"])]
    if stack == "vllm":
        b = opt(cmd, "--kv-cache-memory-bytes")
        if not b:
            b = (os.environ.get("FAKE_PROBE_POOL_VLLM", str(100 * 2 ** 30)) if n_lin
                 else str(int(os.environ.get("FAKE_PROBE_KV_VLLM", 1000000)) * cb["kv_bytes_per_token"]))
        args += ["--pool-bytes", b]
        if "--disable-prefix-caching" in cmd:   # as vLLM 0.32.0 (the pinned image) would: no --disable- aliases there
            sys.exit("fake docker: vllm serve: error: unrecognized arguments: --disable-prefix-caching")
        prefix_off = "--no-enable-prefix-caching" in cmd
    else:
        args += ["--kv-tokens", opt(cmd, "--max-total-tokens") or os.environ.get("FAKE_PROBE_KV_SGLANG",
                                                                               "700000" if n_lin else "900000")]
        if n_lin:
            args += ["--state-slots", opt(cmd, "--max-mamba-cache-size") or os.environ.get("FAKE_PROBE_SLOTS_SGLANG", "300")]
        prefix_off = "--disable-radix-cache" in cmd
    return [py, str(H / "standin_server.py"), "--stack", stack, "--port", opt(cmd, "--port"), "--model", model,
            *args,
            *(["--prefix-off"] if prefix_off else []),
            "--load-s", os.environ.get("FAKE_LOAD_S", "2"), "--token-delay", os.environ.get("FAKE_TOKEN_DELAY", "0.001")]


def cmd_run(args):
    flags, image, cmd = parse_run(args)
    if image_py(image) is None:
        return err(f"Unable to find image '{image}' locally", 125)
    if cmd and cmd[0] == "python3":
        cmd = [image_py(image)] + cmd[1:]
    if flags.get("--entrypoint"):
        ep = flags["--entrypoint"]
        cmd = [image_py(image) if ep == "python3" else ep] + cmd
    cmd = map_mounts(cmd, flags["-v"])
    if not flags["-d"]:
        return subprocess.run(cmd).returncode
    name = flags.get("--name") or f"fake{int(time.time() * 1000)}"
    if load(name) and load(name)["running"]:
        return err(f'Conflict. The container name "/{name}" is already in use', 125)
    cid = hashlib.sha256(f"{name}{time.time()}".encode()).hexdigest()
    log = ST / "logs" / f"{name}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    real = server_cmd(image, cmd) or cmd
    p = subprocess.Popen(real, stdout=open(log, "w"), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                         start_new_session=True)
    save({"name": name, "id": cid, "pid": p.pid, "image": image, "cmd": cmd, "running": True, "log": str(log),
          "mounts": flags["-v"]})
    print(cid)
    return 0


def cmd_logs(args):
    follow = "-f" in args
    c = load(args[-1])
    if c is None:
        return err(f"No such container: {args[-1]}")
    with open(c["log"]) as f:
        while True:
            chunk = f.read()
            if chunk:
                sys.stdout.write(chunk)
                sys.stdout.flush()
            if not follow or not alive(c["pid"]):
                sys.stdout.write(f.read())
                return 0
            time.sleep(0.2)


def cmd_inspect(args):
    fmt, name = opt(args, "-f"), args[-1]
    c = load(name)
    if c is None:
        return err(f"No such object: {name}")
    if fmt == "{{.State.Running}}":
        print("true" if c["running"] else "false")
    elif fmt == "{{.State.ExitCode}}":
        print(c.get("exit_code", 0))
    else:
        print(json.dumps([c]))
    return 0


def kill_wait(c, timeout):
    try:
        os.killpg(c["pid"], signal.SIGTERM)
    except OSError:
        pass
    t0 = time.time()
    while alive(c["pid"]) and time.time() - t0 < timeout:
        time.sleep(0.1)
    code = 0
    if alive(c["pid"]):
        try:
            os.killpg(c["pid"], signal.SIGKILL)
        except OSError:
            pass
        code = 137
    c.update(running=False, exit_code=code)
    save(c)


def cmd_stop(args):
    c = load(args[-1])
    if c is None:
        return err(f"No such container: {args[-1]}")
    if c["running"]:
        kill_wait(c, float(opt(args, "-t", 10)))
    print(c["name"])
    return 0


def cmd_rm(args):
    c = load(args[-1])
    if c is None:
        return err(f"No such container: {args[-1]}")
    if c["running"]:
        if "-f" not in args:
            return err("container is running: stop it first, or use -f")
        kill_wait(c, 0)
    cpath(c["name"]).unlink()
    return 0


def cmd_exec(args):
    c = load(args[0])
    if c is None or not c["running"]:
        return err(f"container {args[0]} is not running")
    cmd = map_mounts(args[1:], c.get("mounts", []))
    native = cmd[:1] == ["vllm"] or "sglang.benchmark.serving" in cmd
    if native and os.environ.get("FAKE_NATIVE_FAIL") == "1":
        return err("native client failing on purpose (FAKE_NATIVE_FAIL=1): unrecognized arguments", 2)
    if cmd and cmd[0] == "python3":
        cmd = [image_py(c["image"])] + cmd[1:]
    elif cmd and cmd[0] in ("vllm", "sglang"):
        cmd = [str(pathlib.Path(image_py(c["image"])).with_name(cmd[0]))] + cmd[1:]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    return subprocess.run(cmd, env=env).returncode


def cmd_image(args):
    if not args or args[0] != "inspect":
        return err("only `image inspect` is faked")
    fmt, ref = opt(args, "-f"), args[-1]
    if image_py(ref) is None:
        return err(f"No such image: {ref}")
    h = hashlib.sha256(ref.split("@")[0].encode()).hexdigest()
    if fmt == "{{.Id}}":
        print(f"sha256:{h}")
    elif fmt == "{{index .RepoDigests 0}}":
        print(ref if "@sha256:" in ref else f"{ref.rsplit(':', 1)[0]}@sha256:{h}")
    else:
        print(json.dumps([{"Id": f"sha256:{h}", "RepoTags": [ref]}]))
    return 0


def main(argv):
    if not argv:
        return err("no command")
    cmd, args = argv[0], argv[1:]
    if cmd == "ps":
        for c in all_containers():
            if c and c["running"]:
                print(c["id"][:12])
        return 0
    if cmd == "version":
        print("fake docker 0.0.0 (CPU test stand-in)")
        return 0
    if cmd == "pull":
        print(f"fake pull: {args[-1]} (nothing downloaded)")
        return 0 if image_py(args[-1]) else err(f"pull access denied for {args[-1]}")
    fn = {"run": cmd_run, "logs": cmd_logs, "inspect": cmd_inspect, "stop": cmd_stop, "rm": cmd_rm,
          "exec": cmd_exec, "image": cmd_image}.get(cmd)
    return fn(args) if fn else err(f"`{cmd}` is not faked")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
