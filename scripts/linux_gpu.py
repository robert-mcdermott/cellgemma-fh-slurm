#!/usr/bin/env -S uv run --no-project --python 3.12 --script
"""Check, set up and verify CellGemma on Fred Hutch's cluster (or any Linux machine with an NVIDIA GPU).

    python scripts/linux_gpu.py check     operating system, driver, GPU, disk and tools against the requirements
    python scripts/linux_gpu.py setup     Python environment (Transformers and vLLM) and the pinned model download
    python scripts/linux_gpu.py verify    first predictions on the GPU and a vLLM server smoke test

On the cluster, slurm/setup.sh runs setup with the folders from slurm/env.sh. setup needs
internet access but no GPU, so it runs on maestro or another login node. check and verify need
a GPU (maestro, or a chorus node). setup lists what it will install and download and asks first (--yes skips the
question). Running it again only does what is missing. See docs/setup.md and docs/check-gpu.md.
"""

import argparse
import datetime
import json
import os
import platform
import re
import secrets
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

if __package__:
    from .download_model import TESTED_REVISION
    from .model_files import has_helpers, has_weights
else:
    from download_model import TESTED_REVISION
    from model_files import has_helpers, has_weights

ROOT = Path(__file__).resolve().parents[1]
GB = 10**9
PYTHON = "3.12"
VLLM_VERSION = "0.34.0"
CONSTRAINTS = ROOT / "requirements/linux-cuda13-py312.txt"
EXTRAS = "hf,notebook,preprocess"
ENGINES = ("both", "transformers")
MIN_DRIVER = 580           # the pinned torch and vLLM wheels use CUDA 13
MIN_GLIBC = (2, 28)        # manylinux_2_28 wheels
MIN_COMPUTE = (8, 0)       # native BF16 (Ampere or newer); FP16 silently gives empty output
MIN_GPU_MIB = 22000        # 24 GB cards report about 22.5 GiB; BF16 weights peak near 15.2 GB
MODEL_SIZE = 16 * GB
ENV_SIZE = {"both": 15 * GB, "transformers": 10 * GB}
MODULES = {"both": ["cellgemma_kit", "torch", "transformers", "accelerate", "vllm"],
           "transformers": ["cellgemma_kit", "torch", "transformers", "accelerate"]}
PANOBINOSTAT = ["--drug", "Panobinostat", "--smiles", "Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1",
                "--concentration", "0.5"]
# HDAC-inhibitor response genes seen in community runs of this example (see scripts/smoke_test.py).
HDACI_MARKERS = {"H1-0", "H3-3B", "DHRS2", "HSP90AA1", "MDM2", "CA12", "SMAD3", "NDRG1"}
PROBE = """
import importlib.metadata, importlib.util, json, sys
def version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None
spec = importlib.util.find_spec("cellgemma_kit")
print(json.dumps({
    "missing": [m for m in sys.argv[1:] if importlib.util.find_spec(m) is None],
    "toolkit": spec.origin if spec else None,
    "versions": {p: version(p) for p in ("cellgemma-kit", "torch", "transformers", "accelerate", "vllm")},
}))
"""
TORCH_PROBE = """
import json, torch
ok = torch.cuda.is_available()
print(json.dumps({"torch": torch.__version__, "cuda": torch.version.cuda, "available": ok,
                  "device": torch.cuda.get_device_name(0) if ok else None,
                  "bf16": bool(ok and torch.cuda.is_bf16_supported())}))
"""


# ----------------------------------------------------------------- this machine
def version_tuple(text):
    parts = []
    for piece in str(text).split("."):
        digits = "".join(c for c in piece if c.isdigit())
        if not digits:
            break
        parts.append(int(digits))
    return tuple(parts)


GPU_QUERY = "index,name,memory.total,memory.used,compute_cap,driver_version"


def parse_gpus(text):
    """Parse nvidia-smi --query-gpu=GPU_QUERY --format=csv,noheader,nounits (memory.used optional)."""
    gpus = []
    for line in text.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 5:
            parts.insert(3, "0")
        if len(parts) != 6:
            continue
        index, name, memory, used, compute, driver = parts
        try:
            gpu = {"index": int(index), "name": name, "memory_mib": int(float(memory)),
                   "compute": version_tuple(compute)[:2], "driver": driver}
        except ValueError:
            continue
        try:
            gpu["memory_used_mib"] = int(float(used))
        except ValueError:  # "[N/A]", for example on MIG partitions
            gpu["memory_used_mib"] = 0
        gpus.append(gpu)
    return gpus


def query_gpus():
    exe = shutil.which("nvidia-smi")
    if not exe:
        return []
    try:
        out = subprocess.run([exe, f"--query-gpu={GPU_QUERY}", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, check=True, timeout=60).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    return parse_gpus(out)


def gpu_problem(gpu):
    """Why a GPU cannot run CellGemma in BF16, or None if it can."""
    problems = []
    if gpu["compute"] < MIN_COMPUTE:
        problems.append("needs compute capability 8.0+ for BF16")
    if gpu["memory_mib"] < MIN_GPU_MIB:
        problems.append("needs a 24 GB GPU or larger")
    return "; ".join(problems) or None


def driver_ok(gpus):
    return bool(gpus) and version_tuple(gpus[0]["driver"])[:1] >= (MIN_DRIVER,)


def find_uv():
    for candidate in (shutil.which("uv"), Path.home() / ".local/bin/uv", Path.home() / ".cargo/bin/uv"):
        if candidate and os.access(str(candidate), os.X_OK):
            return str(candidate)
    return None


def existing(path):
    path = Path(path)
    while not path.exists():
        path = path.parent
    return path


def free_bytes(path):
    return shutil.disk_usage(str(existing(path))).free


def writable(path):
    """True if this user can create or change files at path (or in its nearest existing parent)."""
    return os.access(str(existing(path)), os.W_OK)


def target_platform():
    """Wheel platform of the pinned CUDA 13 packages. Installing for it explicitly lets setup run on a
    login node whose operating system is older than the GPU nodes'."""
    arch = platform.machine()
    return f"{arch}-manylinux_2_28" if arch in ("x86_64", "aarch64") else None


def find_c_compiler():
    """The C compiler Triton would use (vLLM builds small GPU helpers with it at startup), or None."""
    return os.environ.get("CC") or shutil.which("gcc") or shutil.which("clang")


def check(venv, model_dir, engine="both", need_compiler=True):
    """Print a requirements report. Returns True when this machine can run CellGemma on its GPU
    (with vLLM, which also needs a C compiler, unless need_compiler is False)."""
    ok = True

    def report(good, text, advice=""):
        print(f"  {'OK ' if good else 'NO '} {text}" + ("" if good or not advice else f" ({advice})"))

    system, arch = platform.system(), platform.machine()
    libc, libc_version = platform.libc_ver()
    good = system == "Linux" and arch in ("x86_64", "aarch64") and libc == "glibc" \
        and version_tuple(libc_version) >= MIN_GLIBC
    report(good, f"{system} {arch}, {libc or 'unknown C library'} {libc_version}".rstrip(),
           "Linux x86_64 or aarch64 with glibc 2.28+, such as RHEL 8+ or Ubuntu 20.04+, is required")
    ok &= good
    gpus = query_gpus()
    if not gpus:
        if shutil.which("nvidia-smi"):
            report(False, "nvidia-smi reported no usable GPU", "no GPU is allocated to this session, or the "
                   "driver is older than R510; setup can still run here, run check and verify with a GPU")
        else:
            report(False, "No NVIDIA driver (nvidia-smi not found)",
                   "setup can still run here; run check and verify on a GPU node")
        ok = False
    else:
        good = driver_ok(gpus)
        report(good, f"NVIDIA driver {gpus[0]['driver']}",
               f"R{MIN_DRIVER} or newer is required for the CUDA 13 builds of torch and vLLM")
        ok &= good
        usable = False
        for g in gpus:
            problem = gpu_problem(g)
            usable |= problem is None
            report(problem is None, f"GPU {g['index']}: {g['name']}, {g['memory_mib'] / 1024:.0f} GiB, "
                   f"compute capability {'.'.join(map(str, g['compute']))}, "
                   f"{g['memory_used_mib'] / 1024:.1f} GiB in use", problem or "")
        ok &= usable
    need_env = 0 if os.access(str(venv / "bin/python"), os.X_OK) else ENV_SIZE[engine]
    need_model = 0 if has_weights(model_dir) and has_helpers(model_dir) else MODEL_SIZE
    for label, path, need in (("environment", venv, need_env), ("model", model_dir, need_model)):
        free = free_bytes(path)
        status = "ready" if not need else f"needs {need / GB:g} GB"
        print(f"  {'OK ' if free >= need else '-- '} Disk for the {label}: {free / GB:.0f} GB free at {path} ({status})")
    if need_compiler:
        cc = find_c_compiler()
        report(bool(cc), f"C compiler for vLLM's GPU kernels: {cc or 'none found'}",
               "vLLM builds small GPU helpers with gcc or clang when it starts; load a compiler module "
               "(for example: module load GCC) or set CC")
        ok &= bool(cc)
    uv = find_uv()
    print(f"  {'OK ' if uv else '-- '} uv: {uv or 'not found. Install it with: curl -LsSf https://astral.sh/uv/install.sh | sh'}")
    return ok


# ----------------------------------------------------------------- environment
def probe(venv, engine):
    """Report missing modules and installed versions in the environment, or None if it doesn't exist."""
    python = venv / "bin/python"
    if not os.access(str(python), os.X_OK):
        return None
    result = subprocess.run([str(python), "-c", PROBE, *MODULES[engine]], capture_output=True, text=True)
    if result.returncode:
        return {"missing": MODULES[engine], "toolkit": None, "versions": {}}
    return json.loads(result.stdout)


def needs_install(status, engine):
    """Reasons the environment must be installed or updated (empty when it is ready)."""
    if status is None:
        return ["create the environment"]
    reasons = [f"install {', '.join(status['missing'])}"] if status["missing"] else []
    toolkit = status.get("toolkit")
    if toolkit and not Path(toolkit).resolve().is_relative_to(ROOT / "src"):
        reasons.append(f"point cellgemma_kit at this checkout (now {toolkit})")
    vllm = status["versions"].get("vllm")
    if engine == "both" and vllm and vllm != VLLM_VERSION:
        reasons.append(f"vllm {vllm} -> {VLLM_VERSION}")
    return reasons


def check_space(steps):
    volumes = {}
    for description, path, size in steps:
        print(f"  {description}\n      -> {path}")
        existing = Path(path)
        while not existing.exists():
            existing = existing.parent
        device = existing.stat().st_dev
        _, total = volumes.get(device, (existing, 0))
        volumes[device] = (existing, total + size)
    for path, required in volumes.values():
        free = shutil.disk_usage(str(path)).free
        print(f"Volume containing {path}: {free / GB:.1f} GB free, {required / GB:g} GB required.", flush=True)
        if free < required:
            raise RuntimeError("Not enough disk space. Free space or choose other folders with --venv and --model-dir.")


def run(cmd, **env):
    subprocess.run([str(c) for c in cmd], cwd=str(ROOT), check=True, env={**os.environ, **env})


def setup(venv, model_dir, engine="both", yes=False):
    """Do whatever is missing: environment, packages, model download. Asks before starting."""
    if engine not in ENGINES:
        raise RuntimeError(f"--engine must be one of {', '.join(ENGINES)}.")
    if venv == model_dir or venv in model_dir.parents or model_dir in venv.parents:
        raise RuntimeError("Use separate folders for the environment and the model.")
    status = probe(venv, engine)
    reasons = needs_install(status, engine)
    if status is not None and not writable(venv):
        # Another lab member's shared environment: use it as it is when every package is present.
        reasons = [r for r in reasons if not r.startswith("point cellgemma_kit")]
        if reasons:
            raise RuntimeError(f"{venv} needs updating ({'; '.join(reasons)}), but you cannot write to it. "
                               "Ask its owner to run setup, or choose your own --venv.")
        print(f"Using the shared environment at {venv} (read-only for you).")
    pending = model_dir / ".cellgemma_setup"
    marker = model_dir / ".cellgemma_revision"
    download = not (has_helpers(model_dir) and has_weights(model_dir)) or pending.exists()
    for file in (marker, pending):
        if file.exists() and file.read_text().strip() != TESTED_REVISION:
            raise RuntimeError(f"Different checkpoint revision in {model_dir}. Choose another --model-dir.")
    if download and not writable(model_dir):
        raise RuntimeError(f"The model at {model_dir} is incomplete and you cannot write there. "
                           "Ask its owner to finish setup, or choose your own --model-dir.")
    if not (reasons or download):
        print("Everything is already set up.")
        return False

    steps = []
    if reasons:
        if venv.exists() and not (venv / "pyvenv.cfg").is_file():
            raise RuntimeError(f"{venv} exists but is not a Python environment. Choose another --venv.")
        engines = "Transformers and vLLM " + VLLM_VERSION if engine == "both" else "Transformers"
        steps.append((f"Python {PYTHON} environment with {engines}, CUDA 13 wheels ({'; '.join(reasons)})",
                      venv, ENV_SIZE[engine]))
    if download:
        if model_dir.exists() and not (marker.is_file() or pending.is_file()) and any(model_dir.iterdir()):
            raise RuntimeError(f"Refusing to download over unrecognized files in {model_dir}. Choose another --model-dir.")
        steps.append((f"Download google/cellgemma-e4b@{TESTED_REVISION[:12]} from Hugging Face (15.6 GB)",
                      model_dir, MODEL_SIZE))
    print("CellGemma setup will:")
    check_space(steps)
    if not yes:
        if not sys.stdin.isatty():
            raise RuntimeError("Run setup in a terminal to confirm, or add --yes.")
        if input("Proceed? [y/N] ").strip().lower() not in {"y", "yes"}:
            raise RuntimeError("Setup declined. Nothing was installed or downloaded.")

    if reasons:
        uv = find_uv()
        if not uv:
            raise RuntimeError("Install uv first: curl -LsSf https://astral.sh/uv/install.sh | sh")
        if not venv.exists():
            # uv's standalone Python runs on any glibc 2.17+ node, unlike a login node's system Python.
            # Its location is UV_PYTHON_INSTALL_DIR (slurm/setup.sh puts it next to a shared environment).
            run([uv, "venv", "--python", PYTHON, venv], UV_PYTHON_PREFERENCE="only-managed")
        packages = ["-e", f"{ROOT}[{EXTRAS}]"] + ([f"vllm=={VLLM_VERSION}"] if engine == "both" else [])
        target = ["--python-platform", target_platform()] if target_platform() else []
        run([uv, "pip", "install", "--python", venv / "bin/python", *target, "-c", CONSTRAINTS, *packages])
        if needs_install(probe(venv, engine), engine):
            raise RuntimeError(f"Packages are still missing in {venv}. Check the messages above.")
    if download:
        model_dir.mkdir(parents=True, exist_ok=True)
        if not pending.exists():
            pending.write_text(TESTED_REVISION)
        run([venv / "bin/python", ROOT / "scripts/download_model.py", "--local-dir", model_dir],
            HF_HUB_OFFLINE="0", HF_HUB_DISABLE_IMPLICIT_TOKEN="1")
        if not (has_helpers(model_dir) and has_weights(model_dir)):
            raise RuntimeError(f"Incomplete download in {model_dir}. Run setup again to resume.")
        pending.unlink()
    print("Setup complete.")
    return True


# ---------------------------------------------------------------------- verify
def gpu_env(venv, model_dir, gpus):
    pythonpath = os.pathsep.join(filter(None, [str(ROOT / "src"), os.environ.get("PYTHONPATH")]))
    env = {**os.environ, "PATH": f"{venv / 'bin'}{os.pathsep}{os.environ.get('PATH', '')}",
           "VIRTUAL_ENV": str(venv), "CELLGEMMA_MODEL_DIR": str(model_dir), "HF_HUB_OFFLINE": "1",
           # This checkout's toolkit, even when a shared environment was installed from another one.
           "PYTHONPATH": pythonpath}
    env.setdefault("VLLM_NO_USAGE_STATS", "1")
    env.setdefault("DO_NOT_TRACK", "1")
    if "CUDA_VISIBLE_DEVICES" not in os.environ:  # SLURM sets it for allocated GPUs
        # On a shared node (a workstation or a head node), use the suitable GPU with the least memory in use.
        idle = min((g for g in gpus if gpu_problem(g) is None), key=lambda g: (g["memory_used_mib"], g["index"]))
        env.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(idle["index"]))
    return env


ERROR_LINE = re.compile(r"\b\w*(Error|Exception)\b:\s|\berror: ")   # Python exceptions; compiler errors
LOG_PREFIX = re.compile(r"^\(\w+ pid=\d+\) [A-Z]+ [\d-]+ [\d:]+ \[[^\]]*\] ")    # vLLM's "(EngineCore pid=..) ERROR ..."


def log_errors(log, limit=8):
    """Distinct exception lines in a log, in order. The first is usually the root cause: vLLM's
    final traceback only says that its engine failed to start."""
    found = []
    for line in Path(log).read_text(errors="replace").splitlines():
        text = LOG_PREFIX.sub("", line.strip()).strip()
        if len(text) > 300:
            text = text[:300] + " ..."
        if ERROR_LINE.search(text) and text not in found:
            found.append(text)
    return found[:limit]


def show_failure(log):
    errors = log_errors(log)
    if errors:
        print("  errors in the log (the first is usually the cause):\n    " + "\n    ".join(errors))
    print("  last lines of the log:\n    " + "\n    ".join(Path(log).read_text(errors="replace").splitlines()[-8:]))


def run_logged(cmd, log, env):
    print(f"  running: {' '.join(shlex.quote(str(c)) for c in cmd)}\n  log: {log}", flush=True)
    start = time.monotonic()
    with open(log, "w") as fh:
        code = subprocess.run([str(c) for c in cmd], cwd=str(ROOT), env=env, stdout=fh, stderr=subprocess.STDOUT).returncode
    if code:
        show_failure(log)
    return code == 0, round(time.monotonic() - start, 1)


def prediction_summary(path):
    """(passed, message) for a `cellgemma predict --out` file."""
    try:
        reps = json.loads(Path(path).read_text())["replicates"]
    except (OSError, ValueError, KeyError):
        return False, "no readable result"
    called = [len(r["up"]) + len(r["down"]) for r in reps]
    markers = set()
    for r in reps:
        markers |= HDACI_MARKERS & set(r["up"][:40] + r["down"][:40])
    passed = bool(reps) and all(called)
    return passed, (f"{len(reps)} sample(s), genes called {called}, finish {[r.get('finish_reason') for r in reps]}, "
                    f"known HDAC-inhibitor genes in the top 40 each way: {sorted(markers) or 'none'}")


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def wait_healthy(port, proc, timeout):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # never send loopback to a proxy
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return False
        try:
            with opener.open(f"http://127.0.0.1:{port}/health", timeout=5) as resp:
                if resp.status == 200:
                    return True
        except OSError:
            pass
        time.sleep(5)
    return False


def serve_and_smoke(venv, out, env, timeout=1200):
    port, key = free_port(), secrets.token_hex(24)
    server_env = {**env, "VLLM_API_KEY": key, "VLLM_HOST": "127.0.0.1", "VLLM_PORT": str(port),
                  "VLLM_CACHE_ROOT": env.get("VLLM_CACHE_ROOT") or str(out / "vllm-cache")}
    log = out / "vllm-server.log"
    print(f"  starting vLLM on 127.0.0.1:{port} (first start compiles kernels, a few minutes)\n  log: {log}", flush=True)
    start = time.monotonic()
    with open(log, "w") as fh:
        proc = subprocess.Popen(["bash", str(ROOT / "vllm/serve_cellgemma.sh")], cwd=str(ROOT),
                                env=server_env, stdout=fh, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        if not wait_healthy(port, proc, timeout):
            print("  vLLM did not become healthy.")
            show_failure(log)
            return False, round(time.monotonic() - start, 1)
        ok, _ = run_logged([venv / "bin/python", ROOT / "scripts/smoke_test.py",
                            "--base-url", f"http://127.0.0.1:{port}/v1"], out / "smoke_test.log",
                           {**env, "CELLGEMMA_API_KEY": key, "NO_PROXY": "127.0.0.1", "no_proxy": "127.0.0.1"})
        return ok, round(time.monotonic() - start, 1)
    finally:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=60)
        except ProcessLookupError:
            pass
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)


def verify(venv, model_dir, out, skip=()):
    """Run GPU checks and first predictions. Returns True when every check that ran passed."""
    print("Checking this machine:")
    if not check(venv, model_dir, need_compiler=not {"vllm", "server"} <= set(skip)):
        raise RuntimeError("This machine does not meet the GPU requirements above.")
    status = probe(venv, "transformers")
    if status is None or status["missing"] or not (has_helpers(model_dir) and has_weights(model_dir)):
        raise RuntimeError("Run setup first (the environment or the model is incomplete).")
    has_vllm = probe(venv, "both")["missing"] == []
    gpus = query_gpus()
    env = gpu_env(venv, model_dir, gpus)
    out.mkdir(parents=True, exist_ok=False)
    report = {"host": platform.node(),
              "started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
              "model_dir": str(model_dir), "model_revision": (model_dir / ".cellgemma_revision").read_text().strip(),
              "gpus": gpus, "cuda_visible_devices": env.get("CUDA_VISIBLE_DEVICES"),
              "versions": status["versions"], "toolkit": str(ROOT / "src"), "checks": []}
    with open(out / "nvidia-smi.txt", "w") as fh:
        subprocess.run(["nvidia-smi"], stdout=fh, stderr=subprocess.STDOUT)
    uv = find_uv()
    if uv:
        with open(out / "packages.txt", "w") as fh:
            subprocess.run([uv, "pip", "freeze", "--python", str(venv / "bin/python")], stdout=fh, stderr=subprocess.STDOUT)

    def record(name, passed, seconds, detail):
        report["checks"].append({"name": name, "passed": passed, "seconds": seconds, "detail": detail})
        print(f"{'PASS' if passed else 'FAIL'}  {name} ({seconds} s): {detail}\n", flush=True)

    print("\n1. PyTorch sees the GPU with BF16")
    result = subprocess.run([str(venv / "bin/python"), "-c", TORCH_PROBE], env=env, capture_output=True, text=True)
    try:
        torch_info = json.loads(result.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        torch_info = {"error": (result.stderr or result.stdout)[-2000:]}
    record("torch", bool(torch_info.get("available") and torch_info.get("bf16")), 0, torch_info)

    predict = [venv / "bin/cellgemma", "predict", "--hf-model", model_dir, "--decoder", "tahoe", "--cell-index", "0",
               *PANOBINOSTAT, "--max-new-tokens", "256", "--seed", "42", "--top", "10"]
    if "transformers" not in skip:
        print("2. Transformers reference path: Panobinostat on control cell 0, one 256-token sample")
        ok, seconds = run_logged([*predict, "--backend", "transformers", "--replicates", "1",
                                  "--out", out / "transformers.json"], out / "transformers.log", env)
        good, detail = prediction_summary(out / "transformers.json")
        record("transformers", ok and good, seconds, detail)
    if has_vllm and "vllm" not in skip:
        print("3. vLLM in-process engine (the SLURM batch path): two 256-token samples")
        ok, seconds = run_logged([*predict, "--backend", "vllm", "--replicates", "2",
                                  "--out", out / "vllm.json"], out / "vllm.log", env)
        good, detail = prediction_summary(out / "vllm.json")
        record("vllm", ok and good, seconds, detail)
    if has_vllm and "server" not in skip:
        print("4. vLLM server and smoke test (prompt must be exactly 4,128 tokens)")
        ok, seconds = serve_and_smoke(venv, out, env)
        record("server", ok, seconds, f"see {out / 'smoke_test.log'}")
    if not has_vllm:
        print("vLLM is not installed in this environment, so its checks were skipped (setup --engine both adds it).")

    passed = all(c["passed"] for c in report["checks"])
    report["passed"] = passed
    (out / "report.json").write_text(json.dumps(report, indent=2, default=str))
    print(f"{'All checks passed' if passed else 'Some checks FAILED'}. Report and logs: {out}")
    return passed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("check", "setup", "verify"))
    parser.add_argument("--venv", type=Path, default=Path(os.environ.get("CELLGEMMA_VENV") or ROOT / ".venv"),
                        help="Python environment (default: $CELLGEMMA_VENV or .venv)")
    parser.add_argument("--model-dir", type=Path,
                        default=Path(os.environ.get("CELLGEMMA_MODEL_DIR") or ROOT / "models/cellgemma-e4b"),
                        help="Model folder (default: $CELLGEMMA_MODEL_DIR or models/cellgemma-e4b)")
    parser.add_argument("--engine", choices=ENGINES, default="both",
                        help="setup: both = Transformers and vLLM (default); transformers = smaller, no vLLM")
    parser.add_argument("--skip", nargs="+", default=[], choices=("transformers", "vllm", "server"),
                        help="verify: checks to skip")
    parser.add_argument("--out", type=Path, help="verify: report folder (default: results/verify-HOST-TIME)")
    parser.add_argument("--yes", action="store_true", help="setup: do not ask before installing or downloading")
    args = parser.parse_args(argv)
    venv, model_dir = args.venv.expanduser().resolve(), args.model_dir.expanduser().resolve()
    if args.action == "check":
        print("Checking this machine:")
        return 0 if check(venv, model_dir, args.engine) else 1
    if platform.system() != "Linux":
        parser.error("setup and verify run on Linux (a cluster login node or GPU node).")
    if args.action == "setup":
        setup(venv, model_dir, args.engine, args.yes)
        return 0
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    base = ROOT / "results" if writable(ROOT / "results") else Path.home() / "cellgemma-results"
    out = (args.out or base / f"verify-{platform.node().split('.')[0]}-{stamp}").expanduser().resolve()
    return 0 if verify(venv, model_dir, out, args.skip) else 1


if __name__ == "__main__":
    if sys.version_info < (3, 9):
        sys.exit("Run ./scripts/linux_gpu.py directly (uv provides Python 3.12), or use Python 3.9 or newer.")
    try:
        sys.exit(main())
    except (KeyboardInterrupt, EOFError):
        sys.exit("\nCancelled.")
    except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        sys.exit(f"linux_gpu: {exc}")
