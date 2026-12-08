"""Check Linux setup decisions with fake GPUs, environments and downloads (no GPU, CUDA or network)."""

import json
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import linux_gpu as lg

L40S_NODE = """0, NVIDIA L40S, 46068, 8.9, 580.95.05
1, NVIDIA L40S, 46068, 8.9, 580.95.05
"""


def write_files(root, *names):
    root.mkdir(parents=True, exist_ok=True)
    for name in names:
        (root / name).write_text("{}")


def model_files(root):
    write_files(root, "controls_sample.json", "kg_sentences.json", "config.json", "tokenizer.json",
                "tokenizer_config.json", "model.safetensors")
    for name in ("tahoe", "k562"):
        write_files(root / "decoders" / name, "config.json", "mean_delta_global.json", "model.safetensors")
    (root / ".cellgemma_revision").write_text(lg.TESTED_REVISION)


def test_parse_gpus_and_requirements():
    gpus = lg.parse_gpus(L40S_NODE + "garbage line\n2, NVIDIA GeForce RTX 2080 Ti, 11264, 7.5, 580.95.05\n")
    assert [g["name"] for g in gpus] == ["NVIDIA L40S", "NVIDIA L40S", "NVIDIA GeForce RTX 2080 Ti"]
    assert gpus[0]["compute"] == (8, 9) and gpus[0]["memory_mib"] == 46068
    assert lg.gpu_problem(gpus[0]) is None
    assert lg.gpu_problem(gpus[2]) == "needs compute capability 8.0+ for BF16; needs a 24 GB GPU or larger"
    a10 = lg.parse_gpus("0, NVIDIA A10, 23028, 8.6, 580.65.06")[0]
    t4 = lg.parse_gpus("0, Tesla T4, 15360, 7.5, 580.65.06")[0]
    assert lg.gpu_problem(a10) is None and "BF16" in lg.gpu_problem(t4)
    assert lg.driver_ok(gpus) and not lg.driver_ok(lg.parse_gpus("0, NVIDIA L40S, 46068, 8.9, 550.54.15"))
    assert not lg.driver_ok([])


@pytest.fixture
def linux(monkeypatch):
    monkeypatch.setattr(lg.platform, "system", lambda: "Linux")
    monkeypatch.setattr(lg.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(lg.platform, "libc_ver", lambda: ("glibc", "2.35"))
    monkeypatch.setattr(lg, "find_c_compiler", lambda: "/usr/bin/gcc")


def test_check_needs_linux_driver_and_a_usable_gpu(linux, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(lg, "query_gpus", lambda: lg.parse_gpus(L40S_NODE))
    assert lg.check(tmp_path / "venv", tmp_path / "model")
    out = capsys.readouterr().out
    assert "OK  GPU 0: NVIDIA L40S, 45 GiB, compute capability 8.9" in out and "needs 16 GB" in out
    monkeypatch.setattr(lg, "query_gpus", lambda: lg.parse_gpus("0, NVIDIA L40S, 46068, 8.9, 550.54.15"))
    assert not lg.check(tmp_path / "venv", tmp_path / "model")
    assert "R580 or newer is required" in capsys.readouterr().out
    monkeypatch.setattr(lg, "query_gpus", lambda: lg.parse_gpus("0, NVIDIA GeForce GTX 1080 Ti, 11178, 6.1, 580.95.05"))
    assert not lg.check(tmp_path / "venv", tmp_path / "model")
    monkeypatch.setattr(lg, "query_gpus", lambda: [])
    assert not lg.check(tmp_path / "venv", tmp_path / "model")
    assert "setup can still run here" in capsys.readouterr().out  # no nvidia-smi on this machine
    monkeypatch.setattr(lg.platform, "libc_ver", lambda: ("glibc", "2.17"))
    monkeypatch.setattr(lg, "query_gpus", lambda: lg.parse_gpus(L40S_NODE))
    assert not lg.check(tmp_path / "venv", tmp_path / "model")


@pytest.fixture
def setup_env(monkeypatch, tmp_path):
    """Fake uv and downloads. The environment counts as installed after a pip install."""
    monkeypatch.setattr(lg, "ROOT", tmp_path / "repo")
    (tmp_path / "repo/src").mkdir(parents=True)
    monkeypatch.setattr(lg.shutil, "disk_usage", lambda path: SimpleNamespace(free=40 * lg.GB))
    monkeypatch.setattr(lg, "find_uv", lambda: "/usr/bin/uv")
    venv, model = tmp_path / "envs/cellgemma", tmp_path / "models/cellgemma-e4b"
    calls, installed = [], {}

    def fake_probe(path, engine):
        if not (path / "pyvenv.cfg").exists():
            return None
        have = installed.get("modules", [])
        return {"missing": [m for m in lg.MODULES[engine] if m not in have],
                "toolkit": str(tmp_path / "repo/src/cellgemma_kit/__init__.py") if have else None,
                "versions": {"vllm": lg.VLLM_VERSION if "vllm" in have else None}}

    def fake_run(cmd, **env):
        cmd = [str(c) for c in cmd]
        calls.append((cmd, env))
        if cmd[1] == "venv":
            write_files(Path(cmd[-1]), "pyvenv.cfg")
        elif cmd[1:3] == ["pip", "install"]:
            installed["modules"] = lg.MODULES["both" if any(c.startswith("vllm==") for c in cmd) else "transformers"]
        elif cmd[1].endswith("download_model.py"):
            model_files(Path(cmd[cmd.index("--local-dir") + 1]))

    monkeypatch.setattr(lg, "probe", fake_probe)
    monkeypatch.setattr(lg, "run", fake_run)
    return venv, model, calls


def test_setup_installs_pinned_engines_and_downloads_once(setup_env, monkeypatch, tmp_path):
    venv, model, calls = setup_env
    monkeypatch.setattr(lg.sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda _: "y")
    assert lg.setup(venv, model)
    venv_cmd, pip_cmd, download = (c for c, _ in calls)
    assert venv_cmd[1:4] == ["venv", "--python", "3.12"]
    assert pip_cmd[pip_cmd.index("-c") + 1] == str(lg.CONSTRAINTS)
    assert f"{tmp_path / 'repo'}[hf,notebook,preprocess]" in pip_cmd and f"vllm=={lg.VLLM_VERSION}" in pip_cmd
    assert calls[2][1] == {"HF_HUB_OFFLINE": "0", "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1"}
    assert not (model / ".cellgemma_setup").exists()
    monkeypatch.setattr(lg.sys.stdin, "isatty", lambda: False)
    assert lg.setup(venv, model) is False and len(calls) == 3


def test_transformers_engine_skips_vllm(setup_env):
    venv, model, calls = setup_env
    lg.setup(venv, model, engine="transformers", yes=True)
    assert not any(c.startswith("vllm") for c in calls[1][0])


def test_install_is_portable_across_node_operating_systems(setup_env, monkeypatch):
    """Standalone Python and manylinux_2_28 wheels, so a login node with an older OS can install for GPU nodes."""
    venv, model, calls = setup_env
    monkeypatch.setattr(lg.platform, "machine", lambda: "x86_64")
    lg.setup(venv, model, yes=True)
    (venv_cmd, venv_env), (pip_cmd, _) = calls[0], calls[1]
    assert venv_env == {"UV_PYTHON_PREFERENCE": "only-managed"}
    assert pip_cmd[pip_cmd.index("--python-platform") + 1] == "x86_64-manylinux_2_28"
    monkeypatch.setattr(lg.platform, "machine", lambda: "ppc64le")
    assert lg.target_platform() is None


@pytest.fixture
def read_only():
    """chmod folders read-only for this (non-root) user, restoring them afterwards."""
    locked = []

    def lock(path):
        path.chmod(0o555)
        locked.append(path)
    yield lock
    for path in locked:
        path.chmod(0o755)


def test_shared_environment_and_model_are_used_read_only(setup_env, monkeypatch, tmp_path, read_only, capsys):
    venv, model, calls = setup_env
    lg.setup(venv, model, yes=True)  # the owner's setup
    calls.clear()
    other = {"missing": [], "toolkit": "/home/owner/cellgemma-fh-slurm/src/cellgemma_kit/__init__.py",
             "versions": {"vllm": lg.VLLM_VERSION}}
    monkeypatch.setattr(lg, "probe", lambda path, engine: other)
    for path in (venv, model, tmp_path / "repo"):
        read_only(path)
    assert lg.setup(venv, model) is False and not calls
    out = capsys.readouterr().out
    assert "Using the shared environment" in out
    monkeypatch.setattr(lg, "probe", lambda path, engine: {**other, "missing": ["vllm"]})
    with pytest.raises(RuntimeError, match="you cannot write to it. Ask its owner"):
        lg.setup(venv, model, yes=True)
    monkeypatch.setattr(lg, "probe", lambda path, engine: other)
    (model / "model.safetensors").chmod(0o644)
    model.chmod(0o755)
    (model / "model.safetensors").unlink()
    model.chmod(0o555)
    with pytest.raises(RuntimeError, match="model .* is incomplete and you cannot write there"):
        lg.setup(venv, model, yes=True)
    assert not calls


@pytest.mark.parametrize("interactive", [True, False])
def test_setup_needs_consent_and_space(setup_env, monkeypatch, interactive):
    venv, model, calls = setup_env
    monkeypatch.setattr(lg.sys.stdin, "isatty", lambda: interactive)
    monkeypatch.setattr("builtins.input", lambda _: "")
    with pytest.raises(RuntimeError, match="declined" if interactive else "terminal"):
        lg.setup(venv, model)
    monkeypatch.setattr(lg.shutil, "disk_usage", lambda path: SimpleNamespace(free=30 * lg.GB))
    with pytest.raises(RuntimeError, match="disk space"):
        lg.setup(venv, model, yes=True)
    assert not calls and not model.exists()


def test_setup_refuses_foreign_folders_and_revisions(setup_env):
    venv, model, calls = setup_env
    write_files(model, "README.md")
    with pytest.raises(RuntimeError, match="unrecognized files"):
        lg.setup(venv, model, yes=True)
    (model / ".cellgemma_revision").write_text("another-revision")
    with pytest.raises(RuntimeError, match="Different checkpoint revision"):
        lg.setup(venv, model, yes=True)
    write_files(venv, "notes.txt")
    with pytest.raises(RuntimeError, match="same|separate"):
        lg.setup(venv, venv / "model", yes=True)
    assert not calls


def test_reinstall_when_toolkit_or_vllm_differs(tmp_path, monkeypatch):
    monkeypatch.setattr(lg, "ROOT", tmp_path)
    ready = {"missing": [], "toolkit": str(tmp_path / "src/cellgemma_kit/__init__.py"),
             "versions": {"vllm": lg.VLLM_VERSION}}
    assert lg.needs_install(ready, "both") == []
    assert "point cellgemma_kit at this checkout" in lg.needs_install({**ready, "toolkit": "/elsewhere/x.py"}, "both")[0]
    assert lg.needs_install({**ready, "versions": {"vllm": "0.30.0"}}, "both") == [f"vllm 0.30.0 -> {lg.VLLM_VERSION}"]
    assert lg.needs_install(None, "both") == ["create the environment"]


def test_gpu_env_picks_a_usable_gpu_unless_slurm_did(tmp_path, monkeypatch):
    gpus = lg.parse_gpus("0, NVIDIA GeForce RTX 2080 Ti, 11264, 7.5, 580.95.05\n1, NVIDIA L40S, 46068, 8.9, 580.95.05")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    env = lg.gpu_env(tmp_path / "venv", tmp_path / "model", gpus)
    assert env["CUDA_VISIBLE_DEVICES"] == "1" and env["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
    assert env["PATH"].startswith(str(tmp_path / "venv/bin")) and env["HF_HUB_OFFLINE"] == "1"
    assert env["PYTHONPATH"].split(lg.os.pathsep)[0] == str(lg.ROOT / "src") and env["VLLM_NO_USAGE_STATS"] == "1"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")
    assert lg.gpu_env(tmp_path / "venv", tmp_path / "model", gpus)["CUDA_VISIBLE_DEVICES"] == "3"


def test_prediction_summary(tmp_path):
    path = tmp_path / "result.json"
    path.write_text(json.dumps({"replicates": [
        {"up": ["H1-0", "GENE1"], "down": ["MDM2"], "finish_reason": "length"},
        {"up": ["GENE2"], "down": [], "finish_reason": "stop"}]}))
    passed, detail = lg.prediction_summary(path)
    assert passed and "genes called [3, 1]" in detail and "['H1-0', 'MDM2']" in detail
    path.write_text(json.dumps({"replicates": [{"up": [], "down": [], "finish_reason": "length"}]}))
    assert not lg.prediction_summary(path)[0]
    assert lg.prediction_summary(tmp_path / "missing.json") == (False, "no readable result")


def test_verify_runs_each_check_and_writes_a_report(tmp_path, monkeypatch):
    venv, model, out = tmp_path / "venv", tmp_path / "model", tmp_path / "out"
    model_files(model)
    monkeypatch.setattr(lg, "check", lambda *a, **k: True)
    monkeypatch.setattr(lg, "query_gpus", lambda: lg.parse_gpus(L40S_NODE))
    # A shared environment installed from another member's checkout still verifies.
    monkeypatch.setattr(lg, "probe", lambda path, engine: {"missing": [], "toolkit": "/home/owner/src/x.py",
                                                           "versions": {"vllm": lg.VLLM_VERSION}})
    monkeypatch.setattr(lg, "find_uv", lambda: None)
    torch_json = json.dumps({"torch": "2.14.0", "cuda": "13.0", "available": True, "device": "NVIDIA L40S", "bf16": True})
    monkeypatch.setattr(lg.subprocess, "run", lambda cmd, **kw: SimpleNamespace(returncode=0, stdout=torch_json, stderr=""))
    ran = []

    def fake_logged(cmd, log, env):
        ran.append([str(c) for c in cmd])
        result = Path(ran[-1][ran[-1].index("--out") + 1])
        result.write_text(json.dumps({"replicates": [{"up": ["H1-0"], "down": ["MDM2"], "finish_reason": "length"}]}))
        return True, 1.0

    monkeypatch.setattr(lg, "run_logged", fake_logged)
    monkeypatch.setattr(lg, "serve_and_smoke", lambda venv, out, env: (True, 2.0))
    assert lg.verify(venv, model, out)
    report = json.loads((out / "report.json").read_text())
    assert [c["name"] for c in report["checks"]] == ["torch", "transformers", "vllm", "server"]
    assert report["passed"] and report["model_revision"] == lg.TESTED_REVISION
    assert ran[0][ran[0].index("--backend") + 1] == "transformers" and ran[1][ran[1].index("--backend") + 1] == "vllm"
    assert lg.verify(venv, model, tmp_path / "out2", skip=("vllm", "server"))
    assert [c["name"] for c in json.loads((tmp_path / "out2/report.json").read_text())["checks"]] == ["torch", "transformers"]


def test_server_check_starts_and_stops_the_server(tmp_path, monkeypatch):
    """A stand-in serve script answers /health; the smoke test must get the key; the server must stop."""
    repo = tmp_path / "repo"
    (repo / "vllm").mkdir(parents=True)
    (repo / "scripts").mkdir()
    (repo / "vllm/serve_cellgemma.sh").write_text(textwrap.dedent(f"""\
        exec {sys.executable} -c '
        import http.server, os
        class H(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200); self.end_headers()
            def log_message(self, *a):
                pass
        open(os.path.join(os.environ["OUT"], "server.pid"), "w").write(str(os.getpid()))
        http.server.HTTPServer(("127.0.0.1", int(os.environ["VLLM_PORT"])), H).serve_forever()'
        """))
    (repo / "scripts/smoke_test.py").write_text(
        "import os, sys\nsys.exit(0 if len(os.environ.get('CELLGEMMA_API_KEY', '')) == 48 else 1)\n")
    venv = tmp_path / "venv"
    (venv / "bin").mkdir(parents=True)
    (venv / "bin/python").symlink_to(sys.executable)
    monkeypatch.setattr(lg, "ROOT", repo)
    monkeypatch.setattr(lg.time, "sleep", lambda s: subprocess.run(["sleep", "0.2"]))
    out = tmp_path / "out"
    out.mkdir()
    ok, _ = lg.serve_and_smoke(venv, out, {"PATH": "/usr/bin:/bin", "OUT": str(out)}, timeout=30)
    assert ok
    pid = int((out / "server.pid").read_text())
    with pytest.raises(ProcessLookupError):
        import os
        os.kill(pid, 0)


def test_maestro_head_node_and_busy_gpus(linux, tmp_path, monkeypatch, capsys):
    """maestro's nvidia-smi (December 2026): driver 595.91.07, CUDA 13.2, two L40S GPUs."""
    maestro = lg.parse_gpus("0, NVIDIA L40S, 46068, 0, 8.9, 595.91.07\n1, NVIDIA L40S, 46068, 0, 8.9, 595.91.07\n")
    monkeypatch.setattr(lg, "query_gpus", lambda: maestro)
    assert lg.check(tmp_path / "venv", tmp_path / "model")
    out = capsys.readouterr().out
    assert "OK  NVIDIA driver 595.91.07" in out and "0.0 GiB in use" in out
    busy = lg.parse_gpus("0, NVIDIA L40S, 46068, 41000, 8.9, 595.91.07\n1, NVIDIA L40S, 46068, 0, 8.9, 595.91.07")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert lg.gpu_env(tmp_path / "venv", tmp_path / "model", busy)["CUDA_VISIBLE_DEVICES"] == "1"
    assert lg.gpu_env(tmp_path / "venv", tmp_path / "model", maestro)["CUDA_VISIBLE_DEVICES"] == "0"
    mig = lg.parse_gpus("0, NVIDIA L40S, 46068, [N/A], 8.9, 595.91.07")
    assert mig[0]["memory_used_mib"] == 0 and lg.gpu_problem(mig[0]) is None


def test_vllm_needs_a_c_compiler(linux, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(lg, "query_gpus", lambda: lg.parse_gpus("0, NVIDIA L40S, 46068, 0, 8.9, 595.91.07"))
    monkeypatch.setattr(lg, "find_c_compiler", lambda: None)
    assert not lg.check(tmp_path / "venv", tmp_path / "model")
    assert "NO  C compiler for vLLM's GPU kernels: none found" in capsys.readouterr().out
    assert lg.check(tmp_path / "venv", tmp_path / "model", need_compiler=False)  # Transformers only
    monkeypatch.undo()  # the real lookup: CC wins over gcc and clang on PATH
    monkeypatch.setenv("CC", "/opt/gcc/bin/gcc")
    assert lg.find_c_compiler() == "/opt/gcc/bin/gcc"


def test_failure_report_shows_the_root_cause(tmp_path, capsys):
    """vLLM's last lines only say the engine failed; the cause is earlier in the log."""
    log = tmp_path / "vllm.log"
    log.write_text("\n".join([
        "INFO 12-07 22:55:01 [core.py:94] Initializing a V1 LLM engine",
        "(EngineCore pid=4242) ERROR 12-07 22:56:10 [core.py:1033] EngineCore failed to start.",
        "(EngineCore pid=4242) ERROR Traceback (most recent call last):",
        "(EngineCore pid=4242) ERROR torch._inductor.exc.InductorError: RuntimeError: Failed to find C compiler. "
        "Please specify via CC environment variable or set triton.knobs.build.impl.",
        "Traceback (most recent call last):",
        *[f'  File "x.py", line {i}, in f' for i in range(20)],
        "RuntimeError: Engine core initialization failed. See root cause above. Failed core proc(s): {}",
    ]))
    errors = lg.log_errors(log)
    assert "Failed to find C compiler" in errors[0] and errors[-1].startswith("RuntimeError: Engine core")
    lg.show_failure(log)
    out = capsys.readouterr().out
    assert out.index("Failed to find C compiler") < out.index("last lines of the log")


def test_failure_report_finds_the_nvcc_error_from_harmony(tmp_path):
    """Lines from the first cluster run: FlashInfer's JIT sampler failed to compile."""
    prefix = "(EngineCore pid=1986756) ERROR 12-07 22:59:29 [core.py:1757] "
    log = tmp_path / "vllm.log"
    log.write_text("\n".join([
        "2026-12-07 22:59:19,394 - INFO - core.py:635 - flashinfer.jit: Building JIT module sampling",
        prefix + "EngineCore failed to start.",
        prefix + "subprocess.CalledProcessError: Command '['ninja', '-v', '-C', '/home/u/.cache/flashinfer/"
                 "0.7.3/89/cached_ops/sampling']' returned non-zero exit status 1.",
        prefix + "RuntimeError: Ninja build failed. Ninja output:",
        prefix + "/env/lib/python3.12/site-packages/flashinfer/data/cccl/libcudacxx/include/cuda/std/__cccl/"
                 'cuda_toolkit.h:41:8: error: #error "CUDA compiler and CUDA toolkit headers are incompatible, '
                 'please check your include paths"',
        "RuntimeError: Ninja build failed. Ninja output:",
        "RuntimeError: Engine core initialization failed. See root cause above. Failed core proc(s): {}",
    ]))
    errors = lg.log_errors(log)
    assert errors[0].startswith("subprocess.CalledProcessError")          # vLLM's prefix is removed
    assert any("headers are incompatible" in e for e in errors)
    assert errors.count("RuntimeError: Ninja build failed. Ninja output:") == 1   # duplicates collapse
