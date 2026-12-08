"""SLURM batch workflow: screen checks and status, and the submit, merge and resume scripts.

The script tests run the real bash scripts and the cellgemma CLI with the mock backend under
a fake ``sbatch`` that runs each job at submission. They need the model helper files
(CELLGEMMA_MODEL_DIR) but no GPU and no SLURM installation.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from cellgemma_kit import cli
from cellgemma_kit.hub import AssetStore
from cellgemma_kit.screen import screen_status, shard_csv

ROOT = Path(__file__).resolve().parents[1]
SUBMIT = ROOT / "slurm/submit_screen.sh"
ANALYZE = ROOT / "scripts/analyze_screen.py"

FAKE_SBATCH = r"""#!/bin/bash
# Fake sbatch: runs the job script at submission, array tasks one after another.
set -u
state="$FAKE_SLURM_DIR"
n=$(( $(cat "$state/next" 2>/dev/null || echo 100) + 1 )); echo "$n" > "$state/next"
echo "$*" >> "$state/sbatch.log"
array="" output="slurm-%j.out"
args=()
while [ $# -gt 0 ]; do
  case "$1" in
    --array=*) array="${1#--array=}" ;;
    --output=*) output="${1#--output=}" ;;
    --export=*) e="${1#--export=}"; e="${e#ALL}"; e="${e#,}"; if [ -n "$e" ]; then export "$e"; fi ;;
    --*) ;;
    *) args+=("$1") ;;
  esac
  shift
done
script="${args[0]}"
export SLURM_SUBMIT_DIR="$PWD" SLURM_JOB_ID="$n"
run() {
  local out="${output//%A/$n}"; out="${out//%a/$1}"; out="${out//%j/$n}"
  if [ -n "$1" ]; then export SLURM_ARRAY_TASK_ID="$1"; else unset SLURM_ARRAY_TASK_ID; fi
  bash "$script" "${args[@]:1}" > "$out" 2>&1 || echo "$n ${1:-job} failed" >> "$state/failed"
}
if [ -n "$array" ]; then
  for part in ${array//,/ }; do
    for ((i = ${part%-*}; i <= ${part#*-}; i++)); do
      case ",${FAKE_SKIP_TASKS:-}," in *",$i,"*) continue ;; esac
      run "$i"
    done
  done
else
  run ""
fi
echo "$n"
"""
FAKE_SQUEUE = """#!/bin/bash
cat "$FAKE_SLURM_DIR/active" 2>/dev/null || true
"""


# --------------------------------------------------------------- unit tests
def test_screen_status_reports_each_task(tmp_path):
    csv = tmp_path / "screen.csv"
    csv.write_text("id,type,genes\n" + "".join(f"kd{i},knockdown,GENE00{i}\n" for i in range(5)))
    shard_csv(csv, 2, tmp_path / "run/shards")  # 3 rows and 2 rows
    with pytest.raises(ValueError, match="No shards"):
        screen_status(tmp_path)
    (tmp_path / "run/out_000").mkdir(parents=True)
    (tmp_path / "run/out_000/rows.jsonl").write_text('{"id": "kd0"}\n{"id": "kd2"}\n{"id": "kd4"}\n')
    (tmp_path / "run/out_001").mkdir()
    (tmp_path / "run/out_001/rows.jsonl").write_text('{"id": "kd1"}\n')
    status = screen_status(tmp_path / "run")
    assert [t["state"] for t in status["tasks"]] == ["done", "partial"]
    assert status["incomplete"] == [1] and not status["complete"] and (status["done"], status["expected"]) == (4, 5)
    (tmp_path / "run/out_001/rows.jsonl").write_text('{"id": "kd1"}\n{"id": "kd3"}\n')
    assert screen_status(tmp_path / "run")["complete"]


def test_screen_check_validates_without_a_model(store, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(AssetStore, "from_env", classmethod(lambda cls: store))
    csv = tmp_path / "kd.csv"
    csv.write_text("id,type,genes\nkd1,knockdown,GENE001\nkd2,knockdown,GENE002+GENE003\n")
    base = ["screen", "--check", "--perturbations", str(csv), "--replicates", "2", "--max-new-tokens", "64"]
    with pytest.raises(SystemExit, match="expects drug perturbations, but the CSV has 2 knockdown"):
        cli.main(base)
    cli.main([*base, "--allow-decoder-mismatch", "--readout", "gene005"])
    assert "Screen check passed: 2 perturbations" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="Readout genes not in the tahoe gene list"):
        cli.main([*base, "--allow-decoder-mismatch", "--readout", "NOTAGENE"])
    csv.write_text("id,type,genes\nkd1,knockdown,GENE001\nkd1,knockdown,GENE002\n")
    with pytest.raises(SystemExit, match="Duplicate perturbation ids"):
        cli.main([*base, "--allow-decoder-mismatch"])
    csv.write_text("id,type,genes\nkd1,knockdown,GENE001\nkd2,knockdown,NOTAGENE\n")
    with pytest.raises(SystemExit, match="line 3 \\(id kd2\\)"):
        cli.main([*base, "--allow-decoder-mismatch"])
    with pytest.raises(SystemExit, match="--out is required"):
        cli.main(["screen", "--perturbations", str(csv), "--backend", "mock"])


# ------------------------------------------------------------- script tests
@pytest.fixture
def slurm(tmp_path):
    model_dir = os.environ.get("CELLGEMMA_MODEL_DIR")
    if not model_dir:
        pytest.skip("set CELLGEMMA_MODEL_DIR to the model helper files")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, text in (("sbatch", FAKE_SBATCH), ("squeue", FAKE_SQUEUE)):
        (bin_dir / name).write_text(text)
        (bin_dir / name).chmod(0o755)
    env = {**os.environ, "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}", "FAKE_SLURM_DIR": str(tmp_path),
           "CELLGEMMA_VENV": str(Path(sys.executable).parents[1]), "CELLGEMMA_SIF": "",
           "CELLGEMMA_MODEL_DIR": str(Path(model_dir).resolve()), "TMPDIR": str(tmp_path),
           "USER": os.environ.get("USER", "tester")}
    env.pop("CELLGEMMA_REPO", None)

    def submit(*args, **extra):
        return subprocess.run(["bash", str(SUBMIT), *map(str, args)], cwd=tmp_path, env={**env, **extra},
                              capture_output=True, text=True)
    return tmp_path, submit


def rows(path):
    return [line for line in Path(path).read_text().splitlines() if line.strip()]


def test_submit_runs_shards_then_merges(slurm):
    tmp, submit = slurm
    run = tmp / "runs/drugs"
    result = submit("--csv", ROOT / "examples/screens/drug_screen_example.csv", "--out", run, "--shards", 3,
                    "--replicates", 2, "--max-new-tokens", 64, "--readout", "CD274 B2M", "--backend", "mock",
                    SBATCH_ARGS="--account=lab --mail-type=END")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Screen check passed: 14 perturbations" in result.stdout
    assert not (tmp / "failed").exists(), (tmp / "failed").read_text()
    log = (tmp / "sbatch.log").read_text().splitlines()
    assert "--array=0-2" in log[0] and "--account=lab" in log[0] and "screen_task.sbatch" in log[0]
    assert "--dependency=afterany:101" in log[1] and "merge_screen.sbatch" in log[1]
    summary = rows(run / "merged/summary.csv")
    assert len(summary) == 15 and summary[0].startswith("id,") and "CD274_z" in summary[0]
    seeds = [json.loads((run / f"out_{i:03d}/provenance.json").read_text())["sampling"]["seed"] for i in range(3)]
    assert seeds == [1000, 1001, 1002]
    assert "BACKEND=mock" in (run / "run.env").read_text()
    assert "array=101 tasks=0-2 merge=102" in (run / "jobs.log").read_text()
    again = submit("--resume", run)
    assert again.returncode == 0 and "done and merged" in again.stdout
    assert len((tmp / "sbatch.log").read_text().splitlines()) == 2
    taken = submit("--csv", ROOT / "examples/screens/drug_screen_example.csv", "--out", run, "--backend", "mock")
    assert taken.returncode and "already exists" in taken.stderr


def test_resume_reruns_only_unfinished_tasks(slurm):
    tmp, submit = slurm
    run = tmp / "runs/kd"
    first = submit("--csv", ROOT / "examples/screens/k562_knockdown_example.csv", "--out", run, "--shards", 4,
                   "--decoder", "k562", "--replicates", 1, "--max-new-tokens", 32, "--readout", "GYPB",
                   "--backend", "mock", FAKE_SKIP_TASKS="1,3")
    assert first.returncode == 0, first.stdout + first.stderr
    assert not (run / "merged").exists() and "102 job failed" in (tmp / "failed").read_text()
    merge_log = next((run / "logs").glob("merge-*.out")).read_text()
    assert "Not merging" in merge_log and "submit_screen.sh --resume" in merge_log
    (tmp / "active").write_text("101\n")
    busy = submit("--resume", run)
    assert busy.returncode and "still queued or running" in busy.stderr
    (tmp / "active").unlink()
    resumed = submit("--resume", run)
    assert resumed.returncode == 0, resumed.stdout + resumed.stderr
    assert "Resubmitting unfinished task(s) 1,3" in resumed.stdout
    assert "--array=1,3" in (tmp / "sbatch.log").read_text().splitlines()[2]
    assert len(rows(run / "merged/summary.csv")) == 23


def test_dry_run_prepares_without_submitting_and_bad_csv_stops_early(slurm):
    tmp, submit = slurm
    run = tmp / "runs/dry"
    dry = submit("--csv", ROOT / "examples/screens/dose_response_example.csv", "--out", run, "--shards", 2,
                 "--backend", "mock", "--replicates", 1, "--max-new-tokens", 32, "--dry-run")
    assert dry.returncode == 0, dry.stdout + dry.stderr
    assert "screen_task.sbatch" in dry.stderr and not (tmp / "sbatch.log").exists()
    assert sorted(p.name for p in (run / "shards").iterdir()) == ["shard_000.csv", "shard_001.csv"]
    later = submit("--resume", run)
    assert later.returncode == 0 and "--array=0,1" in (tmp / "sbatch.log").read_text()
    assert (run / "merged/summary.csv").exists()
    wrong = submit("--csv", ROOT / "examples/screens/k562_knockdown_example.csv", "--out", tmp / "runs/wrong",
                   "--backend", "mock")
    assert wrong.returncode and "expects drug perturbations" in wrong.stderr
    assert not (tmp / "runs/wrong").exists()


def test_shared_environment_runs_each_users_checkout(tmp_path):
    """A lab member's own checkout supplies cellgemma_kit even through someone else's environment."""
    checkout = tmp_path / "member/cellgemma-fh-slurm"
    (checkout / "slurm").mkdir(parents=True)
    (checkout / "slurm/env.sh").write_text((ROOT / "slurm/env.sh").read_text())
    (checkout / "src/cellgemma_kit").mkdir(parents=True)
    (checkout / "src/cellgemma_kit/__init__.py").write_text("")
    script = (f"set -euo pipefail; source {checkout}/slurm/env.sh; cellgemma_activate; "
              "python -c 'import cellgemma_kit; print(cellgemma_kit.__file__)'; "
              'echo "stats=$VLLM_NO_USAGE_STATS"')
    env = {k: v for k, v in os.environ.items() if not k.startswith(("CELLGEMMA_", "PYTHONPATH"))}
    env.update(CELLGEMMA_VENV=str(Path(sys.executable).parents[1]), TMPDIR=str(tmp_path))
    out = subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True, check=True).stdout
    assert out.splitlines() == [str(checkout / "src/cellgemma_kit/__init__.py"), "stats=1"]


def test_setup_refuses_placeholder_paths(tmp_path):
    env = {k: v for k, v in os.environ.items() if not k.startswith("CELLGEMMA_")}
    result = subprocess.run(["bash", str(ROOT / "slurm/setup.sh"), "--yes"], env=env,
                            capture_output=True, text=True, cwd=tmp_path)
    assert result.returncode == 1 and "Set CELLGEMMA_VENV to a folder you can write" in result.stderr


def test_screen_status_lists_the_runs_queued_jobs(tmp_path, monkeypatch, capsys):
    csv = tmp_path / "screen.csv"
    csv.write_text("id,type,genes\n" + "".join(f"kd{i},knockdown,GENE00{i}\n" for i in range(4)))
    run = tmp_path / "run"
    shard_csv(csv, 2, run / "shards")
    (run / "jobs.log").write_text("2026-12-07 23:40:00 array=13736216 tasks=0-1 merge=13736217\n")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "squeue").write_text('#!/bin/bash\ncat "$FAKE_SQUEUE_OUT"\n')
    (bin_dir / "squeue").chmod(0o755)
    queue = tmp_path / "queue.txt"
    queue.write_text("13736217|13736217|PENDING|(Dependency)\n13736216|13736216_1|RUNNING|harmony07\n"
                     "99999|99999|RUNNING|harmony01\n")                       # someone else's run
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_SQUEUE_OUT", str(queue))
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    cli.main(["screen-status", str(run)])
    out = capsys.readouterr().out
    assert "13736216_1      RUNNING     harmony07" in out and "(Dependency)" in out and "99999" not in out
    assert "Tasks are still queued or running" in out and "--resume" not in out
    monkeypatch.setenv("SLURM_JOB_ID", "13736217")                    # the merge job checking itself
    queue.write_text("13736217|13736217|RUNNING|node1\n")
    cli.main(["screen-status", str(run)])
    out = capsys.readouterr().out
    assert "no job of this run is in the queue" in out and "--resume" in out


def test_analyze_screen_explains_missing_results(tmp_path):
    run = tmp_path / "run"
    (run / "shards").mkdir(parents=True)
    script = ROOT / "scripts/analyze_screen.py"
    result = subprocess.run([sys.executable, str(script), str(run / "merged")], capture_output=True, text=True)
    assert result.returncode and "No merged results yet" in result.stderr and "screen-status" in result.stderr
    (run / "merged").mkdir()
    (run / "merged" / "summary.csv").write_text(
        "id,label,kind,backend,n_replicates,mean_genes_called,frac_truncated,G_frac_up,G_z,G_mean_lfc,"
        "G_frac_down,G_baseline_only\nkd1,kd: A,knockdown,mock,2,32,0.0,0.5,1.2,0.1,0.0,False\n")
    ok = subprocess.run([sys.executable, str(script), str(run)], capture_output=True, text=True)  # the run folder works too
    assert ok.returncode == 0, ok.stderr
    assert "1 perturbation," in ok.stdout and "G: called in 1 of 1 perturbation" in ok.stdout


def _summary(path, rows):
    """A merged summary.csv with one readout, G: rows of (id, frac_up, residual, lfc, z, baseline_only)."""
    head = ("id,label,kind,backend,n_replicates,mean_genes_called,frac_truncated,"
            "G_frac_up,G_frac_down,G_mean_residual,G_mean_lfc,G_z,G_baseline_only")
    lines = [f"{i},{i},drug,vllm-offline,10,512,0.89,{up},0.0,{res},{lfc},{'' if z is None else z},{b}"
             for i, up, res, lfc, z, b in rows]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join([head, *lines]) + "\n")


def test_analyze_screen_ranks_by_residual_when_most_rows_are_baseline_only(tmp_path):
    """The first cluster screen: B2M called in 4 of 14 drugs, all with negative z-scores."""
    rows = [("trametinib", 0.4, 0.005953, 0.063629, -1.44, False), ("decitabine", 0.9, -0.002607, 0.055069, -0.46, False),
            ("erlotinib", 1.0, -0.015709, 0.041967, -2.10, False)]
    rows += [(f"drug{i}", 0.0, 0.0, 0.057676, None, True) for i in range(10)]
    _summary(tmp_path / "merged" / "summary.csv", rows)
    out = subprocess.run([sys.executable, str(ANALYZE), str(tmp_path)], capture_output=True, text=True, check=True).stdout
    assert "G: called in 3 of 13 perturbations; never called in 10" in out and "0.0577" in out
    assert "Ranked by mean residual, not z-score" in out
    assert out.index("trametinib") < out.index("decitabine") < out.index("erlotinib")
    rows = [(f"drug{i}", 1.0, 0.01 * i, 0.06, z, False) for i, z in enumerate([0.5, -1.0, 1.5, -0.2])]
    _summary(tmp_path / "all" / "summary.csv", rows)
    out = subprocess.run([sys.executable, str(ANALYZE), str(tmp_path / "all")], capture_output=True, text=True,
                         check=True).stdout
    assert "Ranked by z-score" in out and out.index("drug2") < out.index("drug0") < out.index("drug3")
    _summary(tmp_path / "none" / "summary.csv", [(f"drug{i}", 0.0, 0.0, 0.011, None, True) for i in range(3)])
    out = subprocess.run([sys.executable, str(ANALYZE), str(tmp_path / "none")], capture_output=True, text=True,
                         check=True).stdout
    assert "never wrote G in its gene lists" in out and "--max-new-tokens 8192" in out
