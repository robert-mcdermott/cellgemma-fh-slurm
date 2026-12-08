# One-time setup

Setup installs a Python environment with vLLM, Transformers and the CellGemma toolkit, and
downloads the model. It runs as your own user on maestro and needs no GPU. Plan on about
half an hour, most of it downloading.

**Lab members:** if someone in your lab has already done this, skip to
[Join your lab's installation](#join-your-labs-installation).

## 1. Log in and get the repository

```bash
ssh maestro                    # the head node for the chorus GPU nodes
git clone https://github.com/robert-mcdermott/cellgemma-fh-slurm.git ~/cellgemma-fh-slurm
cd ~/cellgemma-fh-slurm
```

Keep your own clone in your home folder. It is small, and your notebooks and verification
reports are written into it.

## 2. Choose where the environment and model go

Pick a folder in your lab's storage that every GPU node can read, for example
`/fh/fast/lastname_f/cellgemma`. Tell the scripts with two variables. The simplest way is to
add them to `~/.bashrc`, so every shell and every job you submit has them:

```bash
cat >> ~/.bashrc <<'EOF'
# CellGemma on the cluster (https://github.com/robert-mcdermott/cellgemma-fh-slurm)
export CELLGEMMA_VENV=/fh/fast/lastname_f/cellgemma/envs/cellgemma
export CELLGEMMA_MODEL_DIR=/fh/fast/lastname_f/cellgemma/models/cellgemma-e4b
EOF
source ~/.bashrc
```

Alternatively, edit the two `CHANGE_ME` lines in `slurm/env.sh`. Setup stops with a clear
message while either path still contains `CHANGE_ME`.

## 3. Run setup

```bash
bash slurm/setup.sh
```

It installs `uv` (a Python package manager) into `~/.local/bin` if you do not have it, then
lists what it will do and the space it needs, and asks before starting:

```
CellGemma setup will:
  Python 3.12 environment with Transformers and vLLM 0.34.0, CUDA 13 wheels (create the environment)
      -> /fh/fast/lastname_f/cellgemma/envs/cellgemma
  Download google/cellgemma-e4b@6212145e0131 from Hugging Face (15.6 GB)
      -> /fh/fast/lastname_f/cellgemma/models/cellgemma-e4b
Volume containing /fh/fast/lastname_f: 2400.0 GB free, 31 GB required.
Proceed? [y/N]
```

Type `y`. Setup then:

1. creates a Python 3.12 environment and installs the exact package versions in
   `requirements/linux-cuda13-py312.txt` (vLLM 0.34.0, PyTorch 2.14.0, Transformers 5.22.2 and
   their dependencies);
2. downloads a pinned revision of `google/cellgemma-e4b` from Hugging Face (no account or token
   needed) and records the revision in `.cellgemma_revision`;
3. makes the files you created readable by others who can reach the folder, so your lab can
   share them.

uv's Python and its download cache go next to the environment, not into your home folder.
maestro runs the same operating system as the GPU nodes. Setup also works from rhino, whose
operating system is older: it installs a standalone Python and the package builds the GPU nodes
need, so that difference does not matter.

Running `bash slurm/setup.sh` again is safe: it does only what is missing and says
`Everything is already set up.` when nothing is. If a download is interrupted, run it again and
it resumes.

### Run setup as a batch job instead

If downloads are not allowed on maestro, or you want to log off while it runs, submit
setup as a CPU job. `--yes` approves the steps, because a batch job has no terminal to ask:

```bash
sbatch --partition=campus-new --cpus-per-task=4 --time=03:00:00 --output=setup-%j.out \
  --wrap "bash slurm/setup.sh --yes"
tail -f setup-*.out
```

## 4. Load the environment in each new shell

```bash
cd ~/cellgemma-fh-slurm
source slurm/env.sh && cellgemma_activate
cellgemma info          # lists the 13 decoders: the environment works
```

`cellgemma_activate` puts the environment's Python and the `cellgemma` command on your `PATH`.
Job scripts do this themselves.

Next: [check the GPU node](check-gpu.md).

## Join your lab's installation

One person installs; everyone else reuses the environment and model read-only:

1. Clone the repository into your own home folder (step 1 above).
2. Add the **same** two `export` lines to your `~/.bashrc` (step 2), pointing at the lab's copy.
3. Skip `slurm/setup.sh`. Load the environment (step 4), then run the
   [GPU check](check-gpu.md) once.

Your clone supplies the toolkit's code and scripts; the shared environment supplies only the
installed packages. Keep your runs in your own folder, for example
`/fh/fast/lastname_f/cellgemma/runs/$USER/`.

If you run `slurm/setup.sh` against someone else's environment, it uses it as it is, or says
that its owner must update it. It never changes files that belong to someone else.

## Updating

```bash
cd ~/cellgemma-fh-slurm && git pull
```

When an update changes `requirements/linux-cuda13-py312.txt`, the person who owns the
environment reruns `bash slurm/setup.sh` to install the new versions. Results record the
toolkit version, model revision and package versions in their provenance, so keep older run
folders as they are.

## Alternative: Apptainer

If you prefer to run vLLM from the official container image, and Apptainer is available on the
cluster (load its module first if `apptainer` is not on your `PATH`):

```bash
bash slurm/build_apptainer.sh /fh/fast/lastname_f/cellgemma/vllm-0.34.0.sif
echo 'export CELLGEMMA_SIF=/fh/fast/lastname_f/cellgemma/vllm-0.34.0.sif' >> ~/.bashrc
```

With `CELLGEMMA_SIF` set, the job scripts run CellGemma inside the image with
`apptainer exec --nv --cleanenv --writable-tmpfs`. They bind the model, the repository, the
caches, the run folder and any control profile's folder, and pass settings through
`APPTAINERENV_*` variables. Add other folders with `CELLGEMMA_EXTRA_BINDS` (comma-separated).
You still need the model download from setup, and the Python environment for preprocessing
`.h5ad` files, because the vLLM image lacks `anndata`. Some sites need `--fakeroot` for this
image; ask Scientific Computing if vLLM fails with permission errors.

## Removing everything

Nothing is installed outside these folders:

```bash
rm -rf "$CELLGEMMA_VENV" "$(dirname "$CELLGEMMA_VENV")/python" "$(dirname "$CELLGEMMA_VENV")"/uv-cache-*
rm -rf "$CELLGEMMA_MODEL_DIR" ~/cellgemma-fh-slurm
# optional: uv itself, and the two export lines in ~/.bashrc
rm -f ~/.local/bin/uv ~/.local/bin/uvx
```

Check that no one else in your lab still uses a shared environment or model before removing it.
