# Running on Compute Canada (Alliance) from scratch

Step by step: from logging in for the first time to training experiments with Slurm.
Do the one-time steps (1–5) once per cluster. Each cluster has its own files, so
starting on a second cluster means doing them again there.

## How the cluster works (30-second version)

- **Login node**: where you land when you SSH in. It has internet. Use it to download, edit and submit jobs.
  Don't train here.
- **Compute nodes**: where the GPUs are. You don't log into them; you submit a **job** and Slurm runs it
  when a GPU is free. They have **no internet**, so everything (model, tokenizer, dataset) must be downloaded
  beforehand.
- **Storage**:
  - `~` (home): small. Code and the Python environment go here.
  - `$SCRATCH`: big and fast. The Hugging Face cache and tokenized data go here.
    Files unused for ~60 days get deleted.
  - `/project/...`: shared and backed up. Copy final results here.

## One-time setup

### 1. Log in with SSH

```bash
ssh <username>@<cluster>.alliancecan.ca     # e.g. fir, nibi, rorqual, narval
```

Use a normal SSH terminal for the setup steps, **not** the JupyterHub terminal. pip run from the
JupyterHub terminal installs packages outside the environment.

### 2. Get the code

```bash
git clone git@github.com:KetuLabs/ECE1553Project.git ~/ece1553-moe
cd ~/ece1553-moe
git checkout sagar
```

(Cloning with `git@` needs an SSH key added to GitHub. Otherwise use the `https://` URL.)

### 3. Tell Slurm which account to charge

Find your account name (looks like `def-<professor>`):

```bash
sshare -U
```

Save it so every job uses it automatically:

```bash
echo 'export SBATCH_ACCOUNT=def-<professor>' >> ~/.bashrc
echo 'export SALLOC_ACCOUNT=def-<professor>' >> ~/.bashrc
source ~/.bashrc
```

### 4. Create the Python environment and download everything

```bash
cd ~/ece1553-moe
bash setup.sh --download
```

This does the following:
- Loads the cluster modules (Python 3.11, and arrow, which provides pyarrow).
- Creates the environment at `~/envs/moe` and installs `requirements-cluster.txt`.
- Registers a Jupyter kernel called **Python (moe)**.
- Downloads the model, tokenizer and TinyStories into `$SCRATCH/hf`. Jobs read them from there, offline.

To check that the download worked:

```bash
ls $SCRATCH/hf/hub
# should list: models--EleutherAI--gpt-neo-125M, models--roneneldan--TinyStories-1M, datasets--roneneldan--TinyStories
```

If the environment is ever broken, rebuild it with `bash setup.sh --recreate --download`.

### 5. Tokenize the dataset (once)

This turns the 2.1M stories into token ids and saves them to `$SCRATCH/tinystories_tok_256`, so
training never has to do it again. It needs many CPUs and no GPU, so it runs as its own job:

```bash
mkdir -p logs                 # Slurm writes job output here; the folder must exist first
sbatch slurm/tokenize.sh
```

Wait for it to finish (see "Checking on jobs" below) before training.

## Training

### How the pieces fit

```
configs/*.json   →  run.py  →  runs/<run_name>/   (config.json, metrics.csv, checkpoints/, results.json)
     ↑                ↑
 what to train     slurm/*.sh: asks Slurm for a GPU, loads the environment, runs run.py
```

- A **config** is a small JSON file with only the settings you want to change. Everything else uses the
  defaults in `config.py`. To make a new experiment, copy a config and edit it.
- The **run folder name** is built from the settings (e.g. `moe_4-4-4-4-4-4-4-4_k2_lr0.001_s0`),
  or set `"name": "..."` in the config to choose your own.

### 6. Smoke test first (a few minutes)

Always check that everything works with a tiny run before submitting long jobs:

```bash
sbatch slurm/train.sh configs/smoke.json
```

When it's done, `runs/smoke/results.json` should exist and the log should end with a sample story.

### 7. Run one experiment

```bash
sbatch slurm/train.sh configs/experiments/dense.json
```

### 8. Run all experiments at once (job array)

Every config in `configs/experiments/` becomes its own GPU job, running in parallel:

```bash
N=$(ls configs/experiments/*.json | wc -l)
sbatch --array=0-$((N - 1)) slurm/array.sh configs/experiments
```

### Changing the job's resources

The `#SBATCH` lines at the top of each `slurm/*.sh` file set the defaults. Override any of them when
you submit:

```bash
sbatch --time=0-03:00 slurm/train.sh configs/experiments/dense.json     # more time
sbatch --gpus=h100_2g.20gb:1 slurm/train.sh configs/...                  # bigger GPU slice
```

GPU names differ between clusters. To see what a cluster offers:

```bash
sinfo -o "%G" | sort -u
```

**Time limit:** give each job enough `--time` for **at least one full epoch**, because checkpoints are
saved at the end of each epoch. Check the `epoch eta` in the log of your first run to see how long one
epoch takes. Shorter jobs start sooner.

## Checking on jobs

| What you want | Command |
|---|---|
| Is my job waiting or running? | `squeue -u $USER` (`PD` = waiting, `R` = running) |
| When will it start (rough guess)? | `squeue -u $USER --start` |
| Live training progress | `tail -f logs/<jobname>-<jobid>.out` (Ctrl-C stops watching, not the job) |
| Finished epochs so far | `cat runs/<run_name>/metrics.csv` |
| Did a finished job succeed? | `sacct -j <jobid> --format=JobID,State,Elapsed,ExitCode` |
| How much time/memory did it really use? | `seff <jobid>` |
| GPU use of a running job | `srun --jobid <jobid> --overlap --pty nvidia-smi` |
| Cancel a job | `scancel <jobid>` |

The training log prints a line every `log_every` batches:

```
epoch 1/5  batch 100/20000  loss 4.812  198 ms/batch  epoch eta 66.0 min
epoch 1/5 done  train 3.1034  valid 2.9451  time 65.2 min
```

## Results and resuming

Each run folder `runs/<run_name>/` contains:
- `config.json`: the exact settings used.
- `metrics.csv`: train and validation loss per epoch.
- `checkpoints/last.pt`: the latest weights and optimizer state, used for resuming.
- `checkpoints/best.pt`: the epoch with the lowest validation loss.
- `results.json`: test loss and perplexity of `best.pt`, written at the end.

**If a job runs out of time** (state `TIMEOUT`), submit the exact same command again. It picks up from
the last finished epoch. To start a run over instead, delete its `runs/<run_name>/` folder.

## Using Jupyter instead (optional)

In JupyterHub, stop and start your server once after setup, then choose the **Python (moe)** kernel.
It loads the same modules and environment as the jobs. Use it for exploring and small runs; use
`sbatch` for anything long.

## Common problems

| Error | Cause | Fix |
|---|---|---|
| `We couldn't connect to 'https://huggingface.co'` / `LocalEntryNotFoundError` | The model, tokenizer or dataset was never downloaded to `$SCRATCH/hf` on this cluster | On the login node: `bash setup.sh --download` |
| `No tokenized data at ...` | Step 5 hasn't run on this cluster | `sbatch slurm/tokenize.sh` |
| `ModuleNotFoundError` (torch, transformers, ...) | Environment broken, or set up from the JupyterHub terminal | From SSH: `bash setup.sh --recreate --download` |
| `No module named 'pyarrow'` in Jupyter | Kernel started without the arrow module | Re-run `bash setup.sh`, restart the JupyterHub server, pick **Python (moe)** |
| `CUDA out of memory` | Batch too big for the GPU slice | Lower `batch_size` in the config, or ask for a bigger slice. In Jupyter, restart the kernel to free memory |
| Job ends immediately, no log file | `logs/` folder doesn't exist | `mkdir -p logs` and resubmit |
| Job stays `PD` for a long time | Queue is busy | Shorter `--time`, a smaller GPU slice, or try another cluster |
| Job state `TIMEOUT` | Ran past `--time` | Resubmit the same command (it resumes) and/or ask for more time |
