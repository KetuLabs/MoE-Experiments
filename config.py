"""Run settings in one place, so a run can be described (and saved) as one JSON file."""

import json
import os
from dataclasses import asdict, dataclass, field
from typing import Optional


def available_cpus():
    """CPUs this process may use: Slurm, Linux, macOS."""
    if "SLURM_CPUS_PER_TASK" in os.environ:          # sbatch / JupyterHub on the cluster
        return int(os.environ["SLURM_CPUS_PER_TASK"])
    if hasattr(os, "sched_getaffinity"):              # Linux: cores this process is allowed on
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1                        # macOS


@dataclass
class RunConfig:
    # Model and data sources.
    model_name: str = "roneneldan/TinyStories-1M"
    tokenizer_name: str = "EleutherAI/gpt-neo-125M"
    dataset_name: str = "roneneldan/TinyStories"

    # Tokenization, and where tokenized data is stored (so it doesn't have to be mapped everytime)
    max_length: int = 256
    tokenized_path: str = field(
        default_factory=lambda: os.path.join(os.environ.get("SCRATCH", "."), "tinystories_tok_256")
    )

    # Number of processors to use for tokenization (one-time process).
    num_proc: int = field(default_factory=available_cpus)

    # Seed for the valid/test split and the random train/valid subsets.
    seed: int = 0

    # Pretrained allows us to choose whether to start from scratch or not.
    # Number of experts per layer let's us choose if it's original model or MoE.
    # top_k let's us choose how many experts to activate at each layer.
    # TODO: Make top_k customizable per layer.
    pretrained: bool = False
    num_experts_per_layer: Optional[list] = None
    top_k: int = 2

    # Auxiliary router losses, each added to the LM loss scaled by its alpha (0.0 = off).
    #   load_balance_alpha: Switch-style load-balancing loss (spread tokens evenly across experts).
    #   router_z_alpha:     router z-loss (keeps router logits small for numerical stability).
    load_balance_alpha: float = 0.0
    router_z_alpha: float = 0.0

    # True = train every weight. False = freeze everything except the MoE layers
    # (routers + experts), e.g. to adapt a pretrained dense model without touching its other weights.
    train_full_model: bool = True

    # Training.
    batch_size: int = 32
    # Random subset sizes; None = the whole split (train 2,119,719 / valid 10,995 / test 10,995).
    train_size: Optional[int] = None
    valid_size: Optional[int] = None
    epochs: int = 5
    lr: float = 1e-3
    # Print a progress line every log_every batches (0 = only one line per epoch).
    log_every: int = 10

    # Run naming. name=None builds one from the settings (see run_name()).
    name: Optional[str] = None
    runs_root: str = "runs"

    def run_name(self):
        """`name` if given, otherwise e.g. dense_lr0.001_s0 or moe_4-4-4-2-4-8-4-4_k2_lr0.001_s0."""
        if self.name is not None:
            return self.name
        if self.num_experts_per_layer is None:
            model = "dense"
        else:
            model = "moe_" + "-".join(str(n) for n in self.num_experts_per_layer) + f"_k{self.top_k}"
        if self.pretrained:
            model = "pt_" + model
        return f"{model}_lr{self.lr:g}_s{self.seed}"

    def run_dir(self):
        return os.path.join(self.runs_root, self.run_name())

    def save(self, path):
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls(**json.load(f))
