"""Run settings in one place, so a run can be described (and saved) as one JSON file."""

import json
import os
from dataclasses import asdict, dataclass, field, fields
from typing import Optional, Union


def available_cpus():
    """CPUs this process may use: Slurm, Linux, macOS."""
    if "SLURM_CPUS_PER_TASK" in os.environ:          # sbatch / JupyterHub on the cluster
        return int(os.environ["SLURM_CPUS_PER_TASK"])
    if hasattr(os, "sched_getaffinity"):              # Linux: cores this process is allowed on
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1                        # macOS


# Settings that don't change what is trained or how it is scored. Every other field must match
# before a run folder may be resumed (see runner.check_same_run).
RUNTIME_FIELDS = ("name", "runs_root", "tokenized_path", "num_proc", "log_every", "eval_every")
LR_SCHEDULES = ("cosine", "constant")
# Settings people sweep, and their short tag in automatic run names (added only when not the default).
NAME_TAGS = (("batch_size", "bs"), ("epochs", "ep"), ("train_size", "n"), ("lr_schedule", ""),
             ("warmup_fraction", "wu"), ("weight_decay", "wd"), ("grad_clip", "clip"),
             ("load_balance_alpha", "lb"), ("router_z_alpha", "z"), ("train_full_model", "full"),
             ("freeze_backbone_epochs", "frz"), ("unfrozen_lr", "ulr"),
             ("hidden_size", "d"), ("mlp_width", "mlp"), ("expert_width", "ew"),
             ("reinit_mlp", "rmlp"), ("scale_by_top_k", "sk"))


@dataclass
class RunConfig:
    # Model and data sources.
    model_name: str = "roneneldan/TinyStories-1M"
    tokenizer_name: str = "EleutherAI/gpt-neo-125M"
    dataset_name: str = "roneneldan/TinyStories"

    # dataset_name "local:<corpus>" (or "local:mixed") trains on the corpora in data/ (see moe/dataset.py).
    # Tokenization, and where tokenized data is stored (so it doesn't have to be mapped every time).
    # None = $SCRATCH/tinystories_tok<max_length>_eos ("_eos": stories end with EOS; older caches don't),
    # or data/.tokenized/<corpus>_tok<max_length> for a local corpus.
    max_length: int = 256
    tokenized_path: Optional[str] = None

    # Number of processors to use for tokenization (one-time process).
    num_proc: int = field(default_factory=available_cpus)

    # One seed for everything that varies between repeats of a run: model initialization,
    # the random training subset and the order of batches. The valid/test split and the
    # validation subset never depend on it, so every run is scored on the same stories.
    seed: int = 0

    # Pretrained allows us to choose whether to start from scratch or not.
    # Number of experts per layer let's us choose if it's original model or MoE.
    # top_k let's us choose how many experts to activate at each layer: one number for every layer, or a
    # list with one entry per layer, e.g. [2, 1, 2, 2, 4, 2, 2, 1]. A list of equal numbers becomes that number.
    # With top_k=1 the chosen expert's weight is always 1, so that layer's router learns only from the
    # router losses below, never from the LM loss.
    pretrained: bool = False
    num_experts_per_layer: Optional[list] = None
    top_k: Union[int, list] = 2

    # Model size, for comparing dense and MoE models across scales (None = the checkpoint's own design).
    #   hidden_size:  model width (d_model). From scratch only: a pretrained checkpoint has its own.
    #   mlp_width:    a dense model's feed-forward width (GPT-Neo's intermediate_size; None = 4 x hidden_size,
    #                 256 for TinyStories-1M). From scratch only, and only for dense models.
    #   expert_width: each expert's hidden width. None = partition the layer's dense feed-forward: its width
    #                 (4 x hidden_size, 256 for TinyStories-1M) is split evenly over that layer's E experts,
    #                 so each expert is 4h / E wide and E must divide 4h (see model.replace_mlps). A number
    #                 gives every expert that width instead. MoE only.
    # With the default partition, a layer's experts have the same weights in total as the dense
    # feed-forward (each expert adds only its own output bias), and a token routed to top_k of E experts
    # uses top_k / E of the dense model's feed-forward compute: a dense model of mlp_width 4h * top_k / E
    # uses the same compute per token as that MoE.
    hidden_size: Optional[int] = None
    mlp_width: Optional[int] = None
    expert_width: Optional[int] = None

    # Controls for the pretrained MoE runs, whose experts start from random weights.
    #   reinit_mlp:     pretrained dense model only: re-initialize every feed-forward layer (as replace_mlps'
    #                   fresh experts are), keeping the pretrained attention, embeddings and norms. The fair
    #                   dense baseline for pretrained MoE runs.
    #   scale_by_top_k: MoE only: multiply each MoE layer's output by its top_k (see model.replace_mlps).
    reinit_mlp: bool = False
    scale_by_top_k: bool = False

    # Router losses added to the LM loss, each scaled by its alpha (0 = off). Logged losses stay the
    # plain LM loss, so runs with different alphas compare directly.
    #   load_balance_alpha: Switch-style load balancing (1.0 = tokens spread evenly), mean over MoE layers.
    #   router_z_alpha:     router z-loss (mean squared log-sum-exp of the router logits), mean over layers.
    load_balance_alpha: float = 0.01
    router_z_alpha: float = 0.0

    # What trains. train_full_model=False trains only the MoE layers (routers + experts) for the whole run.
    # Two-stage training: freeze_backbone_epochs=N trains only the MoE layers (fresh routers and experts,
    # at `lr`) for the first N epochs, then unfreezes everything at `unfrozen_lr` (None = `lr`). Each stage
    # gets its own warmup and schedule, because the new experts want a much higher rate than the
    # pretrained backbone (fit_hybrid used 2.4e-3 frozen, 6e-5 unfrozen).
    train_full_model: bool = True
    freeze_backbone_epochs: int = 0
    unfrozen_lr: Optional[float] = None

    # Training.
    batch_size: int = 32
    # Random subset sizes; None = the whole split (train 2,119,719 / valid 10,995 / test 10,995).
    train_size: Optional[int] = None
    valid_size: Optional[int] = None
    epochs: int = 5
    lr: float = 1e-3
    # "cosine": linear warmup over warmup_fraction of all steps (of each stage), then cosine decay to 0.
    # "constant": the same warmup, then constant.
    lr_schedule: str = "cosine"
    warmup_fraction: float = 0.05
    weight_decay: float = 0.01
    grad_clip: Optional[float] = 1.0   # max gradient norm; None = no clipping

    # CUDA speedups. Both compute the same thing as the default path (tests/test_runner_cuda.py
    # checks it). They are recorded in config.json so every run shows which path trained it.
    #   fused_loss:     Triton vocabulary loss that never materializes the logits (64-wide models).
    #   triton_experts: Triton router and expert kernels instead of the per-expert PyTorch loop.
    fused_loss: bool = False
    triton_experts: bool = False

    # Print a progress line every log_every batches (0 = only one line per epoch).
    log_every: int = 10
    # Log train and validation loss to steps.csv at step 0 and every eval_every steps (0/None = off).
    eval_every: Optional[int] = 500

    # Run naming. name=None builds one from the settings (see run_name()).
    name: Optional[str] = None
    runs_root: str = "runs"

    def __post_init__(self):
        if self.tokenized_path is None and self.dataset_name.startswith("local:"):  # see moe/dataset.py
            self.tokenized_path = os.path.join("data", ".tokenized", f"{self.dataset_name[6:]}_tok{self.max_length}")
        if self.tokenized_path is None:
            self.tokenized_path = os.path.join(os.environ.get("SCRATCH", "."), f"tinystories_tok{self.max_length}_eos")
        if self.lr_schedule not in LR_SCHEDULES:
            raise ValueError(f"lr_schedule must be one of {LR_SCHEDULES}, got {self.lr_schedule!r}")
        if not 0 <= self.warmup_fraction < 1:
            raise ValueError(f"warmup_fraction must be in [0, 1), got {self.warmup_fraction}")
        if self.eval_every is not None and self.eval_every < 0:
            raise ValueError(f"eval_every must be >= 0 or None, got {self.eval_every}")
        self._check_top_k()
        self._check_size()
        if self.num_experts_per_layer is None and (not self.train_full_model or self.freeze_backbone_epochs):
            raise ValueError("A dense model has no MoE layers to train on their own")
        if self.freeze_backbone_epochs and not self.train_full_model:
            raise ValueError("freeze_backbone_epochs needs train_full_model=True (it unfreezes the backbone later)")
        if self.freeze_backbone_epochs >= self.epochs and self.freeze_backbone_epochs:
            raise ValueError("freeze_backbone_epochs must be smaller than epochs; use train_full_model=False "
                             "to keep the backbone frozen for the whole run")
        if self.unfrozen_lr is not None and not self.freeze_backbone_epochs:
            raise ValueError("unfrozen_lr only applies with freeze_backbone_epochs > 0")

    def _check_top_k(self):
        experts, per_layer = self.num_experts_per_layer, isinstance(self.top_k, list)
        if experts is None:
            if per_layer:
                raise ValueError("A per-layer top_k needs num_experts_per_layer (a dense model has no experts)")
            return
        if per_layer and len(self.top_k) != len(experts):
            raise ValueError(f"top_k has {len(self.top_k)} entries, num_experts_per_layer has {len(experts)}")
        top_k = self.top_k if per_layer else [self.top_k] * len(experts)
        for layer, (k, count) in enumerate(zip(top_k, experts)):
            if not 1 <= k <= count:
                raise ValueError(f"layer {layer}: top_k={k} needs 1 <= top_k <= its expert count ({count})")
        if per_layer and len(set(top_k)) == 1:
            self.top_k = top_k[0]  # the same model must get the same run name and config.json

    def _check_size(self):
        for key in ("hidden_size", "mlp_width", "expert_width"):
            value = getattr(self, key)
            if value is not None and (not isinstance(value, int) or value < 1):
                raise ValueError(f"{key} must be a positive integer or None, got {value!r}")
        if self.pretrained and (self.hidden_size is not None or self.mlp_width is not None):
            raise ValueError("hidden_size and mlp_width change the model's shape, so they need pretrained=False "
                             "(a pretrained checkpoint has its own)")
        if self.mlp_width is not None and self.num_experts_per_layer is not None:
            raise ValueError("mlp_width sets a dense model's feed-forward width; an MoE replaces those layers "
                             "(set expert_width instead)")
        if self.expert_width is not None and self.num_experts_per_layer is None:
            raise ValueError("expert_width needs num_experts_per_layer (a dense model has no experts)")
        if self.reinit_mlp and (not self.pretrained or self.num_experts_per_layer is not None):
            raise ValueError("reinit_mlp is for a pretrained dense model (an MoE's experts always start fresh)")
        if self.scale_by_top_k and self.num_experts_per_layer is None:
            raise ValueError("scale_by_top_k needs num_experts_per_layer (a dense model has no experts)")

    def run_name(self):
        """`name` if given, otherwise built from the settings, e.g. dense_lr0.001_s0 or
        pt_moe_4-4-4-2-4-8-4-4_k2_lr0.001_lb0_frz1_s0 (per-layer top_k: _k2-2-2-1-2-4-2-2).
        Swept settings (NAME_TAGS) appear only when they differ from the default. Anything else that
        differs (e.g. fused_loss) is not in the name: two such runs would share a folder, and resuming
        stops with an error (set "name").
        """
        if self.name is not None:
            return self.name
        if self.num_experts_per_layer is None:
            model = "dense"
        else:
            top_k = self.top_k if isinstance(self.top_k, list) else [self.top_k]
            model = "moe_" + "-".join(map(str, self.num_experts_per_layer)) + "_k" + "-".join(map(str, top_k))
        if self.pretrained:
            model = "pt_" + model
        defaults = {f.name: f.default for f in fields(self)}
        tags = [f"{tag}{_short(getattr(self, key))}" for key, tag in NAME_TAGS if getattr(self, key) != defaults[key]]
        return "_".join([model, f"lr{self.lr:g}", *tags, f"s{self.seed}"])

    def run_dir(self):
        return os.path.join(self.runs_root, self.run_name())

    def save(self, path):
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            return cls(**json.load(f))


def _short(value):
    if isinstance(value, bool):
        return "on" if value else "off"
    if isinstance(value, float):
        return f"{value:g}"
    return "none" if value is None else str(value)
