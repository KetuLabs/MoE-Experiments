"""Building models (pretrained or from scratch, dense or MoE), loading finished runs, and generating text."""

import json
import os

import torch
from transformers import AutoConfig, AutoModelForCausalLM

from moe.model import replace_mlps


def get_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_model(model_name):
    """The pretrained checkpoint."""
    return AutoModelForCausalLM.from_pretrained(model_name)


def get_model_untrained(model_name):
    """Same architecture as the checkpoint, random weights."""
    return AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(model_name))


def build_model(cfg, pretrained=None):
    """Model described by a RunConfig: pretrained or from scratch, then MoE surgery if requested.

    Seeds PyTorch with cfg.seed first, so the random weights (all of them from scratch, the new
    routers and experts otherwise) depend only on the config, whoever calls this.
    pretrained: override cfg.pretrained (load_run skips downloading weights it will overwrite).
    """
    torch.manual_seed(cfg.seed)
    pretrained = cfg.pretrained if pretrained is None else pretrained
    model = load_model(cfg.model_name) if pretrained else get_model_untrained(cfg.model_name)
    if cfg.num_experts_per_layer is not None:
        model = replace_mlps(model, cfg.num_experts_per_layer, k=cfg.top_k)
    return model


def load_run(run_dir, checkpoint="best"):
    """Rebuild a run.py run for analysis (e.g. AnalyzeExperts.ipynb). Returns (model, tokenizer, cfg).

    checkpoint: "best" (lowest validation loss) or "last".
    """
    from moe.config import RunConfig
    from moe.dataset import get_tokenizer

    with open(os.path.join(run_dir, "config.json")) as f:
        cfg = RunConfig(**json.load(f))
    model = build_model(cfg, pretrained=False)
    state = torch.load(os.path.join(run_dir, "checkpoints", f"{checkpoint}.pt"), map_location="cpu",
                       weights_only=True)
    model.load_state_dict(state["model"])
    return model.eval(), get_tokenizer(cfg.tokenizer_name), cfg


def generate(model, tokenizer, prompt, max_length=20):
    device = next(model.parameters()).device
    input_ids = tokenizer.encode(prompt, return_tensors="pt").to(device)
    # Generation grows the sequence (and its cache) one token at a time, so a compiled model
    # (runner.setup_cuda) would recompile at every step. Run it uncompiled instead.
    with torch.compiler.set_stance("force_eager"):
        output = model.generate(input_ids, max_length=max_length)
    return tokenizer.decode(output[0], skip_special_tokens=True)
