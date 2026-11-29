"""Building models (pretrained or from scratch, dense or MoE) and generating text."""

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


def build_model(cfg):
    """Model described by a RunConfig: pretrained or from scratch, then MoE surgery if requested."""
    model = load_model(cfg.model_name) if cfg.pretrained else get_model_untrained(cfg.model_name)
    if cfg.num_experts_per_layer is not None:
        model = replace_mlps(model, cfg.num_experts_per_layer, k=cfg.top_k)
    return model


def generate(model, tokenizer, prompt, max_length=20):
    device = next(model.parameters()).device
    input_ids = tokenizer.encode(prompt, return_tensors="pt").to(device)
    # Generation grows the sequence (and its cache) one token at a time, so a compiled model
    # (train.setup_cuda) would recompile at every step. Run it uncompiled instead.
    with torch.compiler.set_stance("force_eager"):
        output = model.generate(input_ids, max_length=max_length)
    return tokenizer.decode(output[0], skip_special_tokens=True)
