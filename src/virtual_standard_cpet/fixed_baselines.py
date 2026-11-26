"""Thin inference adapters; native baseline architectures/formulas are unchanged."""
from copy import deepcopy
from types import SimpleNamespace

import torch
from torch import nn

from .model import VirtualStandardCPET


class FixedBaselineAdapter(nn.Module):
    """Use the same frozen-query evaluator without refitting or adding a model.

    The deterministic native baseline is evaluated once and represented by four
    identical draws for the common output schema. This is not four stochastic
    replicates. Anchor-only is an alignment control, not a learned generator.
    """
    effective_stochastic_draws = 1
    fixed_noise_policy = "deterministic native baseline; common noise ignored; four identical saved draws"

    def __init__(self, kind, *, channels, native_model=None, model_cfg=None):
        super().__init__()
        if kind not in {"anchor_only", "cyclegan"}:
            raise ValueError("Unknown fixed-query native baseline")
        self.kind, self.channels = kind, channels
        self.cfg = SimpleNamespace(query_only=False, condition_on_device_state=False,
            source_anchor=kind == "anchor_only", anchor_input_enabled=kind == "anchor_only")
        if kind == "cyclegan":
            if native_model is None:
                raise ValueError("CycleGAN evaluation requires its native frozen model")
            self.native_model = native_model
        else:
            if model_cfg is None:
                raise ValueError("Anchor-only requires the frozen anchor configuration")
            cfg = deepcopy(model_cfg)
            cfg.query_only = False
            cfg.source_anchor = cfg.anchor_input_enabled = True
            with torch.random.fork_rng(devices=[]):
                self.aligner = VirtualStandardCPET(cfg, channels)

    def encode(self, source, adversarial_alpha=0.):
        # No new encoder/latent representation is introduced for either control.
        return {"state": source}

    def source_anchor(self, source, query):
        if self.kind != "anchor_only":
            raise ValueError("Native CycleGAN does not use a source anchor")
        return self.aligner.source_anchor(source, query)

    def generate(self, state, condition, *, steps, noise):
        if steps != 16:
            raise ValueError("Fixed evaluation protocol requires sixteen ODE steps")
        if self.kind == "anchor_only":
            return condition["anchor"]
        return self.native_model(state, condition)
