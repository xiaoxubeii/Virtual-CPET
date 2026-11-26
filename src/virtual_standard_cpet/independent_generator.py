"""Conditional temporal CycleGAN comparator on the native CPET data interface.

This is a CPET adaptation, not the published image architecture. Two generators
learn opposite directions without transport targets or source-output shortcuts.
Missing values are masked; a real/fake discriminator pair always shares support.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .config import load_config
from .data import CPETTensorDataset, compute_normalization, load_h5_split
from .evaluate import _batch
from .utils import append_jsonl, atomic_json, file_sha256, set_seed, utc_now


def masked_l1(prediction, target, mask):
    """Equal channel weight on observed cells; absent channels contribute nothing."""
    mask = mask.bool()
    if not torch.isfinite(prediction[mask]).all() or not torch.isfinite(target[mask]).all():
        raise ValueError("Nonfinite observed value in generator objective")
    count = mask.sum((0, 1))
    if not count.any():
        raise ValueError("Empty reconstruction supervision")
    error = torch.where(mask, (prediction - target).abs(), 0).sum((0, 1))
    return (error / count.clamp_min(1))[count > 0].mean()


def condition_features(batch):
    seq = batch["seq_mask"]
    phase = F.one_hot(batch["phase"].clamp(0, 2).long(), 3).float()
    # Position is a coordinate, with real gaps retained, not an interpolated value.
    position = torch.arange(seq.shape[1], device=seq.device).float()[None, :, None] / 239.
    return torch.cat((batch["load"], phase, position.expand(len(seq), -1, -1)), -1) * seq[..., None]


class TemporalBlock(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.conv = nn.Conv1d(width, width * 2, 3, padding=dilation, dilation=dilation)
        self.out = nn.Linear(width, width)

    def forward(self, x, mask):
        z = self.norm(x).transpose(1, 2)
        a, b = self.conv(z).transpose(1, 2).chunk(2, -1)
        return (x + self.out(a * torch.sigmoid(b))) * mask[..., None]


class ConditionalTemporalGenerator(nn.Module):
    def __init__(self, channels=9, width=128, blocks=4):
        super().__init__()
        self.input = nn.Linear(2 * channels + 5, width)
        self.query = nn.Linear(5, width)
        self.static = nn.Linear(4, width)
        self.source_device = nn.Embedding(4, width)
        self.target_device = nn.Embedding(4, width)
        self.encoder = nn.ModuleList(TemporalBlock(width, 2 ** i) for i in range(blocks))
        self.attention = nn.MultiheadAttention(width, 4, batch_first=True)
        self.decoder = nn.ModuleList(TemporalBlock(width, 2 ** i) for i in range(blocks))
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, channels))

    def forward(self, source, target):
        src_mask, dst_mask = source["seq_mask"], target["seq_mask"]
        if not src_mask.any(1).all() or not dst_mask.any(1).all():
            raise ValueError("Empty source or requested sequence")
        observed = source["y_mask"].bool() & src_mask[..., None]
        values = torch.where(observed, source["y"], 0.)
        x = self.input(torch.cat((values, observed.float(), condition_features(source)), -1))
        x = (x + self.static(source["static"])[:, None] +
             self.source_device(source["device"])[:, None]) * src_mask[..., None]
        for layer in self.encoder:
            x = layer(x, src_mask)
        q = (self.query(condition_features(target)) + self.static(source["static"])[:, None] +
             self.target_device(target["device"])[:, None]) * dst_mask[..., None]
        context, _ = self.attention(q, x, x, key_padding_mask=~src_mask, need_weights=False)
        q = (q + context) * dst_mask[..., None]
        for layer in self.decoder:
            q = layer(q, dst_mask)
        return self.output(q) * dst_mask[..., None]


class ConditionalDiscriminator(nn.Module):
    def __init__(self, channels=9, width=64):
        super().__init__()
        self.device = nn.Embedding(4, 8)
        self.net = nn.Sequential(
            nn.Conv1d(channels * 2 + 5 + 8, width, 5, padding=2), nn.LeakyReLU(.2),
            nn.Conv1d(width, width * 2, 5, padding=2), nn.LeakyReLU(.2),
            nn.Conv1d(width * 2, width * 2, 5, padding=2), nn.LeakyReLU(.2),
            nn.Conv1d(width * 2, 1, 1),
        )

    def forward(self, values, condition, support):
        support = support.bool() & condition["seq_mask"][..., None]
        values = torch.where(support, values, 0.)
        dev = self.device(condition["device"])[:, None].expand(-1, values.shape[1], -1)
        features = torch.cat((values, support.float(), condition_features(condition), dev), -1)
        logits = self.net(features.transpose(1, 2)).squeeze(1)
        valid = support.any(-1) & condition["seq_mask"]
        return logits, valid


def adversarial_loss(discriminator, values, condition, support, real):
    logits, valid = discriminator(values, condition, support)
    if not valid.any():
        raise ValueError("No observed support for discriminator")
    return (logits[valid] - float(real)).square().mean()


class ConditionalCycleGAN(nn.Module):
    def __init__(self, channels=9, width=128, blocks=4):
        super().__init__()
        self.to_reference = ConditionalTemporalGenerator(channels, width, blocks)
        self.to_source = ConditionalTemporalGenerator(channels, width, blocks)

    def forward(self, source, target):
        reference = target["device"].eq(0)
        if reference.all():
            return self.to_reference(source, target)
        if not reference.any():
            return self.to_source(source, target)
        return torch.where(reference[:, None, None], self.to_reference(source, target),
                           self.to_source(source, target))


def fake_batch(values, condition):
    # Preserve the real target support for both adversarial and cycle paths.
    return dict(condition, y=values)


def generator_losses(model, discriminators, source, reference, cycle_weight, identity_weight):
    to_ref = model(source, reference)
    to_src = model(reference, source)
    cycle_src = model(fake_batch(to_ref, reference), source)
    cycle_ref = model(fake_batch(to_src, source), reference)
    cycle = .5 * (masked_l1(cycle_src, source["y"], source["y_mask"]) +
                  masked_l1(cycle_ref, reference["y"], reference["y_mask"]))
    identity = .5 * (masked_l1(model(source, source), source["y"], source["y_mask"]) +
                     masked_l1(model(reference, reference), reference["y"], reference["y_mask"]))
    adversarial = .5 * (
        adversarial_loss(discriminators[0], to_ref, reference, reference["y_mask"], True) +
        adversarial_loss(discriminators[1], to_src, source, source["y_mask"], True))
    total = adversarial + cycle_weight * cycle + identity_weight * identity
    return total, {"adversarial": adversarial, "cycle": cycle, "identity": identity}, (to_ref, to_src)


@torch.no_grad()
def validation_score(model, dataset, source_idx, reference_idx, device, batch_size):
    """Fixed complete internal validation. No adversarial or external selection."""
    model.eval()
    own_errors, cycle_errors = [], []
    for indices, other in ((reference_idx, source_idx), (source_idx, reference_idx)):
        own, cycle = [], []
        for start in range(0, len(indices), batch_size):
            idx = indices[start:start + batch_size]
            src = _batch(dataset, idx, device)
            # Deterministic opposite-domain conditions, fixed across epochs/seeds.
            dst = _batch(dataset, other[np.arange(start, start + len(idx)) % len(other)], device)
            generated = model(src, dst)
            returned = model(fake_batch(generated, dst), src)
            same = model(src, src)
            for i, (a, b) in enumerate(zip(same, returned)):
                mask = src["y_mask"][i][None]
                target = src["y"][i][None]
                own.append(float(masked_l1(a[None], target, mask)))
                cycle.append(float(masked_l1(b[None], target, mask)))
        own_errors.append(float(np.mean(own)))
        cycle_errors.append(float(np.mean(cycle)))
    # Equal domain weighting, then identity plus 0.1 cycle. Frozen before fitting.
    score = float(np.mean(own_errors) + .1 * np.mean(cycle_errors))
    if not math.isfinite(score):
        raise ValueError("Nonfinite internal selection score")
    return score, {"identity_by_domain": own_errors, "cycle_by_domain": cycle_errors}


def checked_step(loss, optimizer, parameters, clip):
    if not torch.isfinite(loss):
        raise ValueError("Nonfinite training objective")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    grad = torch.nn.utils.clip_grad_norm_(parameters, clip, error_if_nonfinite=True)
    optimizer.step()
    return float(grad)


def train_baseline(plan_path, seed, output):
    plan = json.loads(Path(plan_path).read_text())
    if seed not in plan["seeds"]:
        raise ValueError("Unplanned seed")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    settings = plan["baseline"]
    cfg = load_config(plan["native_config"])
    # Training never opens either external HDF5.
    train_records = load_h5_split(plan["data"]["internal_h5"]["path"], "train", cfg.data)
    val_records = load_h5_split(plan["data"]["internal_h5"]["path"], "val", cfg.data)
    if set(train_records.exam_ids) & set(val_records.exam_ids):
        raise ValueError("Training/validation overlap")
    stats = compute_normalization(train_records)
    stats.save(output / "normalization.json")
    train, val = CPETTensorDataset(train_records, stats), CPETTensorDataset(val_records, stats)
    src, ref = train_records.source_indices(), train_records.reference_indices()
    val_src, val_ref = val_records.source_indices(), val_records.reference_indices()
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ConditionalCycleGAN(len(cfg.data.channels), settings["width"], settings["blocks"]).to(device)
    discriminators = nn.ModuleList([ConditionalDiscriminator(len(cfg.data.channels)) for _ in range(2)]).to(device)
    generator_opt = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"], betas=(.5, .999), weight_decay=1.e-4)
    discriminator_opt = torch.optim.AdamW(discriminators.parameters(), lr=settings["learning_rate"], betas=(.5, .999), weight_decay=1.e-4)
    rng = np.random.default_rng(seed)
    batch_size = settings["batch_size"]
    best, stale = float("inf"), 0
    start_time = time.perf_counter()
    atomic_json(output / "contract.json", {"plan_sha256": file_sha256(plan_path), "seed": seed,
        "baseline": settings, "train_records": len(train), "validation_records": len(val),
        "generator_parameters": sum(p.numel() for p in model.parameters()),
        "discriminator_parameters": sum(p.numel() for p in discriminators.parameters()),
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "normalization": stats.__dict__, "external_data_opened_for_training": False})
    # Equal total upper budget to the main method, explicit distinct warm-up semantics.
    stages = [("masked_pretraining", settings["pretrain_epochs"]),
              ("identity_warmup", settings["identity_epochs"]),
              ("cycle_adversarial", settings["joint_epochs"])]
    for stage, epochs in stages:
        for epoch in range(1, epochs + 1):
            model.train()
            discriminators.train()
            visited, reference_visits, losses = [], [], []
            t0 = time.perf_counter()
            if stage != "cycle_adversarial":
                order = rng.permutation(len(train))
                for offset in range(0, len(order), batch_size):
                    indices = order[offset:offset + batch_size]
                    batch = _batch(train, indices, device)
                    observed = batch["y_mask"]
                    mask = observed & (torch.rand_like(batch["y"]) > .15) if stage == "masked_pretraining" else observed
                    corrupted = dict(batch, y_mask=mask, y=torch.where(mask, batch["y"], 0.))
                    loss = masked_l1(model(corrupted, batch), batch["y"], observed)
                    checked_step(loss, generator_opt, list(model.parameters()), 1.)
                    losses.append(float(loss.detach()))
                    visited.extend(indices.tolist())
            else:
                source_order, reference_order = rng.permutation(src), rng.permutation(ref)
                for offset in range(0, len(src), batch_size):
                    indices = source_order[offset:offset + batch_size]
                    ri = reference_order[np.arange(offset, offset + len(indices)) % len(ref)]
                    source, reference = _batch(train, indices, device), _batch(train, ri, device)
                    discriminators.requires_grad_(False)
                    loss, components, generated = generator_losses(model, discriminators, source, reference,
                        settings["cycle_weight"], settings["identity_weight"])
                    checked_step(loss, generator_opt, list(model.parameters()), 1.)
                    discriminators.requires_grad_(True)
                    dloss = .25 * (
                        adversarial_loss(discriminators[0], reference["y"], reference, reference["y_mask"], True) +
                        adversarial_loss(discriminators[0], generated[0].detach(), reference, reference["y_mask"], False) +
                        adversarial_loss(discriminators[1], source["y"], source, source["y_mask"], True) +
                        adversarial_loss(discriminators[1], generated[1].detach(), source, source["y_mask"], False))
                    checked_step(dloss, discriminator_opt, list(discriminators.parameters()), 1.)
                    losses.append(float(loss.detach()))
                    visited.extend(indices.tolist())
                    reference_visits.extend(ri.tolist())
            if stage == "cycle_adversarial":
                score, validation = validation_score(model, val, val_src, val_ref, device, batch_size)
                improved = score < best
                stale = 0 if improved else stale + 1
                if improved:
                    best = score
                    torch.save({"model": model.state_dict(), "epoch": epoch, "score": score,
                                "normalization": stats.__dict__, "settings": settings, "seed": seed,
                                "plan_sha256": file_sha256(plan_path)}, output / "best.pt")
            else:
                score, validation, improved = None, {}, False
            expected = src if stage == "cycle_adversarial" else np.arange(len(train))
            if set(visited) != set(expected) or len(visited) != len(expected):
                raise ValueError("Incomplete training epoch coverage")
            if stage == "cycle_adversarial" and set(reference_visits) != set(ref):
                raise ValueError("Incomplete training reference coverage")
            row = {"stage": stage, "epoch": epoch, "loss": float(np.mean(losses)),
                "selection_score": score, "validation": validation, "improved": improved,
                "batches": len(losses), "source_or_all_unique": len(set(visited)),
                "reference_unique": len(set(reference_visits)), "seconds": time.perf_counter() - t0}
            append_jsonl(output / "history.jsonl", row)
            print(json.dumps(dict(seed=seed, **row)), flush=True)
            if stage == "cycle_adversarial" and stale >= settings["patience"]:
                break
    atomic_json(output / "TRAINING_COMPLETE.json", {"status": "complete", "seed": seed,
        "best_validation_score": best, "seconds": time.perf_counter() - start_time,
        "checkpoint_sha256": file_sha256(output / "best.pt"), "finished_at": utc_now()})
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    train_baseline(args.plan, args.seed, args.output)


if __name__ == "__main__":
    main()
