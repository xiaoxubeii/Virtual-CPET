import torch


def query_support_mask(source, target):
    """Same-phase, per-channel closed workload range; no gap interpolation."""
    output = torch.zeros_like(target["y_mask"], dtype=torch.bool)
    for phase in range(3):
        source_stage = source["seq_mask"] & source["phase"].eq(phase)
        observed = source["y_mask"] & source_stage[:, :, None] & torch.isfinite(source["y"])
        loads = source["load"].expand_as(source["y"])
        observed &= torch.isfinite(loads)
        low = loads.masked_fill(~observed, float("inf")).amin(dim=1)
        high = loads.masked_fill(~observed, -float("inf")).amax(dim=1)
        requested = target["load"].expand_as(output)
        output |= (target["seq_mask"] & target["phase"].eq(phase))[:, :, None] & observed.any(dim=1)[:, None, :] & (requested >= low[:, None, :]) & (requested <= high[:, None, :]) & torch.isfinite(requested)
    return output


def generator_condition(source, target):
    """Keep endpoint observation masks for supervision; derive input support."""
    condition = dict(target)
    condition["input_y_mask"] = query_support_mask(source, target)
    return condition
