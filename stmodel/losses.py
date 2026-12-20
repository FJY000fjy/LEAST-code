import torch


def within_slide_pcc_loss(prediction, target, slide_ids, slide_count, epsilon=1e-6):
    """Mean(1-PCC) over genes, then eligible slides within the training batch.

    Only groups with at least three spots contribute. Constant target genes
    contribute correlation zero and no gradient. Variance floors stabilize
    constant predictions, without nonfinite square-root derivatives.
    Dense group-membership products avoid nondeterministic scatter reductions.
    """
    if (
        prediction.ndim != 2
        or target.shape != prediction.shape
        or slide_ids.shape != (len(prediction),)
    ):
        raise ValueError("PCC loss expects matching [spots,genes] arrays and slide IDs")
    if slide_count < 1 or epsilon <= 0:
        raise ValueError("Invalid PCC grouping or stability setting")
    with torch.autocast(device_type=prediction.device.type, enabled=False):
        p, y = prediction.float(), target.float()
        membership = torch.nn.functional.one_hot(slide_ids, num_classes=slide_count).to(p.dtype).T
        count = membership.sum(dim=1, keepdim=True)
        denominator = count.clamp_min(1)
        mean_p = (membership @ p) / denominator
        mean_y = (membership @ y) / denominator
        cp = p - mean_p[slide_ids]
        cy = y - mean_y[slide_ids]
        vp = (membership @ cp.square()) / denominator
        vy = (membership @ cy.square()) / denominator
        covariance = (membership @ (cp * cy)) / denominator
        correlation = covariance / ((vp + epsilon).sqrt() * (vy + epsilon).sqrt())
        eligible = (count[:, 0] >= 3).to(p.dtype)
        per_slide = (1 - correlation.clamp(-1, 1)).mean(dim=1)
        return (per_slide * eligible).sum() / eligible.sum().clamp_min(1)
