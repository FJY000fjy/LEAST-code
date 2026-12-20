from dataclasses import dataclass
import math
import numpy as np
import torch
from torch import nn
from .data import make_model_contexts


def gene_union_mapping(panels):
    if not panels or any(not g or len(g) != len(set(g)) for g in panels.values()):
        raise ValueError("Gene panels must be nonempty and unique")
    union = tuple(sorted(set().union(*(set(g) for g in panels.values()))))
    lookup = {g: i for i, g in enumerate(union)}
    return union, {
        d: np.asarray([lookup[g] for g in genes], dtype=np.int64) for d, genes in panels.items()
    }


@dataclass
class CompactContexts:
    """Store UNI once per spot; gather the exact original contexts per batch."""

    features: torch.Tensor
    neighbors: torch.Tensor
    coarse: torch.Tensor | None

    @classmethod
    def from_slide(cls, slide, model, statistics, device="cpu"):
        if model.kind != "sage":
            raise ValueError("Compact graph contexts require SAGE")
        contexts, neighbors = make_model_contexts(slide, model, "train_zscore", statistics)
        # copy() matters: views would keep the full [N,26,1024] allocation alive.
        x = torch.from_numpy(contexts[:, 0].copy()).to(device)
        coarse = (
            torch.from_numpy(contexts[:, -1].copy()).to(device) if model.coarse_neighbors else None
        )
        return cls(x, torch.from_numpy(neighbors).to(device), coarse)

    def gather(self, rows):
        rows = torch.as_tensor(rows, device=self.features.device, dtype=torch.long)
        parts = [self.features[rows, None], self.features[self.neighbors[rows]]]
        if self.coarse is not None:
            parts.append(self.coarse[rows, None])
        return torch.cat(parts, dim=1)

    @property
    def bytes(self):
        return sum(
            t.numel() * t.element_size()
            for t in (self.features, self.neighbors, self.coarse)
            if t is not None
        )


class SpatialEncoder(nn.Module):

    def __init__(self, config, gene_embeddings):
        super().__init__()
        self.register_buffer("gene_embeddings", gene_embeddings.detach().float().clone())
        h = config.hidden_dim
        self.encoder = nn.Sequential(
            nn.Linear(config.input_dim, h), nn.GELU(), nn.Dropout(config.dropout)
        )
        self.output = nn.Linear(h, len(gene_embeddings))
        self.fusion = nn.Sequential(nn.Linear(2 * h, h), nn.GELU(), nn.Dropout(config.dropout))
        self.coarse_context = config.coarse_neighbors > 0
        expanded = nn.Linear(3 * h, h)
        with torch.no_grad():
            expanded.weight[:, : 2 * h].copy_(self.fusion[0].weight)
            expanded.weight[:, 2 * h :].zero_()
            expanded.bias.copy_(self.fusion[0].bias)
        self.fusion[0] = expanded
        self.neighbor_count = config.graph_neighbors
        self.train_neighbor_count = config.train_neighbor_count
        self.eval_neighbor_count = config.eval_neighbor_count
        self.neighbor_sampler = config.neighbor_sampler
        # Match the configured model seed without sharing the dropout RNG stream.
        self.neighbor_generator = torch.Generator(device="cpu").manual_seed(torch.initial_seed())
        self.neighbor_pooling = config.neighbor_pooling
        with torch.random.fork_rng(devices=[]):
            self.attention_query = nn.Linear(h, config.attention_dim, bias=False)
            self.attention_key = nn.Linear(h, config.attention_dim, bias=False)
            self.attention_scale = math.sqrt(config.attention_dim)

    def select_neighbors(self, hidden):
        if not self.training or self.train_neighbor_count in (0, self.neighbor_count):
            return hidden
        scores = torch.rand((len(hidden), self.neighbor_count), generator=self.neighbor_generator)
        indices = scores.argsort(dim=1)[:, : self.train_neighbor_count].to(hidden.device)
        rows = torch.arange(len(hidden), device=hidden.device)[:, None]
        return hidden[rows, indices]

    def aggregate_neighbors(self, hidden, center=None):
        return self.pool_selected(self.select_neighbors(hidden), center)

    def pool_selected(self, selected, center=None):
        if center is None:
            raise ValueError("Attention pooling requires center features")
        with torch.autocast(device_type=selected.device.type, enabled=False):
            query = self.attention_query(center.float())
            keys = self.attention_key(selected.float())
            scores = (keys * query[:, None]).sum(dim=-1) / self.attention_scale
            weights = scores.softmax(dim=1)
            return (weights[:, :, None] * selected.float()).sum(dim=1).to(selected.dtype)


class LEAST(nn.Module):
    """Shared spatial encoder with fixed expression bases and dataset residuals."""

    def __init__(
        self,
        model_config,
        panels,
        conditioned=False,
        adapter="dataset",
        adapter_rank=32,
        adapter_basis=None,
    ):
        super().__init__()
        if conditioned or adapter != "dataset" or adapter_basis is None:
            raise ValueError("This release implements the fixed expression-subspace model")
        self.adapter = adapter
        self.datasets = tuple(panels)
        self.genes, mapping = gene_union_mapping(panels)
        self.conditioned = conditioned
        self.backbone = SpatialEncoder(
            model_config, torch.zeros((len(self.genes), model_config.gene_dim))
        )
        self.readout = self.backbone.output
        self.backbone.output = nn.Identity()
        # Retained for compatibility with the reference checkpoints; FiLM is disabled.
        self.condition = nn.Parameter(torch.zeros(len(self.datasets), 2, model_config.hidden_dim))
        for d, indices in mapping.items():
            self.register_buffer("panel_" + d, torch.from_numpy(indices))
        expected = (len(self.datasets), adapter_rank, model_config.input_dim)
        if tuple(adapter_basis.shape) != expected or not torch.isfinite(adapter_basis).all():
            raise ValueError("Malformed fixed adapter basis")
        self.register_buffer("adapter_a", adapter_basis.detach().float().cpu().clone())
        self.adapter_b = nn.Parameter(
            torch.zeros(len(self.datasets), model_config.hidden_dim, adapter_rank)
        )

    @property
    def neighbor_generator(self):
        return self.backbone.neighbor_generator

    def forward(self, contexts, dataset):
        if dataset not in self.datasets:
            raise ValueError("Unknown joint-training dataset")
        index = self.datasets.index(dataset)
        a, b = self.adapter_a[index], self.adapter_b[index]
        residual = nn.functional.linear(nn.functional.linear(contexts, a), b)
        encoded = self.backbone.encoder[0](contexts) + residual
        for layer in list(self.backbone.encoder)[1:]:
            encoded = layer(encoded)
        center = encoded[:, 0]
        neighbors = self.backbone.aggregate_neighbors(
            encoded[:, 1 : 1 + self.backbone.neighbor_count], center
        )
        hidden = self.backbone.fusion(torch.cat([center, neighbors, encoded[:, -1]], dim=-1))
        with torch.autocast(device_type=contexts.device.type, enabled=False):
            hidden = hidden.float()
            columns = getattr(self, "panel_" + dataset)
            # No zero-filled missing targets: only observed named genes enter
            # the graph and loss for this dataset. Other rows get zero gradient.
            return nn.functional.linear(
                hidden, self.readout.weight[columns], self.readout.bias[columns]
            )


def joint_batches(training_slides, batch_size, generator):
    """One complete tissue-anchor pass, within-slide batches, shuffled globally.

    Return weights whose sum is one per dataset. This defines an equal-dataset
    empirical objective despite uneven sample counts. The training runner must
    document the global scaling and gradient clipping used with these weights.
    """
    if batch_size < 1:
        raise ValueError("Positive batch size required")
    counts = {}
    for key, (dataset, in_tissue) in training_slides.items():
        counts[dataset] = counts.get(dataset, 0) + int(np.asarray(in_tissue, dtype=bool).sum())
    if not counts or any(n == 0 for n in counts.values()):
        raise ValueError("Empty training dataset")
    batches = []
    for key, (dataset, in_tissue) in training_slides.items():
        eligible = torch.from_numpy(np.flatnonzero(in_tissue))
        order = eligible[torch.randperm(len(eligible), generator=generator)]
        # Avoid a singleton final PCC group by merging tiny tails.
        pieces = list(order.split(batch_size))
        if len(pieces) > 1 and len(pieces[-1]) < 3:
            pieces[-2] = torch.cat(pieces[-2:])
            pieces.pop()
        for rows in pieces:
            if len(rows):
                batches.append((key, dataset, rows, len(rows) / counts[dataset]))
    return [batches[i] for i in torch.randperm(len(batches), generator=generator).tolist()]


def validate_global_round(round_plan, all_slide_keys, patient_aliases=None):
    train = round_plan["train"]
    validation = round_plan["validation"]
    if (
        not train
        or not validation
        or len(train) != len(set(train))
        or len(validation) != len(set(validation))
    ):
        raise ValueError("Empty or duplicate global slide IDs")
    if set(train) & set(validation):
        raise ValueError("Global train/validation overlap")
    if not set(train + validation) <= set(all_slide_keys):
        raise ValueError("Unknown global slide ID")
    for key in validation:
        if set((patient_aliases or {}).get(key, [key])) & set(train):
            raise ValueError("Patient/duplicate-slide leakage")
    expected = []
    for fold in round_plan["active_folds"]:
        dataset = fold["dataset"]
        expected += [dataset + "/" + name for name in fold["validation"]]
        actual = {k.split("/", 1)[1] for k in train if k.startswith(dataset + "/")}
        if actual != set(fold["train"]):
            raise ValueError("Original target fold changed")
    if set(expected) != set(validation) or len(expected) != len(validation):
        raise ValueError("Global validation differs from original heldout folds")
