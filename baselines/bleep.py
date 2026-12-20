"""BLEEP projections and loss, adapted to frozen UNI-v1 inputs.

Derived from bowang-lab/BLEEP, commit 23959670c7407510c1716a173184bdcc18833a35.
Apache-2.0; see LICENSE.BLEEP. Changes: remove image encoders and use 1024/50 inputs.
"""

import torch
from torch import nn
import torch.nn.functional as F


class ProjectionHead(nn.Module):
    def __init__(self, embedding_dim, projection_dim=256, dropout=0.1):
        super().__init__()
        self.projection = nn.Linear(embedding_dim, projection_dim)
        self.gelu = nn.GELU()
        self.fc = nn.Linear(projection_dim, projection_dim)
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(projection_dim)

    def forward(self, x):
        projected = self.projection(x)
        x = self.gelu(projected)
        x = self.fc(x)
        x = self.dropout(x)
        x = x + projected
        x = self.layer_norm(x)
        return x


class CLIPModel(nn.Module):
    def __init__(
        self,
        temperature=1.0,
        image_embedding=1024,
        spot_embedding=50,
    ):
        super().__init__()
        self.image_encoder = nn.Identity()
        self.image_projection = ProjectionHead(
            embedding_dim=image_embedding
        )  # aka the input dim, 2048 for resnet50
        self.spot_projection = ProjectionHead(embedding_dim=spot_embedding)  # 3467 shared hvgs
        self.temperature = temperature

    def forward(self, batch):
        image_features = self.image_encoder(batch["image"])
        spot_features = batch["reduced_expression"]

        image_embeddings = self.image_projection(image_features)
        spot_embeddings = self.spot_projection(spot_features)

        logits = (spot_embeddings @ image_embeddings.T) / self.temperature
        images_similarity = image_embeddings @ image_embeddings.T
        spots_similarity = spot_embeddings @ spot_embeddings.T
        targets = F.softmax(((images_similarity + spots_similarity) / 2) / self.temperature, dim=-1)
        spots_loss = cross_entropy(logits, targets, reduction="none")
        images_loss = cross_entropy(logits.T, targets.T, reduction="none")
        loss = (images_loss + spots_loss) / 2.0  # shape: (batch_size)
        return loss.mean()


def cross_entropy(preds, targets, reduction="none"):
    log_softmax = nn.LogSoftmax(dim=-1)
    loss = (-targets * log_softmax(preds)).sum(1)
    if reduction == "none":
        return loss
    elif reduction == "mean":
        return loss.mean()


@torch.no_grad()
def predict(net, query_uni, train_expression, *, query_batch=256):
    """Official cosine top-50 average; training expression is the entire reference bank."""
    net.eval()
    keys = F.normalize(net.spot_projection(train_expression), p=2, dim=-1)
    predictions = []
    for x in query_uni.split(query_batch):
        queries = F.normalize(net.image_projection(x), p=2, dim=-1)
        indices = torch.topk(queries @ keys.T, k=min(50, len(keys)), dim=1).indices
        predictions.append(train_expression[indices].mean(dim=1))
    return torch.cat(predictions)
