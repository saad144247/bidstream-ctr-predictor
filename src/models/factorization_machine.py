from typing import List
import torch
import torch.nn as nn


class FactorizationMachineCTR(nn.Module):
    """
    Factorization Machine (FM) with optional Deep MLP branch (DeepFM style)
    for Click-Through-Rate (CTR) prediction on sparse categorical bidstream features.

    Forward input:
        x: LongTensor of shape [batch_size, num_fields] containing global embedding indices.
    Forward output:
        logits: FloatTensor of shape [batch_size] (raw logits prior to sigmoid).
    """

    def __init__(
        self,
        total_vocab_size: int,
        num_fields: int,
        embedding_dim: int = 32,
        use_deep_branch: bool = True,
        hidden_dims: List[int] | None = None,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        if total_vocab_size <= 0:
            raise ValueError("total_vocab_size must be positive")
        if num_fields < 2:
            raise ValueError("num_fields must be at least 2 for pairwise FM interactions")
        if embedding_dim <= 0:
            raise ValueError("embedding_dim must be positive")

        self.total_vocab_size = int(total_vocab_size)
        self.num_fields = int(num_fields)
        self.embedding_dim = int(embedding_dim)
        self.use_deep_branch = bool(use_deep_branch)

        # Bias term w0
        self.bias = nn.Parameter(torch.zeros(1, dtype=torch.float32))

        # First-order linear weights w_i per feature index
        self.linear_embeddings = nn.Embedding(self.total_vocab_size, 1)

        # Second-order latent factor embeddings V_i of shape [total_vocab_size, embedding_dim]
        self.fm_embeddings = nn.Embedding(self.total_vocab_size, self.embedding_dim)

        nn.init.zeros_(self.linear_embeddings.weight)
        nn.init.normal_(self.fm_embeddings.weight, mean=0.0, std=0.01)

        if self.use_deep_branch:
            dims = hidden_dims if hidden_dims else [128, 64]
            input_dim = self.num_fields * self.embedding_dim
            layers: List[nn.Module] = []
            prev_dim = input_dim
            for h_dim in dims:
                layers.append(nn.Linear(prev_dim, int(h_dim)))
                layers.append(nn.ReLU())
                if dropout > 0.0:
                    layers.append(nn.Dropout(p=float(dropout)))
                prev_dim = int(h_dim)
            layers.append(nn.Linear(prev_dim, 1))
            self.deep_mlp = nn.Sequential(*layers)
        else:
            self.deep_mlp = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 2 or x.shape[1] != self.num_fields:
            raise ValueError(
                f"Expected input tensor of shape [batch_size, {self.num_fields}], got {tuple(x.shape)}"
            )

        x_idx = x.to(dtype=torch.long)

        # 1. First-order linear term: sum_j w_{x_j}
        first_order = self.linear_embeddings(x_idx).squeeze(-1)  # [B, F]
        linear_out = torch.sum(first_order, dim=1)  # [B]

        # 2. Second-order FM interaction term in O(F * k) using identity:
        # 0.5 * sum_d ( (sum_f v_{f,d})^2 - sum_f (v_{f,d}^2) )
        v = self.fm_embeddings(x_idx)  # [B, F, K]
        sum_of_squares = torch.sum(v, dim=1) ** 2  # [B, K]
        square_of_sums = torch.sum(v ** 2, dim=1)  # [B, K]
        fm_second_order = 0.5 * torch.sum(sum_of_squares - square_of_sums, dim=1)  # [B]

        logits = self.bias + linear_out + fm_second_order  # [B]

        # 3. Optional Deep MLP branch
        if self.deep_mlp is not None:
            deep_in = v.reshape(v.shape[0], self.num_fields * self.embedding_dim)
            deep_out = self.deep_mlp(deep_in).squeeze(-1)  # [B]
            logits = logits + deep_out

        return logits