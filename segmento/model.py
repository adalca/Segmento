"""The Segmento network: a 3D U-Net feature extractor and a cross-attention head.

Every voxel of the target and context volumes gets a feature vector from the U-Net. For each label, a bank of
context voxel features of that label is built, and every target voxel attends to the bank of each label with one
shared transformer block, which outputs that label's logit.
"""
from typing import Optional, Sequence, Union

import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from torch import nn

from .memory import fit_chunk, peak_memory, slope, usable_memory

# Hugging Face repository and file holding the pre-trained weights, and the release (a tag of the repository) that
# this code loads: newer weights released later do not change what this version of the code loads
HF_REPO = "halleewong/segmento"
HF_WEIGHTS = "segmento.safetensors"
HF_REVISION = "v0.1"
# Context voxels per label used during training
TRAINED_NUM_POINTS = 2048
# `num_points="all"` banks longer than this are attended in pieces, merged by their log-sum-exp
BANK_PIECE = 8 * 2**20
# target voxels attended at a time on the CPU (on a GPU: as many as fit in free memory)
CPU_QUERY_CHUNK = 2**15
# the GPU memory per target voxel is measured between these numbers of target voxels, with a bank of PROBE_BANK
# context points per label (with flash attention, it does not depend on the bank's length)
PROBE_QUERIES = (2**13, 2**14)
PROBE_BANK = 1024
# the GPU memory per context point of a bank piece is measured between these piece lengths
PROBE_PIECES = (2**14, 2**15)


class UNet(nn.Module):
    """3D U-Net feature extractor: reflect-padded 3x3x3 convolutions, instance
    normalization, ReLU, average pooling, trilinear upsampling and skip connections by concatenation."""

    def __init__(self, in_channels: int = 1, out_channels: int = 32, width: int = 32, depth: int = 5):
        super().__init__()
        layers = []

        def conv_block(c_in, c_out):
            layers.extend([nn.Conv3d(c_in, c_out, 3, padding="same", padding_mode="reflect"),
                           nn.InstanceNorm3d(c_out), nn.ReLU(inplace=True)])

        conv_block(in_channels, width)
        channels, skip_channels = width, []
        self.skip_from, self.skip_to = [], []
        for level in range(depth):
            c_out = channels if level == 0 else 2 * channels
            conv_block(channels, c_out)
            conv_block(c_out, c_out)
            self.skip_from.append(len(layers) - 1)
            skip_channels.append(c_out)
            layers.append(nn.AvgPool3d(2))
            channels = c_out
        conv_block(channels, 2 * channels)
        conv_block(2 * channels, 2 * channels)
        channels *= 2
        for level in range(depth):
            self.skip_to.append(len(layers))
            layers.append(nn.Upsample(scale_factor=2, mode="trilinear"))
            conv_block(channels + skip_channels.pop(), channels // 2)
            conv_block(channels // 2, channels // 2)
            channels //= 2
        layers.append(nn.Conv3d(channels, out_channels, 3, padding="same", padding_mode="reflect"))
        self.layers = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i in self.skip_from:
                skips.append(x)
            if i in self.skip_to:
                x = torch.cat([skips.pop(), x], dim=1)
        return x


class Segmento(nn.Module):

    def __init__(self, features: int = 32, dim: int = 128, heads: int = 8):
        super().__init__()
        self.backbone = UNet(out_channels=features)
        self.feature_norm = nn.LayerNorm(features)
        self.embed = nn.Linear(features, dim)
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm_ffn = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))
        self.norm_out = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, 1)

    @classmethod
    def from_pretrained(cls, repo_id: str = HF_REPO, revision: Optional[str] = None, device="cuda") -> "Segmento":
        """Weights from a Hugging Face repository, downloaded on first use (cached under ~/.cache/huggingface).

        `revision` defaults to HF_REVISION for the official repository, and to the latest commit for any other.
        """
        if revision is None and repo_id == HF_REPO:
            revision = HF_REVISION
        return cls.from_checkpoint(hf_hub_download(repo_id, HF_WEIGHTS, revision=revision), device=device)

    @classmethod
    def from_checkpoint(cls, path, device="cuda") -> "Segmento":
        """Weights from a local .safetensors file."""
        model = cls()
        model.load_state_dict(load_file(path))
        return model.to(device).eval()

    def features(self, image: torch.Tensor) -> torch.Tensor:
        """(D, H, W) volume -> (D*H*W, features) normalized voxel features."""
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=image.is_cuda):
            f = self.backbone(image[None, None].float())[0]
        f = f.flatten(1).T
        return self.feature_norm(f.float()).to(f.dtype)

    def project_bank(self, bank: torch.Tensor):
        """(V, M, features) context features -> keys and values, each (V, heads, M, dim / heads)."""
        dim, heads = self.attn.embed_dim, self.attn.num_heads
        kv = F.linear(self.norm_kv(self.embed(bank)), self.attn.in_proj_weight[dim:], self.attn.in_proj_bias[dim:])
        return [t.unflatten(-1, (heads, dim // heads)).transpose(1, 2) for t in kv.chunk(2, dim=-1)]

    def attend(self, q: torch.Tensor, bank: torch.Tensor, piece: int = BANK_PIECE) -> torch.Tensor:
        """Multi-head attention of the (V, Q, dim) normalized queries over a (V, M, features) bank -> (V, Q, dim),
        over pieces of `piece` context points if the bank is longer."""
        dim, heads = self.attn.embed_dim, self.attn.num_heads
        q = F.linear(q, self.attn.in_proj_weight[:dim], self.attn.in_proj_bias[:dim])
        q = q.unflatten(-1, (heads, dim // heads)).transpose(1, 2)
        if bank.shape[1] <= piece:
            out = F.scaled_dot_product_attention(q, *self.project_bank(bank))
        else:
            # Softmax attention over the whole bank, one piece at a time: each piece's output is weighted by
            # exp(lse_piece - lse_total). The Flash kernel returns each query's log-sum-exp (bf16 CUDA only).
            out = lse = None
            for start in range(0, bank.shape[1], piece):
                k, v = self.project_bank(bank[:, start:start + piece])
                piece_out, piece_lse = torch.ops.aten._scaled_dot_product_flash_attention(q, k, v)[:2]
                piece_out = piece_out.float()
                if out is None:
                    out, lse = piece_out, piece_lse
                    continue
                total = torch.logaddexp(lse, piece_lse)
                out = out * (lse - total).exp()[..., None] + piece_out * (piece_lse - total).exp()[..., None]
                lse = total
            out = out.to(q.dtype)
        return self.attn.out_proj(out.transpose(1, 2).flatten(2))

    def readout(self, q: torch.Tensor, bank: torch.Tensor, chunk: Optional[int] = None) -> torch.Tensor:
        """(Q, features) target features and a (V, M, features) bank of V labels -> (V, Q) logits, `chunk` target
        voxels at a time (default: as many as fit in free GPU memory)."""
        q = self.embed(q)
        q_norm = self.norm_q(q)
        V = bank.shape[0]

        def step(start, stop, bank=bank, piece=BANK_PIECE):
            h = q[None, start:stop].expand(V, -1, -1)
            h = h + self.attend(q_norm[None, start:stop].expand(V, -1, -1), bank, piece)
            h = h + self.ffn(self.norm_ffn(h))
            return self.head(self.norm_out(h))[..., 0]

        piece = BANK_PIECE
        if chunk is None and not q.is_cuda:
            chunk = CPU_QUERY_CHUNK
        elif chunk is None:
            budget = usable_memory(q.device)
            M = bank.shape[1]
            if M > PROBE_PIECES[1]:
                # the keys and values of a bank piece take at most half of the memory
                per_point = slope(lambda m: step(0, 1, bank[:, :m], m), *PROBE_PIECES, q.device)
                piece = fit_chunk(budget / 2, 0, per_point, min(M, BANK_PIECE))
            if len(q) <= PROBE_QUERIES[1]:
                chunk = len(q)
            else:
                # peak memory <= the memory of one step with one target voxel (a piece's keys and values) + the
                # memory per target voxel, measured on a short bank (attended in pieces if the real one is)
                per_query = slope(lambda n: step(0, n, bank[:, :PROBE_BANK], PROBE_BANK if piece >= M else
                                                 PROBE_BANK // 2), *PROBE_QUERIES, q.device)
                fixed = peak_memory(lambda: step(0, 1, bank[:, :2 * piece], piece), q.device)
                chunk = fit_chunk(budget, fixed, per_query, len(q))
        return torch.cat([step(start, start + chunk, bank, piece) for start in range(0, len(q), chunk)], dim=1)

    @torch.no_grad()
    def forward(
        self,
        target_features: torch.Tensor,
        context_features: Sequence[torch.Tensor],
        context_labels: Sequence[torch.Tensor],
        num_points: Union[int, str] = TRAINED_NUM_POINTS,
        target_valid: Optional[torch.Tensor] = None,
        generator: Optional[torch.Generator] = None,
        chunk: Optional[int] = None,
    ) -> torch.Tensor:
        """Segment a target given a context set, from the volumes' voxel features (`features`).

        target_features:  (V, features) voxel features of the target
        context_features: N (V_i, features) voxel features of the context volumes
        context_labels:   N (V_i,) integer labels of the context voxels: 0 (background), 1, ..., C - 1, or -1 for
                          a voxel that belongs to no label (unlabeled, or padding); every label must appear in
                          at least one context
        num_points:       context voxels per label in the attention bank, spread evenly over the contexts that
                          contain the label and drawn uniformly with replacement; "all" uses every voxel
        target_valid:     optional (V,) boolean mask of the target's real (not padding) voxels; padded voxels are
                          assigned background
        chunk:            target voxels attended at a time (default: as many as fit in free GPU memory)

        Returns (C, V) logits.
        """
        C = int(max(int(y.max()) for y in context_labels)) + 1
        banks = []
        for c in range(C):
            voxels = [(f, (y == c).nonzero()[:, 0]) for f, y in zip(context_features, context_labels)]
            voxels = [(f, i) for f, i in voxels if len(i) > 0]
            if not voxels:
                raise ValueError(f"label {c} is in none of the context label maps")
            if num_points == "all":
                banks.append(torch.cat([f[i] for f, i in voxels]))
                continue
            per_context = [num_points // len(voxels) + (j < num_points % len(voxels)) for j in range(len(voxels))]
            picks = [i[torch.randint(len(i), (k,), device=i.device, generator=generator)]
                     for (f, i), k in zip(voxels, per_context)]
            banks.append(torch.cat([f[p] for (f, _), p in zip(voxels, picks)]))

        q = target_features
        if target_valid is not None:
            query = target_valid.nonzero()[:, 0]
            q = q[query]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=q.is_cuda):
            if num_points == "all":
                # banks differ in length: one attention call per label
                logits = torch.cat([self.readout(q, bank[None], chunk) for bank in banks])
            else:
                logits = self.readout(q, torch.stack(banks), chunk)
        logits = logits.float()
        if target_valid is not None:
            full = torch.zeros((C, len(target_features)), device=logits.device)
            full[1:] = -1e4  # padded voxels: background
            full[:, query] = logits
            logits = full
        return logits
