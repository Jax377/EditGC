"""The scorer head: one stream per direction, shared weights.

A stream reads one direction's 3-channel map on its own grid (displacement in ref-px,
compressed as sign(d) log(1 + |d|), and certainty) and writes a violation logit on
the same grid. GroupNorm and LayerNorm, never BatchNorm: the output must not depend
on the batch.

Kinds (all at about 1.1 M parameters):

* ``unet_attn`` (the default): a U-Net with four stride-2 levels
  (560 -> 35) and self-attention over the coarsest level, where the tokens see the
  whole frame (dominant motion, sky vs removal).
* ``unet_plain``: the same U-Net with a convolution block in place of the attention.
  It has no attention layer and its convolutions reach a limited neighbourhood; only
  the normalization (GroupNorm, in every block) uses statistics of the whole map.
* ``hier_tf``: a small hierarchical transformer with the same convolutional decoder.
  The two finest levels stay convolutional (full grid and half grid, the fine detail);
  the levels at 1/4, 1/8 and 1/16 of the grid are transformer stages (a stride-2
  patch embedding, then blocks whose keys and values are pooled by 8, 4 and 1).
  Its depths and heads are HIER_DEPTHS and HIER_HEADS; of the config it reads
  ``widths``, ``attn_heads`` (coarsest stage) and ``mlp_ratio``, not ``attn_layers``.
  Against the default it changes several things at once (encoder operator at three
  levels, 4 instead of 2 blocks on the coarsest level, LayerNorm inside the blocks),
  so the comparison of kinds is a comparison of designs, not of one factor.

Arms (research note section 3a): AB = the A->B stream only, BA = the B->A stream only,
SYM = both streams, readout = max of the two areas. FUSE = both streams, and the
coarse tokens of the two streams attend to each other: the coarse transformer of SYM
runs once over the tokens of both streams instead of once per stream, with a learned
2 x C embedding that tells the tokens which stream they belong to (so the head may
weight the directions differently, which SYM cannot). Everything else is SYM's, so
FUSE has SYM's parameters plus 2 x C. Readout as SYM.

Checkpoint: a dict with the head config, the matcher tag it was trained on, the
state dict and free-form training metadata (:func:`save_head`, :func:`load_head`).
A config without ``kind`` (older checkpoints) is the default kind.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F  # noqa: N812

from gconbench.scorer.grid import REFPX
from gconbench.scorer.readout import ARM_DIRECTIONS, ARMS, ScorerReadout, readout

FORMAT = "gconbench-scorer-head/1"
KINDS = ("unet_attn", "unet_plain", "hier_tf")
# hier_tf: transformer blocks, key/value pooling and heads at 1/4, 1/8 and 1/16 of the
# grid (the coarsest stage takes its heads from the config, like the U-Net's attention)
HIER_DEPTHS = (2, 2, 4)
HIER_POOL = (8, 4, 1)
HIER_HEADS = (2, 2)


@dataclass(frozen=True)
class HeadConfig:
    widths: tuple[int, ...] = (16, 32, 48, 64, 128)
    attn_layers: int = 2
    attn_heads: int = 4
    mlp_ratio: int = 2
    arm: str = "SYM"
    cut: float = 0.5  # decision cut on the per-cell probability
    kind: str = "unet_attn"

    def __post_init__(self) -> None:
        if self.arm not in ARMS:
            raise ValueError(f"unknown arm {self.arm!r}; known: {ARMS}")
        if self.kind not in KINDS:
            raise ValueError(f"unknown kind {self.kind!r}; known: {KINDS}")
        if self.kind == "hier_tf" and len(self.widths) != 5:
            raise ValueError("kind hier_tf needs five widths (two conv levels, three stages)")
        if self.arm == "FUSE" and self.kind == "unet_plain":
            raise ValueError(
                "arm FUSE exchanges the streams' coarse tokens by attention; kind unet_plain "
                "has none."
            )


def _gn(c: int) -> nn.GroupNorm:
    return nn.GroupNorm(math.gcd(8, c), c)


class _Block(nn.Module):
    def __init__(self, cin: int, cout: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1),
            _gn(cout),
            nn.SiLU(),
            nn.Conv2d(cout, cout, 3, padding=1),
            _gn(cout),
            nn.SiLU(),
        )
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x) + self.skip(x)


def _sincos_2d(h: int, w: int, dim: int, device, dtype) -> torch.Tensor:
    """(h*w, dim) fixed 2D sin/cos position code over normalized [-1, 1] coordinates."""
    n = dim // 4
    freqs = math.pi * 2.0 ** torch.linspace(0.0, 6.0, n, device=device, dtype=torch.float32)
    ys = torch.linspace(-1.0, 1.0, h, device=device)
    xs = torch.linspace(-1.0, 1.0, w, device=device)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    ax = gx.reshape(-1, 1) * freqs
    ay = gy.reshape(-1, 1) * freqs
    pe = torch.cat([ax.sin(), ax.cos(), ay.sin(), ay.cos()], dim=1)
    if pe.shape[1] < dim:
        pe = F.pad(pe, (0, dim - pe.shape[1]))
    return pe.to(dtype)


def _tokens(x: torch.Tensor) -> torch.Tensor:
    """(N, C, h, w) -> (N, h*w, C) with the position code added."""
    _, c, h, w = x.shape
    return x.flatten(2).transpose(1, 2) + _sincos_2d(h, w, c, x.device, x.dtype)


def _pair_tokens(xa: torch.Tensor, xb: torch.Tensor, role: torch.Tensor) -> torch.Tensor:
    """The tokens of both streams as one sequence (N, 2*h*w, C): the same position code
    on both, plus the stream's row of ``role`` (2, C), A->B first."""
    return torch.cat([_tokens(xa) + role[0], _tokens(xb) + role[1]], dim=1)


def _split_pair(t: torch.Tensor, like: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    n, c, h, w = like.shape
    ta, tb = t[:, : h * w], t[:, h * w :]
    return ta.transpose(1, 2).reshape(n, c, h, w), tb.transpose(1, 2).reshape(n, c, h, w)


class _CoarseAttention(nn.Module):
    def __init__(self, dim: int, layers: int, heads: int, mlp_ratio: int) -> None:
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=heads,
            dim_feedforward=dim * mlp_ratio,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.enc = nn.TransformerEncoder(layer, num_layers=layers, enable_nested_tensor=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n, c, h, w = x.shape
        t = x.flatten(2).transpose(1, 2) + _sincos_2d(h, w, c, x.device, x.dtype)
        return self.enc(t).transpose(1, 2).reshape(n, c, h, w)

    def pair(
        self, xa: torch.Tensor, xb: torch.Tensor, role: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The same layers once over the tokens of both streams (arm FUSE)."""
        return _split_pair(self.enc(_pair_tokens(xa, xb, role)), xa)


class _Stream(nn.Module):
    """One direction: (N, 3, H, W) map -> (N, 1, H, W) violation logit (the U-Net kinds)."""

    def __init__(self, cfg: HeadConfig) -> None:
        super().__init__()
        ws = cfg.widths
        self.stem = _Block(3, ws[0])
        self.down = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(ws[i], ws[i + 1], 3, stride=2, padding=1), _Block(ws[i + 1], ws[i + 1])
            )
            for i in range(len(ws) - 1)
        )
        if cfg.kind == "unet_plain":
            self.conv_mid = _Block(ws[-1], ws[-1])
        else:
            self.attn = _CoarseAttention(ws[-1], cfg.attn_layers, cfg.attn_heads, cfg.mlp_ratio)
        self.up = nn.ModuleList(
            _Block(ws[i + 1] + ws[i], ws[i]) for i in reversed(range(len(ws) - 1))
        )
        self.out = nn.Conv2d(ws[0], 1, 1)
        nn.init.constant_(self.out.bias, -2.0)  # violated cells are rare: start near p = 0.12

    def down_path(self, x: torch.Tensor) -> list[torch.Tensor]:
        """The feature maps from the full grid down to the coarsest level (last)."""
        skips = [self.stem(x)]
        for d in self.down:
            skips.append(d(skips[-1]))
        return skips

    def mid(self, y: torch.Tensor) -> torch.Tensor:
        return self.conv_mid(y) if hasattr(self, "conv_mid") else self.attn(y)

    def mid_pair(
        self, ya: torch.Tensor, yb: torch.Tensor, role: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.attn.pair(ya, yb, role)

    def up_path(self, y: torch.Tensor, skips: list[torch.Tensor]) -> torch.Tensor:
        """Decoder; ``skips`` are the finer levels, coarsest last (consumed)."""
        for u in self.up:
            s = skips.pop()
            y = F.interpolate(y, size=s.shape[-2:], mode="bilinear", align_corners=False)
            y = u(torch.cat([y, s], dim=1))
        return self.out(y)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = self.down_path(x)
        y = self.mid(skips.pop())
        return self.up_path(y, skips)


class _TfBlock(nn.Module):
    """Pre-norm transformer block; keys and values are the tokens average-pooled by
    ``pool`` on their grid (1: plain self-attention)."""

    def __init__(self, dim: int, heads: int, mlp_ratio: int, pool: int) -> None:
        super().__init__()
        self.pool = pool
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        if pool > 1:
            self.reduce = nn.Linear(dim, dim)
            self.norm_kv = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * mlp_ratio), nn.GELU(), nn.Linear(dim * mlp_ratio, dim)
        )

    def forward(self, t: torch.Tensor, hw: tuple[int, int]) -> torch.Tensor:
        q = self.norm1(t)
        kv = q
        if self.pool > 1:
            n, _, c = q.shape
            m = F.avg_pool2d(q.transpose(1, 2).reshape(n, c, *hw), self.pool, ceil_mode=True)
            kv = self.norm_kv(self.reduce(m.flatten(2).transpose(1, 2)))
        t = t + self.attn(q, kv, kv, need_weights=False)[0]
        return t + self.mlp(self.norm2(t))


class _TfStage(nn.Module):
    """A stride-2 patch embedding (3x3 convolution) and transformer blocks on its tokens."""

    def __init__(
        self, cin: int, dim: int, depth: int, heads: int, mlp_ratio: int, pool: int
    ) -> None:
        super().__init__()
        self.embed = nn.Sequential(nn.Conv2d(cin, dim, 3, stride=2, padding=1), _gn(dim))
        self.blocks = nn.ModuleList(_TfBlock(dim, heads, mlp_ratio, pool) for _ in range(depth))
        self.norm = nn.LayerNorm(dim)

    def run(self, t: torch.Tensor, hw: tuple[int, int]) -> torch.Tensor:
        for b in self.blocks:
            t = b(t, hw)
        return self.norm(t)

    def blocks_on(self, y: torch.Tensor) -> torch.Tensor:
        """The blocks on an embedded map (N, C, h, w) -> (N, C, h, w)."""
        n, c, h, w = y.shape
        return self.run(_tokens(y), (h, w)).transpose(1, 2).reshape(n, c, h, w)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks_on(self.embed(x))


class _HierStream(nn.Module):
    """One direction, kind ``hier_tf``: two convolutional levels, three transformer stages,
    the U-Net's convolutional decoder."""

    def __init__(self, cfg: HeadConfig) -> None:
        super().__init__()
        ws = cfg.widths
        self.stem = _Block(3, ws[0])
        self.down = nn.Sequential(
            nn.Conv2d(ws[0], ws[1], 3, stride=2, padding=1), _Block(ws[1], ws[1])
        )
        heads = (*HIER_HEADS, cfg.attn_heads)
        self.stages = nn.ModuleList(
            _TfStage(ws[i + 1], ws[i + 2], HIER_DEPTHS[i], heads[i], cfg.mlp_ratio, HIER_POOL[i])
            for i in range(3)
        )
        self.up = nn.ModuleList(
            _Block(ws[i + 1] + ws[i], ws[i]) for i in reversed(range(len(ws) - 1))
        )
        self.out = nn.Conv2d(ws[0], 1, 1)
        nn.init.constant_(self.out.bias, -2.0)

    def down_path(self, x: torch.Tensor) -> list[torch.Tensor]:
        """The finer levels, then the embedded (not yet attended) coarsest map (last)."""
        skips = [self.stem(x)]
        skips.append(self.down(skips[-1]))
        skips.append(self.stages[0](skips[-1]))
        skips.append(self.stages[1](skips[-1]))
        skips.append(self.stages[2].embed(skips[-1]))
        return skips

    def mid(self, y: torch.Tensor) -> torch.Tensor:
        return self.stages[2].blocks_on(y)

    def mid_pair(
        self, ya: torch.Tensor, yb: torch.Tensor, role: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # the coarsest stage does not pool (HIER_POOL[2] == 1), so the grid is not needed
        return _split_pair(self.stages[2].run(_pair_tokens(ya, yb, role), ya.shape[-2:]), ya)

    up_path = _Stream.up_path

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = self.down_path(x)
        y = self.mid(skips.pop())
        return self.up_path(y, skips)


def encode(disp: torch.Tensor, cert: torch.Tensor) -> torch.Tensor:
    """(N, H, W, 2) normalized displacement + (N, H, W) certainty -> (N, 3, H, W) input."""
    d = disp * REFPX
    d = torch.sign(d) * torch.log1p(d.abs())
    return torch.cat([d.permute(0, 3, 1, 2), cert[:, None]], dim=1)


class ScorerHead(nn.Module):
    def __init__(self, cfg: HeadConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or HeadConfig()
        # shared by both directions; built first, so its initial weights at a given seed
        # are the same in every arm
        self.stream = _HierStream(self.cfg) if self.cfg.kind == "hier_tf" else _Stream(self.cfg)
        if self.cfg.arm == "FUSE":
            self.role = nn.Parameter(torch.zeros(2, self.cfg.widths[-1]))
            nn.init.normal_(self.role, std=0.02)

    def uses(self, direction: str) -> bool:
        return direction in ARM_DIRECTIONS[self.cfg.arm]

    def forward(
        self,
        disp_ab: torch.Tensor,
        cert_ab: torch.Tensor,
        disp_ba: torch.Tensor,
        cert_ba: torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Logits (N, H, W) per direction; None for a direction the arm does not use.
        A direction the arm does not use is not read at all."""
        if self.cfg.arm == "FUSE":
            sa = self.stream.down_path(encode(disp_ab, cert_ab))
            sb = self.stream.down_path(encode(disp_ba, cert_ba))
            ya, yb = self.stream.mid_pair(sa.pop(), sb.pop(), self.role)
            return self.stream.up_path(ya, sa)[:, 0], self.stream.up_path(yb, sb)[:, 0]
        out_ab = self.stream(encode(disp_ab, cert_ab))[:, 0] if self.uses("ab") else None
        out_ba = self.stream(encode(disp_ba, cert_ba))[:, 0] if self.uses("ba") else None
        return out_ab, out_ba


def n_parameters(head: nn.Module) -> int:
    return sum(p.numel() for p in head.parameters())


@dataclass
class HeadCheckpoint:
    head: ScorerHead
    matcher: str
    meta: dict[str, Any] = field(default_factory=dict)


def save_head(
    path: Path, head: ScorerHead, matcher: str, meta: dict[str, Any] | None = None
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu() for k, v in head.state_dict().items()}
    torch.save(
        {
            "format": FORMAT,
            "config": asdict(head.cfg),
            "matcher": matcher,
            "state_dict": state,
            "meta": dict(meta or {}),
        },
        path,
    )


def load_head(path: Path, device: str = "cpu") -> HeadCheckpoint:
    """Load a head checkpoint; FileNotFoundError if absent, ValueError if not a head."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"scorer head not found: {path}")
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(ck, dict) or ck.get("format") != FORMAT:
        raise ValueError(f"{path} is not a scorer head checkpoint ({FORMAT})")
    cfg = dict(ck["config"])
    cfg["widths"] = tuple(cfg["widths"])
    head = ScorerHead(HeadConfig(**cfg))
    head.load_state_dict(ck["state_dict"], strict=True)
    head.to(device).eval()
    return HeadCheckpoint(head=head, matcher=str(ck["matcher"]), meta=dict(ck.get("meta", {})))


def maps_to_tensors(maps: dict[str, np.ndarray], device: str) -> list[torch.Tensor]:
    """The four maps of one pair as batch-of-one float32 tensors, in forward() order."""
    return [
        torch.from_numpy(np.ascontiguousarray(maps[k], dtype=np.float32))[None].to(device)
        for k in ("disp_ab", "cert_ab", "disp_ba", "cert_ba")
    ]


@torch.no_grad()
def probabilities(
    head: ScorerHead, maps: dict[str, np.ndarray], device: str = "cpu"
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Per-cell violation probabilities of one pair, per direction (None if unused)."""
    la, lb = head(*maps_to_tensors(maps, device))
    pa = torch.sigmoid(la)[0].float().cpu().numpy() if la is not None else None
    pb = torch.sigmoid(lb)[0].float().cpu().numpy() if lb is not None else None
    return pa, pb


def score_maps(head: ScorerHead, maps: dict[str, np.ndarray], device: str = "cpu") -> ScorerReadout:
    """The scorer's readout of one pair from its maps."""
    pa, pb = probabilities(head, maps, device)
    return readout(maps, pa, pb, arm=head.cfg.arm, cut=head.cfg.cut)
