"""FreqProto-OW model architecture: frozen backbone + 2D-FFT branch +
cross-gated residual fusion adapter + fixed Simplex ETF prototypes +
training-free patch-token prototype similarity XAI.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .etf_prototypes import generate_simplex_etf
from .frequency_features import RadialSpectralExtractor


class _DSConvBlock(nn.Module):
    """Lightweight depthwise-separable conv block for CPU verification."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 2) -> None:
        super().__init__()
        self.dw = nn.Conv2d(in_ch, in_ch, kernel_size=3, stride=stride, padding=1, groups=in_ch, bias=False)
        self.pw = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.pw(self.dw(x))))


class LightweightCPUConvBackbone(nn.Module):
    """Fast self-contained backbone returning global embedding and spatial patch tokens.

    Used strictly for CPU unit tests and end-to-end smoke verification without
    downloading external pretrained weights.
    """

    def __init__(self, embed_dim: int = 128) -> None:
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
        )
        self.block1 = _DSConvBlock(32, 64, stride=2)
        self.block2 = _DSConvBlock(64, embed_dim, stride=2)

    def forward_features(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, Tuple[int, int]]:
        h = self.block2(self.block1(self.stem(x)))  # [B, D, H_p, W_p]
        bsz, dim, hp, wp = h.shape
        patch_tokens = h.flatten(2).transpose(1, 2).contiguous()  # [B, P, D]
        global_emb = patch_tokens.mean(dim=1)  # [B, D]
        return global_emb, patch_tokens, (hp, wp)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_features(x)[0]


class BackboneWrapper(nn.Module):
    """Unified frozen backbone loader supporting CPU tiny CNN and GPU foundation models."""

    def __init__(
        self,
        name: str = "cpu_tiny",
        pretrained: bool = True,
        freeze: bool = True,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.name = name
        self.freeze = freeze

        if name == "cpu_tiny":
            torch.manual_seed(int(seed))
            self.backbone = LightweightCPUConvBackbone(embed_dim=128)
            self.embed_dim = 128
            self.kind = "cpu_tiny"
        elif name == "dinov2_vits14":
            self.backbone = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", pretrained=pretrained)
            self.embed_dim = 384
            self.kind = "dinov2"
        elif name in ("resnet18", "resnet50"):
            import torchvision.models as tvm

            weights = "DEFAULT" if pretrained else None
            base = getattr(tvm, name)(weights=weights)
            self.embed_dim = base.fc.in_features
            self.backbone = nn.Sequential(*list(base.children())[:-2])  # spatial map
            self.kind = "cnn"
        elif name == "vit_small_patch16_224":
            import timm

            self.backbone = timm.create_model("vit_small_patch16_224", pretrained=pretrained, num_classes=0)
            self.embed_dim = self.backbone.num_features
            self.kind = "timm_vit"
        else:
            raise ValueError(f"Unsupported backbone: {name}")

        if self.freeze:
            for p in self.backbone.parameters():
                p.requires_grad = False
            self.backbone.eval()

    def train(self, mode: bool = True) -> "BackboneWrapper":
        super().train(mode)
        if self.freeze:
            self.backbone.eval()
        return self

    def forward_features(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, Tuple[int, int]]:
        ctx = torch.no_grad() if self.freeze else torch.enable_grad()
        with ctx:
            if self.kind == "cpu_tiny":
                return self.backbone.forward_features(x)
            if self.kind == "dinov2":
                out = self.backbone.forward_features(x)
                global_emb = out["x_norm_clstoken"]
                patch_tokens = out["x_norm_patchtokens"]
                n_patches = patch_tokens.shape[1]
                side = int(round(math.sqrt(n_patches)))
                return global_emb, patch_tokens, (side, side)
            if self.kind == "cnn":
                fmap = self.backbone(x)
                bsz, dim, hp, wp = fmap.shape
                patch_tokens = fmap.flatten(2).transpose(1, 2).contiguous()
                global_emb = patch_tokens.mean(dim=1)
                return global_emb, patch_tokens, (hp, wp)
            # timm ViT
            tokens = self.backbone.forward_features(x)
            global_emb = tokens[:, 0]
            patch_tokens = tokens[:, 1:]
            side = int(round(math.sqrt(patch_tokens.shape[1])))
            return global_emb, patch_tokens, (side, side)


class CrossGatedFusionAdapter(nn.Module):
    """Lightweight dual-domain spatial + frequency adapter (< 1M trainable params).

    Supports ablation modes:
        - "dual": gated fusion of spatial and 2D-FFT branches
        - "spatial_only": spatial branch only
        - "freq_only": 2D-FFT spectral branch only
    """

    def __init__(
        self,
        spatial_dim: int,
        freq_dim: int = 28,
        embed_dim: int = 128,
        hidden_dim: int = 192,
        dropout: float = 0.15,
        mode: str = "dual",
    ) -> None:
        super().__init__()
        if mode not in ("dual", "spatial_only", "freq_only"):
            raise ValueError(f"Invalid adapter mode: {mode}")
        self.spatial_dim = int(spatial_dim)
        self.freq_dim = int(freq_dim)
        self.embed_dim = int(embed_dim)
        self.mode = mode

        self.spatial_proj = nn.Sequential(
            nn.LayerNorm(self.spatial_dim),
            nn.Linear(self.spatial_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, self.embed_dim),
        )
        self.freq_proj = nn.Sequential(
            nn.LayerNorm(self.freq_dim),
            nn.Linear(self.freq_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, self.embed_dim),
        )
        self.gate_net = nn.Sequential(
            nn.Linear(self.embed_dim * 2, self.embed_dim),
            nn.Sigmoid(),
        )
        self.residual_proj = nn.Sequential(
            nn.LayerNorm(self.embed_dim),
            nn.Linear(self.embed_dim, self.embed_dim),
        )

    def count_trainable_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(
        self, v_spatial: torch.Tensor, v_freq: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.mode == "spatial_only":
            h_s = self.spatial_proj(v_spatial)
            gate = torch.ones_like(h_s)
            fused = h_s
        elif self.mode == "freq_only":
            h_f = self.freq_proj(v_freq)
            gate = torch.zeros_like(h_f)
            fused = h_f
        else:
            h_s = self.spatial_proj(v_spatial)
            h_f = self.freq_proj(v_freq)
            gate = self.gate_net(torch.cat([h_s, h_f], dim=1))
            fused = gate * h_s + (1.0 - gate) * h_f

        out = fused + self.residual_proj(fused)
        z = F.normalize(out, p=2, dim=1)
        return z, gate


class FreqProtoOWModel(nn.Module):
    """Complete FreqProto-OW model wrapping frozen backbone, 2D-FFT extractor,
    cross-gated adapter, and fixed Simplex ETF prototypes (or learnable linear head).
    """

    def __init__(
        self,
        num_classes: int,
        backbone_name: str = "cpu_tiny",
        embed_dim: int = 128,
        mode: str = "dual",
        use_etf: bool = True,
        pretrained: bool = True,
        freeze_backbone: bool = True,
        seed: int = 42,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.embed_dim = int(embed_dim)
        self.use_etf = bool(use_etf)

        self.backbone = BackboneWrapper(
            name=backbone_name,
            pretrained=pretrained,
            freeze=freeze_backbone,
            seed=seed,
        )
        self.freq_extractor = RadialSpectralExtractor(num_radial_bins=16, num_angle_bins=8)
        self.adapter = CrossGatedFusionAdapter(
            spatial_dim=self.backbone.embed_dim,
            freq_dim=self.freq_extractor.out_dim,
            embed_dim=embed_dim,
            dropout=dropout,
            mode=mode,
        )

        if self.use_etf:
            etf = generate_simplex_etf(num_classes=num_classes, feat_dim=embed_dim, seed=seed)
            self.register_buffer("prototypes", etf)
            self.linear_head = None
        else:
            self.register_buffer("prototypes", torch.empty(0))
            self.linear_head = nn.Linear(embed_dim, num_classes)

    def count_trainable_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward_from_features(
        self,
        v_spatial: torch.Tensor,
        v_freq: torch.Tensor,
        logit_scale: float = 10.0,
    ) -> Dict[str, torch.Tensor]:
        z, gate = self.adapter(v_spatial, v_freq)
        if self.use_etf:
            cos_sim = z @ F.normalize(self.prototypes, p=2, dim=1).T
            logits = cos_sim * logit_scale
        else:
            cos_sim = z @ F.normalize(self.linear_head.weight, p=2, dim=1).T
            logits = self.linear_head(z)
        return {"embeddings": z, "logits": logits, "cos_sim": cos_sim, "gate": gate}

    def forward(self, x: torch.Tensor, logit_scale: float = 10.0) -> Dict[str, torch.Tensor]:
        v_spatial, _, _ = self.backbone.forward_features(x)
        v_freq = self.freq_extractor(x)
        return self.forward_from_features(v_spatial, v_freq, logit_scale=logit_scale)

    @torch.no_grad()
    def compute_patch_heatmap(
        self,
        images: torch.Tensor,
        target_class: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Training-free patch-token prototype similarity localization heatmap.

        Returns:
            heatmaps: [B, H, W] normalized to [0, 1]
            preds: [B] predicted class indices
        """
        was_training = self.training
        self.eval()

        v_spatial, patch_tokens, (hp, wp) = self.backbone.forward_features(images)
        v_freq = self.freq_extractor(images)
        out = self.forward_from_features(v_spatial, v_freq)
        preds = out["logits"].argmax(dim=1)
        chosen = preds if target_class is None else target_class

        bsz, n_patches, d_s = patch_tokens.shape
        proj_patches = self.adapter.spatial_proj(patch_tokens.reshape(bsz * n_patches, d_s))
        proj_patches = proj_patches.reshape(bsz, n_patches, self.embed_dim)
        proj_patches = F.normalize(proj_patches, p=2, dim=-1)

        if self.use_etf:
            all_protos = F.normalize(self.prototypes, p=2, dim=1)
        else:
            all_protos = F.normalize(self.linear_head.weight, p=2, dim=1)

        target_protos = all_protos[chosen]  # [B, D]
        sim = torch.bmm(proj_patches, target_protos.unsqueeze(-1)).squeeze(-1)  # [B, P]
        sim = F.relu(sim).reshape(bsz, 1, hp, wp)

        heatmaps = F.interpolate(
            sim, size=images.shape[-2:], mode="bilinear", align_corners=False
        ).squeeze(1)

        # Min-max normalize each heatmap safely
        h_min = heatmaps.flatten(1).min(dim=1).values.view(bsz, 1, 1)
        h_max = heatmaps.flatten(1).max(dim=1).values.view(bsz, 1, 1)
        heatmaps = (heatmaps - h_min) / (h_max - h_min).clamp_min(1e-6)

        if was_training:
            self.train()
        return heatmaps, preds
