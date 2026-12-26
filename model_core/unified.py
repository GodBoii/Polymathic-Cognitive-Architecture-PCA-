"""Native cross-modal PCA. Media tensors use [-1, 1], channels first."""
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from model_core.config import ModelConfig
from model_core.multimodal_model import MultimodalPCAModel


@dataclass(frozen=True)
class Geometry:
    side: int = 8
    samples: int = 1024
    frames: int = 4


class UnifiedPCA(MultimodalPCAModel):
    """One workspace. Independent spatial/temporal queries read every output patch."""

    def __init__(self, cfg: ModelConfig, geometry: Geometry = Geometry()):
        super().__init__(cfg)
        self.geometry = geometry
        g = geometry
        if min(g.side, g.frames, g.samples) <= 0 or g.frames > cfg.max_video_frames:
            raise ValueError("Invalid media geometry")
        self.shapes = {
            "image": (cfg.image_channels, g.side, g.side),
            "audio": (cfg.audio_channels, g.samples),
            "video": (g.frames, cfg.video_channels, g.side, g.side),
        }
        self.queries = nn.ParameterDict()
        for name in self.shapes:
            patch = getattr(cfg, name + "_patch_size")
            size = g.samples if name == "audio" else g.side
            if size % patch:
                raise ValueError(f"{name} size must be divisible by patch size")
            count = size // patch if name == "audio" else (size // patch) ** 2
            if name == "video":
                count *= g.frames
            if count > min(cfg.max_seq_len, getattr(cfg, f"multimodal_max_{name}_patches")):
                raise ValueError(f"{name} exceeds input patch budget")
            self.queries[name] = nn.Parameter(torch.randn(count, cfg.d_model) * 0.1)
        self.read = nn.MultiheadAttention(cfg.d_model, cfg.n_heads, batch_first=True)
        self.render = nn.Sequential(nn.LayerNorm(cfg.d_model),
                                    nn.Linear(cfg.d_model, 2 * cfg.d_model),
                                    nn.GELU(), nn.Linear(2 * cfg.d_model, cfg.d_model))

    def encode(self, *, text=None, image=None, audio=None, video=None, mask=None):
        for key, x in (("image", image), ("audio", audio), ("video", video)):
            if x is not None and tuple(x.shape[1:]) != self.shapes[key]:
                raise ValueError(f"Expected {key} batch with shape {self.shapes[key]}")
        if mask is not None and (text is None or mask.shape != text.shape):
            raise ValueError("Text mask must match text")
        x, padding = self._encode_sources(text, image, audio, video, mask, {})
        if not x.size(1) or padding.all(1).any():
            raise ValueError("Empty source")
        return self._run_latents(self._run_encoder(x, padding), padding)[0]

    def media(self, z, name):
        batch = z.size(0)
        q = self.queries[name].expand(batch, -1, -1)
        x = q + self.read(q, z, z, need_weights=False)[0]
        patches = getattr(self, name + "_head")(x + self.render(x)).tanh()
        shape = self.shapes[name]
        if name == "audio":
            return patches.reshape(batch, -1, shape[0], self.cfg.audio_patch_size).transpose(1, 2).reshape(batch, *shape)
        p = getattr(self.cfg, name + "_patch_size")
        grid = self.geometry.side // p
        tiles = patches.reshape(-1, grid, grid, shape[-3], p, p)
        return tiles.permute(0, 3, 1, 4, 2, 5).reshape(batch, *shape)

    def forward(self, sources, targets):
        """Targets are separate from sources. Text includes BOS/EOS and right padding."""
        if not targets:
            raise ValueError("Missing training targets")
        z = self.encode(**sources)
        losses = {}
        for name, y in targets.items():
            if name == "text":
                if y.ndim != 2 or y.size(1) < 2 or (y[:, 1:] == self.cfg.pad_token_id).all():
                    raise ValueError("Missing text labels")
                scores = self._decode_text(y[:, :-1], z, y[:, :-1] == self.cfg.pad_token_id)
                losses[name] = F.cross_entropy(scores.transpose(1, 2), y[:, 1:],
                                               ignore_index=self.cfg.pad_token_id)
            else:
                if name not in self.shapes or tuple(y.shape) != (z.size(0), *self.shapes[name]):
                    raise ValueError(f"Invalid {name} target")
                losses[name] = F.mse_loss(self.media(z, name), y)
        return losses

    @torch.no_grad()
    def generate(self, sources, outputs, length=32):
        z = self.encode(**sources)
        result = {key: self.media(z, key) for key in outputs if key != "text"}
        if "text" in outputs:
            ids = torch.full((z.size(0), 1), self.cfg.bos_token_id, device=z.device)
            done = torch.zeros(z.size(0), dtype=torch.bool, device=z.device)
            for _ in range(min(length, self.cfg.max_seq_len - 1)):
                token = self._decode_text(ids, z, None)[:, -1].argmax(-1)
                token[done] = self.cfg.pad_token_id
                ids = torch.cat((ids, token[:, None]), 1)
                done |= token == self.cfg.eos_token_id
                if done.all():
                    break
            result["text"] = ids
        return result
