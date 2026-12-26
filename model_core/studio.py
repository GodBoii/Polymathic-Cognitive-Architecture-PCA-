"""Scaled unified PCA with visual abstraction, episodic retrieval and latent flow."""
import torch
from torch import nn
from torch.nn import functional as F

from model_core.config import ModelConfig
from model_core.unified import Geometry, UnifiedPCA


class ImageFlow(nn.Module):
    """64x64 RGB -> 8x8x8 bottleneck. Integrate a conditional velocity from noise."""
    def __init__(self, width):
        super().__init__()
        self.compress = nn.Sequential(nn.Conv2d(3, 32, 4, 2, 1), nn.SiLU(),
                                      nn.Conv2d(32, 64, 4, 2, 1), nn.SiLU(),
                                      nn.Conv2d(64, 8, 4, 2, 1), nn.Tanh())
        self.expand = nn.Sequential(nn.ConvTranspose2d(8, 64, 4, 2, 1), nn.SiLU(),
                                    nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.SiLU(),
                                    nn.ConvTranspose2d(32, 3, 4, 2, 1), nn.Tanh())
        self.context = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 512))
        self.velocity = nn.Sequential(nn.Conv2d(17, 128, 3, padding=1), nn.SiLU(),
                                      nn.Conv2d(128, 128, 3, padding=1), nn.SiLU(),
                                      nn.Conv2d(128, 8, 3, padding=1))

    def speed(self, x, t, context):
        return self.velocity(torch.cat([x, context, t.expand_as(x[:, :1])], 1))

    def losses(self, image, z):
        code = self.compress(image)
        reconstruction = F.l1_loss(self.expand(code).float(), image)
        target = code.detach().float()
        noise = torch.randn_like(target)
        t = torch.rand(len(z), 1, 1, 1, device=z.device)
        context = self.context(z.mean(1)).reshape_as(target)
        prediction = self.speed(noise.lerp(target, t), t, context)
        return reconstruction, F.mse_loss(prediction.float(), target - noise)

    @torch.no_grad()
    def sample(self, z, steps=24):
        if steps < 1:
            raise ValueError("Positive integration steps required")
        context = self.context(z.mean(1)).reshape(-1, 8, 8, 8)
        x = torch.randn_like(context)
        for i in range(steps):
            t = x.new_full((len(x), 1, 1, 1), i / steps)
            x = x + self.speed(x, t, context) / steps
        return self.expand(x)


class StudioPCA(UnifiedPCA):
    def __init__(self, width=384, layers=8, slots=512):
        cfg = ModelConfig(architecture_kind="multimodal_pca", d_model=width, n_layers=layers,
                          n_heads=8, n_kv_heads=2, ffn_dim=width * 8 // 3,
                          vocab_size=260, max_seq_len=256, imagination_heads=8,
                          imagination_num_latents=32, imagination_steps=1,
                          image_patch_size=8, video_patch_size=8, audio_patch_size=32)
        super().__init__(cfg, Geometry(side=64))
        self.flow = ImageFlow(width)
        self.project = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 128))
        self.recall = nn.Linear(128, width, bias=False)
        self.register_buffer("keys", torch.zeros(slots, 128))
        self.register_buffer("values", torch.zeros(slots, 128))
        self.register_buffer("ids", torch.full((slots,), -1, dtype=torch.long))
        self.register_buffer("cursor", torch.zeros((), dtype=torch.long))

    def features(self, z):
        return F.normalize(self.project(z.mean(1)).float(), dim=-1)

    @torch.no_grad()
    def remember(self, keys, values, ids):
        if len(ids) > len(self.ids):
            raise ValueError("Memory update exceeds capacity")
        indices = (self.cursor + torch.arange(len(ids), device=ids.device)) % len(self.ids)
        self.keys[indices] = keys
        self.values[indices] = values
        self.ids[indices] = ids
        self.cursor.add_(len(ids)).remainder_(len(self.ids))

    def retrieve(self, z, ids):
        # Ignore every previous observation of this exact image during training.
        valid = (self.ids >= 0) & (ids[:, None] != self.ids)
        scores = self.features(z) @ self.keys.T
        weights = (scores.float() * 12).masked_fill(~valid, -1e9).softmax(1) * valid
        return z + 0.1 * self.recall(weights @ self.values)[:, None]

    def language(self, z, target):
        scores = self._decode_text(target[:, :-1], z, target[:, :-1].eq(3))
        return F.cross_entropy(scores.transpose(1, 2), target[:, 1:], ignore_index=3)

    def forward(self, image, caption, prefix, continuation, ids, detail=None, groups=None):
        visual = self.encode(image=image)
        language = self.encode(text=caption, mask=caption.ne(3))
        vi, tx = self.features(visual), self.features(language)
        # Random noisy view, without field names or hand-separated attributes.
        view = (image + 0.06 * torch.randn_like(image)).clamp(-1, 1)
        augmented = self.features(self.encode(image=view))
        labels = torch.arange(len(image), device=image.device)
        logits = vi @ tx.T / 0.1
        align = (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2
        invariant = F.cross_entropy(vi @ augmented.T / 0.1, labels)
        prose = self.encode(text=prefix, mask=prefix.ne(3))
        reconstruction, flow = self.flow.losses(image, language)
        metrics = dict(caption=self.language(self.retrieve(visual, ids), caption),
                       prose=self.language(prose, continuation),
                       image=F.mse_loss(self.media(language, "image").float(), image),
                       align=align, invariant=invariant, codec=reconstruction, flow=flow)
        loss = (metrics["caption"] + metrics["prose"] + metrics["image"] + reconstruction
                + flow + 0.15 * (align + invariant))
        if detail is not None:
            from model_core.grounding import grounded_losses
            extra = grounded_losses(self, visual, vi, tx, caption, detail, groups)
            metrics.update(extra)
            loss = loss + 0.35 * extra["semantic"] + 0.2 * extra["detailed"] + 0.8 * extra["ranked"] + 0.5 * extra["describe"]
        return loss, metrics, (vi.detach(), tx.detach(), ids)
