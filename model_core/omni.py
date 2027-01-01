"""Object-aware extension of StudioPCA. The old 64-pixel and byte paths remain callable."""
from itertools import permutations

import torch
from torch import nn
from torch.nn import functional as F

from model_core.studio import StudioPCA


def assign(logits, boxes, target):
    """Exact four-slot bipartite assignment. Column zero denotes empty."""
    classes = target[:, :, 0].long()
    with torch.no_grad():
        distance = torch.cdist(boxes.float(), target[:, :, 1:].float(), p=1)
        costs = -logits.float().log_softmax(2).gather(2, classes[:, None].expand(-1, 4, -1))
        costs = costs + 5 * distance * (classes[:, None] != 0)
        perms = torch.tensor(list(permutations(range(4))), device=boxes.device)
        row = torch.arange(4, device=boxes.device)
        best = costs[:, row, perms].sum(2).argmin(1)
        return target.gather(1, perms[best, :, None].expand(-1, -1, 5))


class ObjectReader(nn.Module):
    def __init__(self, width, pretrained):
        super().__init__()
        from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small
        weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        self.backbone = mobilenet_v3_small(weights=weights).features.requires_grad_(False)
        self.register_buffer("mean", torch.tensor([.485, .456, .406])[None, :, None, None])
        self.register_buffer("std", torch.tensor([.229, .224, .225])[None, :, None, None])
        self.project = nn.Sequential(nn.LayerNorm(624), nn.Linear(624, width))
        self.spatial = nn.Parameter(torch.randn(1, 64, width) * .04)
        self.seeds = nn.Parameter(torch.randn(1, 4, width) * .1)
        self.read = nn.TransformerDecoderLayer(width, 8, width * 2, dropout=0,
                                              batch_first=True, norm_first=True)
        self.classes = nn.Linear(width, 81)
        self.box = nn.Sequential(nn.Linear(width, 128), nn.SiLU(), nn.Linear(128, 4))
        self.norm = nn.LayerNorm(width)
        self.presence = nn.Linear(width, 80)

    def forward(self, image, return_patches=False):
        if image.shape[1:] != (3, 128, 128):
            raise ValueError("Expected 128x128 RGB scenes")
        self.backbone.eval()
        with torch.set_grad_enabled(torch.is_grad_enabled() and any(p.requires_grad for p in self.backbone.parameters())):
            x = ((image + 1) / 2 - self.mean) / self.std
            for i, layer in enumerate(self.backbone):
                x = layer(x)
                if i == 8:
                    local = x
            pyramid = torch.cat((local, F.interpolate(x, size=8, mode="bilinear")), 1)
        patches = self.project(pyramid.flatten(2).transpose(1, 2)) + self.spatial
        slots = self.norm(self.read(self.seeds.expand(len(image), -1, -1), patches))
        if return_patches:
            return slots, patches
        return slots, self.classes(slots), self.box(slots).sigmoid(), self.presence(patches.mean(1))


class Omni(StudioPCA):
    def __init__(self, width=384, layers=8, pretrained=False):
        super().__init__(width, layers)
        self.objects = ObjectReader(width, pretrained)
        self.up = nn.Sequential(nn.Conv2d(3, 32, 3, padding=1), nn.SiLU(),
                                nn.Conv2d(32, 12, 3, padding=1), nn.PixelShuffle(2))
        self.pieces = nn.Embedding(4096, width)
        nn.init.normal_(self.pieces.weight, std=.02)
        self.speech = nn.Sequential(nn.Conv1d(129, 128, 5, padding=2), nn.GroupNorm(8, 128), nn.GELU(),
                                    nn.Conv1d(128, width, 5, stride=2, padding=2), nn.GELU())
        self.speech_class = nn.Linear(width, 10)
        self.sound = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 192), nn.GELU(),
                                   nn.Linear(192, 129 * 49))
        self.motion = nn.Sequential(nn.Conv3d(3, 32, (2, 5, 5), stride=(1, 2, 2)),
                                    nn.GroupNorm(4, 32), nn.GELU(),
                                    nn.Conv3d(32, 64, (2, 3, 3), stride=(1, 2, 2)), nn.GELU(),
                                    nn.AdaptiveAvgPool3d((2, 3, 3)))
        self.motion_project = nn.Linear(64, width)
        self.action = nn.Linear(width, 10)
        self.temporal = nn.Linear(width, 2)
        self.register_buffer("window", torch.hann_window(256))

    def pool(self, features, modality):
        x = self._add_positions_and_modality(features, modality)
        return self._run_latents(self._run_encoder(x, None), None)[0]

    def scene(self, image):
        slots, logits, boxes, presence = self.objects(image)
        low = F.avg_pool2d(image, 2)
        features = torch.cat((slots, self._encode_image(low)), 1)
        z = self._run_latents(self._run_encoder(features, None), None)[0]
        return z, logits, boxes, presence

    def high_resolution(self, language):
        low = self.media(language, "image")
        return (F.interpolate(low, scale_factor=2, mode="bilinear") + .15 * self.up(low)).clamp(-1, 1)

    def object_losses(self, image, target, caption):
        z, logits, boxes, presence = self.scene(image)
        matched = assign(logits, boxes, target)
        labels = matched[:, :, 0].long()
        valid = labels.ne(0)
        loc = ((boxes - matched[:, :, 1:]).abs().sum(2) * valid).sum() / valid.sum().clamp_min(1)
        hot = F.one_hot(labels, 81).amax(1)[:, 1:].float()
        language = self.encode(text=caption, mask=caption.ne(3))
        scores = self.features(z) @ self.features(language).T / .08
        ids = torch.arange(len(image), device=image.device)
        return dict(category=F.cross_entropy(logits.transpose(1, 2), labels),
                    position=4 * loc, presence=F.binary_cross_entropy_with_logits(
                        presence, hot, pos_weight=hot.new_full((80,), 8)),
                    description=.6 * self.language(z, caption),
                    align=.15 * (F.cross_entropy(scores, ids) + F.cross_entropy(scores.T, ids)),
                    pixels=F.l1_loss(self.high_resolution(language).float(), image))

    def piece_logits(self, ids, context=None):
        if not 1 <= ids.size(1) <= 256:
            raise ValueError("Invalid language context")
        x = self._add_positions_and_modality(self.pieces(ids), 0)
        # Never encode the target as bidirectional context.
        memory = self.latent_seed.expand(len(ids), -1, -1) if context is None else context
        for layer in self.decoder:
            x = layer(x, memory, None, None)
        return F.linear(self.final_norm(x), self.pieces.weight)

    def spectrum(self, wave):
        if wave.shape[1:] != (6144,):
            raise ValueError("Expected 6144 samples")
        return torch.stft(wave.float(), 256, 128, window=self.window,
                          return_complex=True).abs().log1p()

    def audio_state(self, spec):
        return self.pool(self.speech(spec).transpose(1, 2), 2)

    def sound_spectrum(self, text):
        z = self.encode(text=text, mask=text.ne(3))
        return F.softplus(self.sound(z.mean(1)).view(-1, 129, 49))

    def audio_losses(self, wave, labels, text):
        spec = self.spectrum(wave)
        z = self.audio_state(spec)
        generated = self.sound_spectrum(text)
        return dict(digit=F.cross_entropy(self.speech_class(z.mean(1)), labels),
                    transcript=.4 * self.language(z, text),
                    spectrum=F.mse_loss(generated.float(), spec))

    def video_state(self, frames):
        if frames.shape[1:] != (4, 3, 64, 64):
            raise ValueError("Expected four RGB frames")
        delta = (frames - frames[:, :1]).transpose(1, 2)
        movement = self.motion_project(self.motion(delta).flatten(2).transpose(1, 2))
        tokens = torch.cat([movement, self._encode_video(frames)], dim=1)
        return self._run_latents(self._run_encoder(tokens, None), None)[0]

    def video_losses(self, frames, labels, text):
        reverse = torch.arange(len(frames), device=frames.device) % 2
        order = torch.where(reverse[:, None, None, None, None].bool(), frames.flip(1), frames)
        z = self.video_state(order)
        language = self.encode(text=text, mask=text.ne(3))
        predicted = self.media(language, "video")
        return dict(action=F.cross_entropy(self.action(z.mean(1)), labels),
                    order=.25 * F.cross_entropy(self.temporal(z.mean(1)), reverse),
                    caption=.4 * self.language(z, text),
                    frames=F.l1_loss(predicted.float(), frames),
                    motion=F.l1_loss(predicted.float().diff(dim=1), frames.diff(dim=1)))

    def task(self, kind, batch):
        if kind == "scene":
            return self.object_losses(*batch)
        if kind == "speech":
            return self.audio_losses(*batch)
        if kind == "video":
            return self.video_losses(*batch)
        if kind == "language":
            scores = self.piece_logits(batch[:, :-1])
            return dict(subword=F.cross_entropy(scores.transpose(1, 2), batch[:, 1:]))
        if kind == "replay":
            loss, _, memory = self(*batch)
            return dict(replay=loss), memory
        raise ValueError(kind)
