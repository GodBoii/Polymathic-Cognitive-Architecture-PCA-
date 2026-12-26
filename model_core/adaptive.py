"""Fine-tune Omni with region refinement, conditional latent flow and aligned speech."""
import torch
from torch import nn
from torch.nn import functional as F

from model_core.omni import Omni, assign


def giou(boxes, target):
    def edges(b):
        return b[..., :2] - b[..., 2:] / 2, b[..., :2] + b[..., 2:] / 2
    a, b = edges(boxes.float())
    c, d = edges(target.float())
    inter = (torch.minimum(b, d) - torch.maximum(a, c)).clamp_min(0).prod(-1)
    union = (b-a).prod(-1) + (d-c).prod(-1) - inter
    enclosing = (torch.maximum(b, d) - torch.minimum(a, c)).prod(-1)
    return inter / union.clamp_min(1e-7) - (enclosing-union) / enclosing.clamp_min(1e-7)


class RegionHead(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.key = nn.Linear(width, 64)
        self.query = nn.Linear(width, 64)
        self.delta = nn.Sequential(nn.LayerNorm(width*2+4), nn.Linear(width*2+4, 128),
                                   nn.SiLU(), nn.Linear(128, 4))
        nn.init.zeros_(self.delta[-1].weight)
        nn.init.zeros_(self.delta[-1].bias)
        axis = (torch.arange(8) + .5) / 8
        self.register_buffer("xy", torch.cartesian_prod(axis, axis).flip(1))

    def forward(self, slots, patches, prior):
        weights = (self.query(slots) @ self.key(patches).transpose(1, 2) / 8).float().softmax(2)
        stats = torch.cat((slots, weights @ patches, weights @ self.xy, prior[..., 2:]), -1)
        boxes = (torch.logit(prior.float(), eps=1e-4) + self.delta(stats)).sigmoid()
        return boxes, weights


class SpaceTimeFlow(nn.Module):
    """A shared 3D velocity network. One time plane for images, four for video."""
    def __init__(self, width):
        super().__init__()
        self.condition = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 128), nn.SiLU(),
                                       nn.Linear(128, 16*4*4))
        self.input = nn.Conv3d(28, 64, 3, padding=1)
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.GroupNorm(8, 64), nn.SiLU(), nn.Conv3d(64, 64, 3, padding=1),
                          nn.GroupNorm(8, 64), nn.SiLU(), nn.Conv3d(64, 64, 3, padding=1))
            for _ in range(3)])
        self.output = nn.Conv3d(64, 8, 3, padding=1)

    def velocity(self, x, t, z):
        b, _, f, h, w = x.shape
        cond = self.condition(z.mean(1)).reshape(b, 16, 1, 4, 4)
        cond = F.interpolate(cond, size=(f, h, w), mode="trilinear", align_corners=False)
        axes = [torch.linspace(-1, 1, size, device=x.device) for size in (f, h, w)]
        grid = torch.stack(torch.meshgrid(*axes, indexing="ij")).expand(b, -1, -1, -1, -1)
        y = self.input(torch.cat((x, t.expand(b, 1, f, h, w), cond, grid), 1))
        for block in self.blocks:
            y = y + block(y)
        return self.output(y)

    @staticmethod
    def noise(x):
        base = torch.randn_like(x)
        if x.size(2) == 1:
            return base
        return .8 * base[:, :, :1].clone().normal_() + .6 * base

    def loss(self, x, z):
        t = torch.rand(len(x), 1, 1, 1, 1, device=x.device)
        noise = self.noise(x)
        prediction = self.velocity(noise.lerp(x, t), t, z).float()
        cost = F.mse_loss(prediction, x-noise)
        if getattr(self, "rank_prompts", False) and len(x) > 1:
            # Compare conditions at identical noise and time, including on video.
            wrong = self.velocity(noise.lerp(x, t), t, z.roll(1, 0)).float()
            target = x-noise
            error = lambda v: (v-target).square().flatten(1).mean(1)
            cost = cost + .2*F.relu(.02 + error(prediction) - error(wrong)).mean()
        if x.size(2) > 1:
            cost = cost + .3 * F.l1_loss(prediction.diff(dim=2), (x-noise).diff(dim=2))
        return cost

    @torch.no_grad()
    def sample(self, z, video=False, steps=24):
        if steps < 1:
            raise ValueError("Need a positive step count")
        dimensions = (4, 8, 8) if video else (1, 16, 16)
        x = self.noise(z.new_empty(len(z), 8, *dimensions))
        for i in range(steps):
            t = x.new_full((len(z), 1, 1, 1, 1), i/steps)
            x = x + self.velocity(x, t, z) / steps
        return x.clamp(-1, 1)


class AdaptiveOmni(Omni):
    def __init__(self, width=384, layers=8):
        super().__init__(width, layers)
        self.regions = RegionHead(width)
        self.generator = SpaceTimeFlow(width)
        self.fuse = nn.TransformerEncoderLayer(width, 8, width*2, 0, batch_first=True, norm_first=True)
        self.modality = nn.Parameter(torch.randn(3, 1, width)*.02)
        self.word = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 8))
        self.synchrony = nn.Sequential(nn.LayerNorm(width*2), nn.Linear(width*2, 128),
                                       nn.GELU(), nn.Linear(128, 1))

    def detect(self, image):
        slots, patches = self.objects(image, return_patches=True)
        boxes, heat = self.regions(slots, patches, self.objects.box(slots).sigmoid())
        features = torch.cat((slots, self._encode_image(F.avg_pool2d(image, 2))), 1)
        z = self._run_latents(self._run_encoder(features, None), None)[0]
        return z, self.objects.classes(slots), boxes, self.objects.presence(patches.mean(1)), heat

    def scene(self, image):
        return self.detect(image)[:4]

    def render_loss(self, media, z):
        if media.ndim == 4:
            media = media[:, None]
        b, n = media.shape[:2]
        flat = media.flatten(0, 1)
        code = self.flow.compress(flat)
        reconstruction = self.flow.expand(code)
        # Preserve edges as well as the average color.
        residual = reconstruction.float() - flat
        codec = residual.abs().mean() + .2 * sum(residual.diff(dim=d).abs().mean() for d in (-1, -2))
        x = code.detach().float().unflatten(0, (b, n)).transpose(1, 2)
        return self.generator.loss(x, z) + .25 * codec

    def synthesize(self, text, video=False, steps=24):
        z = self.encode(text=text, mask=text.ne(3))
        x = self.generator.sample(z, video, steps).transpose(1, 2)
        out = self.flow.expand(x.flatten(0, 1)).unflatten(0, x.shape[:2])
        return out if video else out[:, 0]

    def object_losses(self, image, target, caption):
        z, logits, boxes, presence, heat = self.detect(image)
        matched = assign(logits, boxes, target)
        labels = matched[:, :, 0].long()
        active = labels.ne(0)
        real = matched[:, :, 1:]
        distance = (self.regions.xy - real[:, :, None, :2]).square().sum(-1)
        region = -(heat.clamp_min(1e-8).log() * (-distance/.025).softmax(-1)).sum(-1)
        loc = 3 * (boxes-real).abs().sum(-1) + 2 * (1-giou(boxes, real)) + .3 * region
        hot = F.one_hot(labels, 81).amax(1)[:, 1:].float()
        lang = self.encode(text=caption, mask=caption.ne(3))
        sim = self.features(z) @ self.features(lang).T / .08
        ids = torch.arange(len(image), device=image.device)
        return dict(category=F.cross_entropy(logits.transpose(1, 2), labels),
                    position=(loc * active).sum() / active.sum().clamp_min(1),
                    presence=F.binary_cross_entropy_with_logits(presence, hot, pos_weight=hot.new_full((80,), 8)),
                    description=.6*self.language(z, caption),
                    align=.15*(F.cross_entropy(sim, ids)+F.cross_entropy(sim.T, ids)),
                    pixels=F.l1_loss(self.high_resolution(lang).float(), image),
                    generation=self.render_loss(image, lang))

    def video_losses(self, frames, labels, text):
        losses = super().video_losses(frames, labels, text)
        z = self.encode(text=text, mask=text.ne(3))
        losses["generation"] = self.render_loss(frames, z)
        return losses

    def joint_state(self, wave, frames):
        sound = self.audio_state(self.spectrum(wave))
        motion = self.video_state(frames)
        still = self.encode(image=frames[:, 2])
        return sound, motion, still

    def combine(self, streams):
        tokens = [z + self.modality[i] for i, z in enumerate(streams) if z is not None]
        if not tokens:
            raise ValueError("At least one stream required")
        return self.fuse(torch.cat(tokens, 1))

    def av_losses(self, wave, frames, labels, text, shifted):
        a, v, s = self.joint_state(wave, frames)
        mixed = self.combine((a, v, s))
        # Mismatched video is from a different word of this same utterance.
        wrong = self.video_state(shifted)
        pairs = torch.cat((torch.cat((a.mean(1), v.mean(1)), 1),
                           torch.cat((a.mean(1), wrong.mean(1)), 1)))
        sync = self.synchrony(pairs).flatten()
        answer = torch.arange(len(sync), device=sync.device) < len(a)
        return dict(word=F.cross_entropy(self.word(mixed.mean(1)), labels),
                    visual=.5*F.cross_entropy(self.word(self.combine((None, v, s)).mean(1)), labels),
                    transcript=.3*self.language(mixed, text),
                    sync=.3*F.binary_cross_entropy_with_logits(sync, answer.float()),
                    voice=F.mse_loss(self.sound_spectrum(text).float(), self.spectrum(wave)),
                    generation=.4*self.render_loss(frames, self.encode(text=text, mask=text.ne(3))))

    def task(self, kind, batch):
        if kind == "instruction":
            ids, answer = batch
            logits = self.piece_logits(ids[:, :-1])
            return dict(answer=F.cross_entropy(logits.transpose(1, 2), answer, ignore_index=-100))
        if kind == "av":
            return self.av_losses(*batch)
        return super().task(kind, batch)
