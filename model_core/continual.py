"""Prompt-conditioned PCA and reward-guided primitive construction."""
import torch
from torch import nn
from torch.nn import functional as F

from data_pipeline.spatial import voxels
from model_core.adaptive import AdaptiveOmni


def overlap(predicted, truth):
    return (predicted & truth).sum((1, 2, 3)) / (predicted | truth).sum((1, 2, 3)).clamp_min(1)


def construction_loss(logits, scene, truth):
    heads = logits.float().split((3, 2, 7, 7, 7), -1)
    policies = [torch.distributions.Categorical(logits=h) for h in heads]
    actions = torch.stack([p.sample() for p in policies], 1)
    log_prob = sum(p.log_prob(a) for p, a in zip(policies, actions.T))
    greedy = torch.stack([h.argmax(-1) for h in heads], 1)
    reward = overlap(voxels(actions), truth)
    baseline = overlap(voxels(greedy), truth)
    supervised = sum(F.cross_entropy(h, y) for h, y in zip(heads, scene.T)) / len(heads)
    return dict(attributes=supervised, policy=-.2*((reward-baseline)*log_prob).mean())


class Continual(AdaptiveOmni):
    def __init__(self, width=384, layers=8):
        super().__init__(width, layers)
        self.cfg.imagination_steps = 3
        self.generator.rank_prompts = True
        self.builder = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width),
                                     nn.GELU(), nn.Linear(width, 26))
        self.volume = nn.Conv3d(1, width, 4, stride=4)
        self.prompt_gate = nn.Parameter(torch.tensor(-2.))

    def question_memory(self, prompt):
        padding = prompt.eq(3)
        x = self._add_positions_and_modality(self.pieces(prompt), 0)
        z = self._run_latents(self._run_encoder(x, padding), padding)[0]
        return self.latent_seed.lerp(z, self.prompt_gate.sigmoid())

    def answer_loss(self, ids, labels):
        lengths = labels.ne(-100).long().argmax(1) + 1
        prompt = ids[:, :int(lengths.max())]
        positions = torch.arange(prompt.size(1), device=ids.device)
        memory = self.question_memory(prompt.masked_fill(positions >= lengths[:, None], 3))
        scores = self.piece_logits(ids[:, :-1], memory)
        costs = F.cross_entropy(scores.transpose(1, 2), labels, reduction="none", ignore_index=-100)
        counts = labels.ne(-100).sum(1)
        mean = costs.sum()/counts.sum()
        if not self.training:
            return mean
        # Keep full-batch supervision and give extra weight to high-error responses.
        per_answer = costs.sum(1)/counts.clamp_min(1)
        hard = per_answer.topk(max(1, len(ids)//4)).values
        return .8*mean + .2*hard.mean()

    def construct(self, text):
        z = self.encode(text=text, mask=text.ne(3))
        return self.builder(z.mean(1))

    def read_volume(self, occupancy):
        x = self.volume(occupancy[:, None].float()).flatten(2).transpose(1, 2)
        x = self._add_positions_and_modality(x, 1)
        return self._run_latents(self._run_encoder(x, None), None)[0]

    def audio_losses(self, wave, labels, text):
        losses = super().audio_losses(wave, labels, text)
        # The digit recognizer also judges the spectrum generated from text.
        simulated = self.audio_state(self.sound_spectrum(text))
        losses["recognition"] = .1*F.cross_entropy(self.speech_class(simulated.mean(1)), labels)
        return losses

    def task(self, kind, batch):
        if kind in ("instruction", "multilingual", "reading"):
            return dict(answer=self.answer_loss(*batch))
        if kind == "spatial":
            text, scene, truth = batch
            losses = construction_loss(self.construct(text), scene, truth)
            losses["caption"] = .4*self.language(self.read_volume(truth), text)
            return losses
        if kind == "articles":
            return super().task("language", batch)
        return super().task(kind, batch)
