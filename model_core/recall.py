"""Answer-only decoding with a recurrent question workspace and copy distribution."""
import torch
from torch import nn
from torch.nn import functional as F


class Recall(nn.Module):
    def __init__(self, width=128):
        super().__init__()
        self.embed = nn.Embedding(4096, width, padding_idx=3)
        self.local = nn.Conv1d(width, width, 3, padding=1)
        self.key = nn.Linear(width, width)
        self.init = nn.Linear(width, width)
        self.update = nn.GRUCell(width, width)
        self.decoder = nn.GRU(width*2, width, batch_first=True)
        self.vocabulary = nn.Linear(width, 4096)
        self.copy = nn.Linear(width, 1)
        self.dropout = nn.Dropout(.15)

    def think(self, prompt, limit=4, tolerance=None):
        if not 1 <= limit <= 8 or prompt.eq(3).all(1).any():
            raise ValueError("Empty prompt or invalid refinement limit")
        mask = prompt.eq(3)
        x = self.dropout(self.embed(prompt))
        x = (x + F.gelu(self.local(x.transpose(1, 2)).transpose(1, 2))).masked_fill(mask[..., None], 0)
        keys = self.key(x)
        state = self.init(x.sum(1)/((~mask).sum(1, keepdim=True).float().sqrt()))
        for step in range(limit):
            scores = (keys @ state.unsqueeze(-1)).squeeze(-1) / keys.size(-1)**.5
            weights = scores.masked_fill(mask, -1e4).softmax(-1)
            read = (weights[:, None] @ x).squeeze(1)
            prev = state
            state = self.update(read, state)
            if tolerance is not None and step and (F.cosine_similarity(prev, state) >= 1-tolerance).all():
                break
        return state, keys, step+1

    def decode(self, prompt, state, keys, prefix, hidden=None):
        condition = state[:, None].expand(-1, prefix.size(1), -1)
        inputs = torch.cat((self.embed(prefix), condition), -1)
        out, hidden = self.decoder(inputs, state[None] if hidden is None else hidden)
        score = (out @ keys.transpose(1, 2))/keys.size(-1)**.5
        prob = score.masked_fill(prompt[:, None].eq(3), -1e4).softmax(-1)
        gate = self.copy(out).sigmoid()
        vocab = self.vocabulary(out).softmax(-1)*(1-gate)
        mixed = vocab.scatter_add(2, prompt[:, None].expand_as(prob), gate*prob)
        return mixed.clamp_min(1e-12).log(), hidden

    def forward(self, prompt, labels):
        state, keys, _ = self.think(prompt)
        prefix = F.pad(labels[:, :-1], (1, 0), value=1)
        logits, _ = self.decode(prompt, state, keys, prefix)
        loss = F.nll_loss(logits.transpose(1, 2), labels, ignore_index=3, reduction="none")
        # Each answer is one example regardless of script or byte length.
        return (loss.sum(1)/labels.ne(3).sum(1) + .25*loss[:, 0]).mean()

    @torch.inference_mode()
    def generate(self, prompt, limit=48, **kwargs):
        state, keys, steps = self.think(prompt, **kwargs)
        token = prompt.new_ones((len(prompt), 1))
        hidden, answer = None, []
        for _ in range(limit):
            logits, hidden = self.decode(prompt, state, keys, token, hidden)
            token = logits.argmax(-1)
            if token.item() == 2:
                break
            answer.append(token.item())
        return answer, steps
