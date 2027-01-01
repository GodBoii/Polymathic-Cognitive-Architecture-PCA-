"""Connect the grammar reader to each proposed answer before deliberation."""
import torch
from torch import nn

from data_pipeline.meaning_pairs import TOKEN, index
from model_core.expansion import GRAMMAR, expand
from model_core.semantic_loop import Meaning


def windows(texts, pairs):
    """Mark exact candidate offsets, including repeated mentions, in 64-token windows."""
    if len(texts) != len(pairs):
        raise ValueError("One passage and question required per proposal set")
    rows = []
    for passage, question in texts:
        body = [index(w.casefold()) for w in TOKEN.findall(passage)]
        query = [index(w.casefold()) for w in TOKEN.findall(question)[:32]]
        if not query or not 1 <= len(body) <= 512:
            raise ValueError("Expected a question and 1-512 passage tokens")
        rows.append(query + [0] * (32-len(query)) + body + [0] * (512-len(body)))
    ids = torch.tensor(rows, device=pairs.device)
    start, end = pairs.unbind(-1)
    offsets = (start-24).clamp_min(0).unsqueeze(-1) + torch.arange(64, device=ids.device)
    positions = offsets.clamp_max(511)
    passage = ids[:, None, 32:].expand(-1, pairs.size(1), -1).gather(2, positions)
    passage = passage.masked_fill(offsets >= 512, 0)
    query = ids[:, None, :32].expand(-1, pairs.size(1), -1)
    focus = (offsets >= start[..., None]) & (offsets <= end[..., None])
    marked = torch.cat((torch.zeros_like(query), focus.long()), -1)
    return torch.stack((torch.cat((query, passage), -1), marked), 2).flatten(0, 1)


class LanguageWorkspace(nn.Module):
    def __init__(self):
        super().__init__()
        self.grammar = expand(Meaning(grammar=True), GRAMMAR)
        self.project = nn.Sequential(nn.LayerNorm(132), nn.Linear(132, 130))
        nn.init.zeros_(self.project[-1].weight)
        nn.init.zeros_(self.project[-1].bias)

    def forward(self, texts, pairs):
        if texts is None:
            raise ValueError("Integrated grammar requires original passage and question text")
        x = windows(texts, pairs)
        joint = self.grammar.reason(self.grammar.represent(x), return_state=True)
        signals = torch.cat((joint, self.grammar.rank(joint), self.grammar.classify(joint)), -1)
        return self.project(signals).view(*pairs.shape[:2], 130)
