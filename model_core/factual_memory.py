"""Parametric factual recall conditioned on PCA's shared recurrent workspace."""
import re

import torch
from torch import nn

from model_core.topic_decoder import TopicDecoder, features, LIMIT


def rephrase(question):
    """Normalize relations only. The subject always comes from the user."""
    text = " ".join(question.split()).rstrip("?.!")
    text = re.sub(r"^(?:please |can you (?:tell me )?|could you (?:tell me )?|tell me )+", "", text, flags=re.I)
    patterns = (
        (r"(?:who (?:wrote|penned|authored)|(?:which|what) author wrote(?: the book)?|"
         r"(?:.*?\b)?(?:author|writer) (?:of|behind|for)) (.+)", "Who wrote {}?"),
        (r"(?:the book )?(.+?) (?:was written by whom|was authored by whom)", "Who wrote {}?"),
        (r"(?:.*?\b)?capital(?: city)? (?:of|for) (.+)", "What is the capital of {}?"),
        (r"(?:which city is |what is )?(.+?)['’]s capital(?: city)?", "What is the capital of {}?"),
        (r"(?:.*?\b)?atomic number (?:of|for) (.+)", "What is the atomic number of {}?"),
        (r"(?:what is )?(.+?)['’]s atomic number", "What is the atomic number of {}?"),
        (r"(?:.*?\b)?(?:chemical |element )?symbol (?:for|of) (.+)", "What is the chemical symbol for {}?"),
        (r"(?:what is )?(.+?)['’]s chemical symbol", "What is the chemical symbol for {}?"),
        (r"(?:.*?\b)?publication (?:date|year) (?:of|for)(?: the work titled)? (.+)", "What year was {} published?"),
        (r"(?:in what year|when|what year|in which year) was (?:the paper )?(.+?) (?:first )?published", "What year was {} published?"),
        (r"(?:when|in what year|what year|in which year) was (?:the exoplanet )?(.+?) discovered(?: by astronomers)?", "In what year was {} discovered?"),
        (r"(?:.*?\b)?discovery (?:date|year)(?: \(year\))? (?:of|for)(?: planet)? (.+)", "In what year was {} discovered?"),
        (r"what atomic number does (.+) have", "What is the atomic number of {}?"),
        (r"when did astronomers discover (.+)", "In what year was {} discovered?"),
        (r"year the planet (.+) was discovered", "In what year was {} discovered?"),
        (r"give (.+)['’]s publication date as a year", "What year was {} published?"),
    )
    for pattern, form in patterns:
        hit = re.fullmatch(pattern, text, re.I)
        if hit:
            return form.format(hit[1])
    return None


class FactualMemory(nn.Module):
    def __init__(self):
        super().__init__()
        self.decoder = TopicDecoder()
        self.readout = nn.Sequential(nn.LayerNorm(128), nn.Linear(128, 128))
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)
        self.known = nn.Linear(256, 1)

    def forward(self, ids, refine, rounds=3):
        if not 0 <= rounds <= 3:
            raise ValueError("Expected zero to three workspace passes")
        embedding = self.decoder.words(ids)
        initial = self.decoder.hidden(embedding)
        state = initial
        for _ in range(rounds):
            state = refine(initial, state)
        value = initial + self.readout(state) if rounds else initial
        logits = self.decoder.output(value).view(len(ids), LIMIT, 257)
        confidence = self.known(torch.cat([value, state], 1)).flatten()
        return logits, confidence

    @torch.inference_mode()
    def answers(self, questions, refine, rounds=3):
        ids = features(questions).to(self.known.weight.device)
        logits, known = self(ids, refine, rounds)
        raw = self.decoder.decode(logits)
        return [(text, min(p, k)) for (text,p),k in zip(raw, known.sigmoid().tolist(), strict=True)]


def recall(workspace, question):
    if not hasattr(workspace, "factual"):
        return None
    if hasattr(workspace, "transfer"):
        composed = workspace.transfer.resolve(workspace, question)
        if composed is not None:
            return composed
    normalized = rephrase(question)
    if normalized is None:
        return None
    if hasattr(workspace, "transfer"):
        from model_core.transfer import PROMPTS
        for kind, template in PROMPTS.items():
            left, right = template.split("{}")
            if normalized.startswith(left) and normalized.endswith(right):
                subject = normalized[len(left):-len(right)]
                if not workspace.transfer.supports(subject, kind):
                    return "Unknown"
                break
        else:
            return "Unknown"
    text, score = workspace.factual.answers([normalized], workspace.refine)[0]
    return text if text != "Unknown" and score >= .9 else "Unknown"
