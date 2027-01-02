"""Condition language generation on candidate text selected by the recurrent reader."""
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from model_core.reader import words


def candidates(sp, texts, pairs, width=32):
    ids = []
    for (text, _), spans in zip(texts, pairs.tolist(), strict=True):
        tokens = words(text)
        for start, end in spans:
            if end >= len(tokens):
                ids.append([3] * width)
                continue
            phrase = text[tokens[start].start():tokens[end].end()]
            row = sp.encode(phrase, add_eos=True)[:width]
            ids.append(row + [3] * (width - len(row)))
    return torch.tensor(ids, device=pairs.device).view(len(texts), -1, width)


def distribution(trace, valid):
    rank, check, relevance = trace[-1]
    rank = (rank + F.logsigmoid(check)).masked_fill(~valid, -1e4)
    return rank.softmax(1) * valid * relevance.sigmoid()[:, None] * check.sigmoid()


def copy_mix(logits, spans, weights, prefix):
    """Only continue candidates consistent with the already generated prefix."""
    length = logits.size(1)
    spans = F.pad(spans, (0, max(0, length-spans.size(2))), value=3)[:, :, :length]
    matches = spans[:, :, :-1].eq(prefix[:, None, :length-1])
    matched = F.pad(matches.long().cumprod(2), (1, 0), value=1)
    mass = matched * spans.ne(3) * weights[..., None]
    token_mass = torch.zeros_like(logits).scatter_add(2, spans.transpose(1, 2), mass.transpose(1, 2))
    return logits.softmax(-1) * (1 - .9*mass.sum(1, keepdim=False)[..., None]) + .9*token_mass


def prompt_ids(sp, questions, device):
    rows = [torch.tensor(sp.encode("Question: "+q+"\nAnswer:", add_bos=True)) for q in questions]
    return pad_sequence(rows, batch_first=True, padding_value=3).to(device)


def evidence_prompt(model, sp, prompt):
    if not getattr(model, "separate_evidence", False):
        return prompt
    marker = prompt.new_tensor(sp.encode("Use the passage.")).expand(len(prompt), -1)
    return torch.cat((prompt[:, :1], marker, prompt[:, 1:]), dim=1)


def answer_logits(core, prompt, prefix):
    memory = core.question_memory(prompt)
    lengths = prompt.ne(3).sum(1)
    positions = lengths[:, None] + torch.arange(prefix.size(1), device=prompt.device)
    seq = F.pad(prompt, (0, prefix.size(1)), value=3).scatter(1, positions, prefix)
    logits = core.piece_logits(seq, memory)
    indices = lengths[:, None]-1 + torch.arange(prefix.size(1)+1, device=prompt.device)
    return logits[torch.arange(len(seq), device=seq.device)[:, None], indices]


def grounded_loss(model, sp, rows, outputs):
    trace, pairs, _, valid = outputs
    texts = [(t, q) for t, q, _ in rows]
    prompt = prompt_ids(sp, [q for _, q in texts], pairs.device)
    targets = [torch.tensor(sp.encode(a or "Unknown", add_eos=True)[:32]) for _, _, a in rows]
    labels = pad_sequence(targets, batch_first=True, padding_value=3).to(pairs.device)
    logits = answer_logits(model.core, evidence_prompt(model, sp, prompt), labels[:, :-1])
    probs = copy_mix(logits, candidates(sp, texts, pairs), distribution(trace, valid), labels[:, :-1])
    return F.nll_loss(probs.clamp_min(1e-9).log().transpose(1, 2), labels, ignore_index=3)


@torch.inference_mode()
def yes_no(session, question, context):
    """Decode with the same context-first format as the BoolQ training batches."""
    q = " ".join(question.split())
    passage = " ".join(context.split())
    if not q or not passage:
        raise ValueError("Yes/no decoding requires both a question and a passage")
    sp = session.sp
    prompt = sp.encode(f"Context: {passage}\nQuestion: {q}\nAnswer:", add_bos=True)
    choices = {tuple(sp.encode(answer, add_eos=True)): answer for answer in ("yes", "no")}
    if len(prompt) + max(map(len, choices)) > 256:
        raise ValueError("Shorten the passage to fit the 256-token decoder")
    ids = torch.tensor([prompt], device=session.device)
    prefix = ()
    while True:
        previous = ids.new_tensor([prefix])
        scores = answer_logits(session.model.core, ids, previous)
        prefix += (int(scores[0, -1].argmax()),)
        if prefix in choices:
            return choices[prefix]
        if not any(seq[:len(prefix)] == prefix for seq in choices):
            return "Unknown"


@torch.inference_mode()
def generate(session, question, context="", limit=32, *, require_span=False):
    from model_core.reader import features, batch
    from model_core.contrast import adjust_batch
    if not question.strip() or not 1 <= limit <= 64:
        raise ValueError("Expected a question and a limit from 1 to 64")
    model, sp = session.model, session.sp
    if not context:
        from model_core.factual_memory import recall
        answer = recall(model.workspace, question)
        if answer is not None:
            return answer
    prompt = prompt_ids(sp, [question], session.device)
    if prompt.size(1) + limit > 256:
        raise ValueError("Question exceeds decoder capacity")
    if context:
        texts = [(context, question)]
        x, q = batch([features(context, question)], session.device)
        trace, pairs = model(x, q, prompt, texts=texts)
        trace = adjust_batch(trace, model.contrast, session.contrast_scale, texts, pairs)
        weights = distribution(trace, trace[-1][0].gt(-1000))
        spans = candidates(sp, texts, pairs)
        prompt = evidence_prompt(model, sp, prompt)
        if prompt.size(1) + limit > 256:
            raise ValueError("Question exceeds passage decoder capacity")
    prefix = prompt.new_empty((1, 0))
    for _ in range(limit):
        logits = answer_logits(model.core, prompt, prefix)
        scores = copy_mix(logits, spans, weights, prefix) if context else logits
        token = scores[:, -1].argmax(-1)
        if token.item() == 2:
            break
        prefix = torch.cat((prefix, token[:, None]), 1)
    answer = sp.decode(prefix[0].tolist())
    if require_span and context:
        parts = words(context)
        for (start, end), weight in zip(pairs[0].tolist(), weights[0].tolist(), strict=True):
            if weight > 0 and end < len(parts) and context[parts[start].start():parts[end].end()] == answer:
                return answer
        return "Unknown"
    return answer
