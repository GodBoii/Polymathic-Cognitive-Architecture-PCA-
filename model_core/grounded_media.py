"""Score candidate text labels against sensed or generated media."""
import torch
from torch import nn
from torch.nn import functional as F

from data_pipeline.objects import NAMES
from data_pipeline.omni_media import DIGITS, WORDS


LABELS = dict(image=NAMES,speech=DIGITS,video=WORDS)


class MediaMatch(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.read = nn.ModuleDict({kind:nn.Sequential(nn.LayerNorm(width),nn.Linear(width,128))
                                   for kind in LABELS})
        self.text = nn.Sequential(nn.LayerNorm(128),nn.Linear(128,128))

    def forward(self,kind,states,queries):
        left = F.normalize(self.read[kind](states),dim=-1)
        right = F.normalize(self.text(queries),dim=-1)
        return 16*left@right.T


def observe(core,kind,x):
    if kind=="image":
        z,_,_,presence = core.scene(x)
        return z.mean(1),presence
    if kind=="speech":
        z = core.audio_state(core.spectrum(x)).mean(1)
        return z,core.speech_class(z)
    if kind=="video":
        z = core.video_state(x).mean(1)
        return z,core.action(z)
    raise ValueError(kind)


def queries(model,sp,kind):
    device = next(model.parameters()).device
    sequences = [torch.tensor(sp.encode("Question: "+word+"\nAnswer:",add_bos=True),
                              device=device) for word in LABELS[kind]]
    x = nn.utils.rnn.pad_sequence(sequences,batch_first=True,padding_value=3)
    return model.recall.think(x)[0]
