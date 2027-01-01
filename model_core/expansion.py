"""Function-preserving expansions for the local PCA checkpoints."""
from torch import nn


# Path, input/output widths, three hidden widths, middle bias.
# Widths solve (in+1)*a + (a+bias)*b + (b+1)*c + (c+1)*out
# for each requested increase over the original parameter count.
UNIFIED = (
    ("core.latent_ffn", 384, 384, 2896, 3113, 2901, True),
    ("recall.init", 128, 128, 1288, 1271, 1295, True),
    ("reader.initial", 96, 128, 1216, 1392, 1390, False),
    ("calendar.years", 128, 1048, 1080, 1104, 1224, True),
    ("workspace.refine", 128, 128, 2031, 1042, 2032, False),
    ("matcher.text.1", 128, 128, 1760, 1244, 1760, False),
    ("image.project.1", 384, 128, 1576, 1296, 1544, True),
    ("sense.1", 384, 128, 1504, 1456, 1376, False),
    ("visual_feedback", 128, 384, 1648, 1328, 1488, False),
    ("contrast.net.0", 112, 96, 1488, 1552, 1501, False),
    ("task", 209, 128, 1448, 1472, 1584, True),
    ("topics", 128, 208, 1368, 1648, 1368, True),
    ("year_feedback", 128, 128, 1431, 1611, 1432, True),
    ("pilot.net.2", 64, 64, 828, 534, 832, True),
    ("next_action", 128, 8, 1472, 1688, 1368, True),
)
GRAMMAR = (("seed", 128, 64, 1104, 1226, 1302, True),)


class Expanded(nn.Module):
    """Keep the original computation and learn a zero-initialized correction."""

    def __init__(self, base, inputs, outputs, a, b, c, bias):
        super().__init__()
        self.base = base
        self.delta = nn.Sequential(
            nn.Linear(inputs, a), nn.SiLU(),
            nn.Linear(a, b, bias=bias), nn.SiLU(),
            nn.Linear(b, c), nn.SiLU(),
            nn.Linear(c, outputs),
        )
        nn.init.zeros_(self.delta[-1].weight)
        nn.init.zeros_(self.delta[-1].bias)

    def forward(self, x, *args):
        original = self.base(x, *args)
        # The recurrent correction sees the updated state, including its history.
        return original + self.delta(original if args else x)


def expand(model, layout):
    """Install on CPU before device transfer or optimizer construction."""
    for path, *shape in layout:
        layer = model.get_submodule(path)
        if isinstance(layer, Expanded):
            raise ValueError(f"Already expanded {path}")
        if isinstance(layer, nn.Linear) and (layer.in_features, layer.out_features) != tuple(shape[:2]):
            raise ValueError(f"Incompatible parent dimensions at {path}")
        model.set_submodule(path, Expanded(layer, *shape))
    return model


def counts(model):
    groups = {"contrast": "energy", "event": "next_action", "earlier": "year_feedback",
              "support": "document"}
    result = {}
    for name, module in model.named_children():
        key = groups.get(name, name)
        result[key] = result.get(key, 0) + sum(p.numel() for p in module.parameters())
    return result
