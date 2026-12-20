"""Ансамбль двух RuBERT с одинаковой токенизацией и разбиением на окна."""

from pathlib import Path

from torch import nn

from model import AvitoOutput


FIRST = Path("checkpoints/rubert_base_onemlp_weighted/best.pt")
SECOND_SEED = 1337
SECOND = FIRST.parent.with_name(f"{FIRST.parent.name}_seed{SECOND_SEED}") / "best.pt"


class Ensemble(nn.Module):
    def __init__(self, first, second):
        super().__init__()
        self.first = first
        self.second = second

    def forward(self, input_ids, attention_mask, buyer_mask) -> AvitoOutput:
        left = self.first(input_ids, attention_mask, buyer_mask)
        right = self.second(input_ids, attention_mask, buyer_mask)
        # Делим до сложения, чтобы два значения finfo.min в маске не дали -inf.
        return AvitoOutput(*(
            0.5 * a.float() + 0.5 * b.float()
            for a, b in zip(left, right, strict=True)
        ))
