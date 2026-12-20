"""Ансамбль из двух или трёх RuBERT с одинаковой токенизацией и окнами."""

from pathlib import Path

from torch import nn

from model import AvitoOutput


FIRST = Path("checkpoints/rubert_base_onemlp_weighted/best.pt")
SECOND_SEED = 1337
SECOND = FIRST.parent.with_name(f"{FIRST.parent.name}_seed{SECOND_SEED}") / "best.pt"
THIRD_SEED = 2026
THIRD = FIRST.parent.with_name(f"{FIRST.parent.name}_seed{THIRD_SEED}") / "best.pt"


class Ensemble(nn.Module):
    def __init__(self, first, second, third=None):
        super().__init__()
        self.first = first
        self.second = second
        self.third = third

    @property
    def bert(self):
        # prepare_inference выбирает общий токенизатор по имени энкодера.
        return self.first.bert

    def forward(self, input_ids, attention_mask, buyer_mask) -> AvitoOutput:
        left = self.first(input_ids, attention_mask, buyer_mask)
        right = self.second(input_ids, attention_mask, buyer_mask)
        # Делим до сложения, чтобы два значения finfo.min в маске не дали -inf.
        pair = AvitoOutput(*(
            0.5 * a.float() + 0.5 * b.float()
            for a, b in zip(left, right, strict=True)
        ))
        if self.third is None:
            return pair
        third = self.third(input_ids, attention_mask, buyer_mask)
        # Среднее трёх логитов с равными весами. Одинаковые маски остаются finfo.min.
        return AvitoOutput(*(
            mean + (value.float() - mean) / 3
            for mean, value in zip(pair, third, strict=True)
        ))
