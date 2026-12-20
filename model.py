from typing import NamedTuple

import torch
from torch import Tensor, nn
from transformers import AutoModel


class AvitoOutput(NamedTuple):
    has_price_logits: Tensor  # [batch_size]
    start_logits: Tensor      # [batch_size, seq_len]
    end_logits: Tensor        # [batch_size, seq_len]


class AvitoModel(nn.Module):
    """RuBERT с тремя головами для извлечения цены из диалога."""
    def __init__(
            self,
            model_name: str = "DeepPavlov/rubert-base-cased", 
            dropout: float = 0.1
        ):

        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name, add_pooling_layer=False)
        hidden_size = self.bert.config.hidden_size

        self.dropout = nn.Dropout(dropout)
        self.has_price_head = nn.Linear(hidden_size, 1)
        self.start_head = nn.Linear(hidden_size, 1)
        self.end_head = nn.Linear(hidden_size, 1)

    def forward(
            self,
            input_ids: Tensor, 
            attention_mask: Tensor, 
            buyer_mask: Tensor
        ) -> AvitoOutput:

        hidden = self.bert(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state  # [B, L, H]

        if self.dropout is not None:
            hidden = self.dropout(hidden)

        # Для классификации берём [CLS], для границ — каждый токен.
        cls = hidden[:, 0, :]
        has_price_logits = self.has_price_head(cls).squeeze(-1)
        start_logits = self.start_head(hidden).squeeze(-1)
        end_logits = self.end_head(hidden).squeeze(-1)

        # Цена может находиться только в тексте покупателя.
        valid = buyer_mask.bool() & attention_mask.bool()

        # Конечное число вместо -inf предотвращает NaN при полностью пустой маске.
        mask_value = torch.finfo(start_logits.dtype).min

        start_logits = start_logits.masked_fill(~valid, mask_value)
        end_logits = end_logits.masked_fill(~valid, mask_value)

        # Если в окне нет токенов покупателя, извлечь цену невозможно.
        has_price_logits = has_price_logits.masked_fill(~valid.any(dim=1), -30.0)

        return AvitoOutput(has_price_logits, start_logits, end_logits)

"""RuBERT с MLP-головой для наличия цены и линейными слоями для двух её границ."""

class AvitoModelMLP(AvitoModel):
    """Использует forward, маски и формат выходов AvitoModel."""

    def __init__(
        self,
        model_name: str = "DeepPavlov/rubert-base-cased",
        dropout: float = 0.1,
        mlp_hidden_size: int = 128,
    ) -> None:
        super().__init__(model_name, dropout)
        hidden_size = self.bert.config.hidden_size

        def make_head() -> nn.Sequential:
            return nn.Sequential(
                nn.Linear(hidden_size, mlp_hidden_size),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(mlp_hidden_size, 1),
            )

        # Dropout уже есть внутри каждой головы, поэтому общий отключаем.
        self.dropout = nn.Identity()
        self.has_price_head = make_head()
        self.start_head = make_head()
        self.end_head = make_head()


class AvitoModelOneMLP(AvitoModel):
    """Использует forward, маски и формат выходов AvitoModel."""

    def __init__(
        self,
        model_name: str = "DeepPavlov/rubert-base-cased",
        dropout: float = 0.1,
        mlp_hidden_size: int = 128,
    ) -> None:
        super().__init__(model_name, dropout)
        hidden_size = self.bert.config.hidden_size

        self.dropout = None     # Dropout уже есть внутри каждой головы, поэтому общий отключаем.

        self.has_price_head = nn.Sequential(
            nn.Linear(hidden_size, mlp_hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden_size, 1),
        )
        self.start_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 1)
        )

        self.end_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 1)
        )
