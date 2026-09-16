"""Local dense text encoders used by the LongMemEval baselines."""
from __future__ import annotations

from pathlib import Path

import numpy as np


class BertDenseEncoder:
    """Mean-pooled local BERT encoder with deterministic batching.

    The checkpoint is loaded only from ``model_path``; no network access is
    attempted.  The legacy BERT release shipped in the server's public model
    directory uses ``bert_config.json``, which is accepted alongside the
    modern ``config.json`` name.
    """

    def __init__(self, model_path, max_length=256, batch_size=8, device=None):
        if int(max_length) < 8 or int(batch_size) < 1:
            raise ValueError("max_length must be >= 8 and batch_size must be positive")
        import torch
        from transformers import BertConfig, BertModel, BertTokenizer

        path = Path(model_path)
        if not path.is_dir():
            raise FileNotFoundError(path)
        config_path = path / "config.json"
        if not config_path.exists():
            config_path = path / "bert_config.json"
        if not config_path.is_file():
            raise FileNotFoundError(f"No BERT config found under {path}")
        vocab_path = path / "vocab.txt"
        if not vocab_path.is_file():
            raise FileNotFoundError(vocab_path)

        self.torch = torch
        self.max_length = int(max_length)
        self.batch_size = int(batch_size)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        config = BertConfig.from_json_file(str(config_path))
        self.tokenizer = BertTokenizer(vocab_file=str(vocab_path), do_lower_case=True)
        self.model = BertModel.from_pretrained(
            str(path), config=config, local_files_only=True,
        ).to(self.device)
        self.model.eval()
        self.dimension = int(config.hidden_size)

    def encode(self, texts):
        texts = [str(text) for text in texts]
        rows = []
        with self.torch.inference_mode():
            for start in range(0, len(texts), self.batch_size):
                batch = texts[start:start + self.batch_size]
                tokens = self.tokenizer(
                    batch, padding=True, truncation=True,
                    max_length=self.max_length, return_tensors="pt",
                )
                tokens = {key: value.to(self.device) for key, value in tokens.items()}
                hidden = self.model(**tokens).last_hidden_state
                mask = tokens["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.)
                pooled = pooled / pooled.norm(dim=1, keepdim=True).clamp_min(1e-12)
                rows.append(pooled.detach().cpu().numpy().astype(np.float32))
        if not rows:
            return np.zeros((0, self.dimension), dtype=np.float32)
        return np.concatenate(rows, axis=0)
