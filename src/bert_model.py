"""Fine-tuning cointegrated/rubert-tiny2 for multi-label aspect classification."""
import numpy as np
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

MODEL_NAME = "cointegrated/rubert-tiny2"


class AspectClassifier(nn.Module):
    def __init__(self, n_labels: int, dropout: float = 0.1):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(MODEL_NAME)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(self.encoder.config.hidden_size, n_labels)

    def forward(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls = out.last_hidden_state[:, 0]  # [CLS] embedding, as in the model card
        return self.head(self.dropout(cls))


class BertAspectModel:
    def __init__(self, n_labels: int, epochs: int = 12, lr: float = 5e-5, batch_size: int = 16,
                 max_len: int = 128, seed: int = 42):
        self.n_labels, self.epochs, self.lr = n_labels, epochs, lr
        self.batch_size, self.max_len, self.seed = batch_size, max_len, seed
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        self.model = None

    def _encode(self, texts):
        return self.tokenizer(list(texts), padding=True, truncation=True, max_length=self.max_len, return_tensors="pt")

    def fit(self, texts, y: np.ndarray):
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        self.model = AspectClassifier(self.n_labels)
        texts = list(texts)
        y_t = torch.tensor(y, dtype=torch.float32)
        # pos_weight compensates for rare aspects (e.g. price_value is ~6% of reviews)
        pos = y.sum(0).clip(min=1)
        pos_weight = torch.tensor(np.sqrt((len(y) - pos) / pos), dtype=torch.float32)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        opt = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=0.01)
        steps = self.epochs * int(np.ceil(len(texts) / self.batch_size))
        sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
        self.model.train()
        for epoch in range(self.epochs):
            order = rng.permutation(len(texts))
            total = 0.0
            for start in range(0, len(order), self.batch_size):
                idx = order[start:start + self.batch_size]
                enc = self._encode([texts[i] for i in idx])
                logits = self.model(enc["input_ids"], enc["attention_mask"])
                loss = loss_fn(logits, y_t[idx])
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                opt.step()
                sched.step()
                total += loss.item() * len(idx)
            print(f"  epoch {epoch + 1}/{self.epochs}  train loss {total / len(texts):.4f}", flush=True)
        return self

    @torch.no_grad()
    def predict_proba(self, texts, batch_size: int = 128) -> np.ndarray:
        self.model.eval()
        texts = list(texts)
        out = []
        for start in range(0, len(texts), batch_size):
            enc = self._encode(texts[start:start + batch_size])
            out.append(torch.sigmoid(self.model(enc["input_ids"], enc["attention_mask"])).numpy())
        return np.vstack(out)

    def save(self, path):
        torch.save(self.model.state_dict(), path)

    def load(self, path):
        self.model = AspectClassifier(self.n_labels)
        self.model.load_state_dict(torch.load(path, map_location="cpu"))
        return self
