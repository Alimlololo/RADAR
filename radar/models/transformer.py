"""Model C: fine-tuned xlm-roberta-base (a multilingual transformer that knows Russian and Kazakh).

Install the extra libraries first (several GB): pip install -e ".[ml]"

How it works, step by step:
1. The pre-trained model (downloaded once from Hugging Face, then cached) already "reads" ru/kk.
   We put a small classification layer on top: 3 outputs, one per class.
2. Training (fine-tuning): show the TRAIN posts in small batches; for each batch compute how wrong
   the model is (cross-entropy loss, rare classes weighted more, like class_weight="balanced" in
   TF-IDF), and nudge all weights a little in the right direction (AdamW optimizer).
3. After every epoch (one pass over TRAIN) measure macro-F1 on VALIDATION and remember the best
   weights. Early stopping: if validation does not improve for `patience` epochs, stop. The best
   weights are kept, not the last ones.
4. Prediction: probabilities for the 3 classes (softmax). The UNCERTAIN threshold is chosen on
   validation in radar/train.py, exactly as for TF-IDF.

Reproducibility: one seed for Python, NumPy and PyTorch, and a seeded shuffling of the batches.
(On MPS/GPU a few operations are not bit-for-bit deterministic; the seed and settings are saved
in the results file.)

Texts are prepared like for TF-IDF, except that letter case is kept (the model uses it):
look-alike letters normalized, placeholders reduced to their kind (<HANDLE_3f9a01bc> -> <handle>),
so the model cannot memorise one particular account.

torch and transformers are imported inside the functions, so the rest of Radar works without them.
"""

import copy
import random

import numpy as np

from radar.db import LABELS
from radar.models.metrics import macro_f1
from radar.nlp.dedup import PLACEHOLDER_RE
from radar.nlp.normalize import normalize


def prepare(text: str) -> str:
    return PLACEHOLDER_RE.sub(lambda m: f"<{m.group(1).lower()}>", normalize(text))


def class_weights(labels: list[str]) -> list[float]:
    """Weight per class in LABELS order: n / (number of classes * count of the class).
    A class that is 3x rarer counts 3x more in the loss. A class absent from train gets 0."""
    n, k = len(labels), len(LABELS)
    return [n / (k * labels.count(c)) if labels.count(c) else 0.0 for c in LABELS]


def pick_device(wanted: str = "auto") -> str:
    import torch
    if wanted != "auto":
        return wanted
    return "mps" if torch.backends.mps.is_available() else "cpu"  # MPS = Apple Silicon GPU


class TransformerModel:
    def __init__(self, model_name: str = "xlm-roberta-base", max_length: int = 128,
                 max_epochs: int = 5, batch_size: int = 16, learning_rate: float = 2e-5,
                 patience: int = 2, seed: int = 42, device: str = "auto"):
        self.model_name = model_name
        self.max_length = max_length
        self.max_epochs = max_epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.patience = patience
        self.seed = seed
        self.device_wanted = device
        self.history: list[dict] = []  # one row per epoch: train loss, validation macro-F1

    def _set_seeds(self) -> None:
        import torch
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)

    def _batches(self, texts: list[str]):
        """Tokenized batches (lists of word pieces -> numbers), padded to the same length."""
        for start in range(0, len(texts), self.batch_size):
            chunk = [prepare(t) for t in texts[start:start + self.batch_size]]
            encoded = self.tokenizer(chunk, truncation=True, max_length=self.max_length,
                                     padding=True, return_tensors="pt")
            yield {key: value.to(self.device) for key, value in encoded.items()}

    def fit(self, train_texts: list[str], train_labels: list[str],
            val_texts: list[str], val_labels: list[str]) -> "TransformerModel":
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._set_seeds()
        self.device = pick_device(self.device_wanted)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name, num_labels=len(LABELS),
            id2label=dict(enumerate(LABELS)), label2id={c: i for i, c in enumerate(LABELS)},
        ).to(self.device)

        targets = torch.tensor([LABELS.index(c) for c in train_labels])
        loss_fn = torch.nn.CrossEntropyLoss(
            weight=torch.tensor(class_weights(train_labels), dtype=torch.float).to(self.device))
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.learning_rate,
                                      weight_decay=0.01)
        shuffler = torch.Generator().manual_seed(self.seed)

        best_score, best_state, epochs_without_gain = -1.0, None, 0
        for epoch in range(1, self.max_epochs + 1):
            self.model.train()
            order = torch.randperm(len(train_texts), generator=shuffler).tolist()
            texts = [train_texts[i] for i in order]
            total_loss = 0.0
            for number, batch in enumerate(self._batches(texts)):
                start = number * self.batch_size
                batch_targets = targets[order[start:start + self.batch_size]].to(self.device)
                loss = loss_fn(self.model(**batch).logits, batch_targets)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * len(batch_targets)

            val_pred = [LABELS[i] for i in self.predict_proba(val_texts).argmax(axis=1)]
            score = macro_f1(val_labels, val_pred)
            self.history.append({"epoch": epoch, "train_loss": round(total_loss / len(texts), 4),
                                 "val_macro_f1": round(score, 4)})
            if score > best_score + 1e-9:
                best_score, epochs_without_gain = score, 0
                best_state = copy.deepcopy(self.model.state_dict())  # in memory, on the device
                self.best_epoch = epoch
            else:
                epochs_without_gain += 1
                if epochs_without_gain >= self.patience:
                    break  # early stopping

        self.model.load_state_dict(best_state)  # keep the best epoch, not the last one
        self.best_val_macro_f1 = best_score
        return self

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        """Probabilities, one column per label in the order of radar.db.LABELS."""
        import torch
        self.model.eval()
        parts = []
        with torch.no_grad():
            for batch in self._batches(texts):
                parts.append(torch.softmax(self.model(**batch).logits, dim=-1).cpu().numpy())
        return np.concatenate(parts) if parts else np.zeros((0, len(LABELS)))

    def save(self, directory) -> None:
        """Checkpoint of the best weights + tokenizer (about 1 GB; keep it in git-ignored data/)."""
        self.model.save_pretrained(directory)
        self.tokenizer.save_pretrained(directory)
