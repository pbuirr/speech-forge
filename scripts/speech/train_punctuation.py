"""Train the capitals-and-punctuation model for one language.

    python scripts/speech/train_punctuation.py --language en --device cuda

Reads data/punctuation/<language>/{train,dev}.jsonl.gz (prepare_punctuation_data.py).
Training groups one to three consecutive sentences into a window, so the model
learns where sentences end as well as how they are punctuated. The weights with
the best dev score (mean F1 of comma, period and question mark, plus capital
F1) are kept. Writes data/training/punctuation_<language>/best.pt and report.json.
"""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import torch  # noqa: E402
from torch import nn  # noqa: E402

from linguaforge.speech.punctuation import (  # noqa: E402
    CASES,
    MARKS,
    PunctuationModel,
    Vocabulary,
    batch_tensors,
    save_model,
)

SCORED_MARKS = (",", ".", "?")


def read_examples(path: Path, limit: int | None = None) -> list[dict]:
    out = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            out.append(json.loads(line))
            if limit and len(out) >= limit:
                break
    return out


def build_vocabulary(examples: list[dict], size: int) -> Vocabulary:
    counts = Counter(w for e in examples for w in e["w"])
    spellings: dict[str, Counter] = {}
    for e in examples:
        for k, v in e.get("x", {}).items():
            spellings.setdefault(e["w"][int(k)], Counter())[v] += 1
    mixed = {w: c.most_common(1)[0][0] for w, c in spellings.items() if sum(c.values()) >= 2}
    return Vocabulary([w for w, _ in counts.most_common(size)], mixed)


def windows(examples: list[dict], rng: random.Random, max_words: int = 64) -> list[dict]:
    """Join 1-3 consecutive sentences into one window (examples are pre-shuffled)."""
    out = []
    i = 0
    while i < len(examples):
        want = rng.choice((1, 1, 2, 3))
        w, c, m = [], [], []
        while i < len(examples) and want and len(w) + len(examples[i]["w"]) <= max_words:
            w += examples[i]["w"]
            c += examples[i]["c"]
            m += examples[i]["m"]
            i += 1
            want -= 1
        if not w:  # a sentence longer than max_words on its own
            e = examples[i]
            w, c, m = e["w"][:max_words], e["c"][:max_words], e["m"][:max_words]
            i += 1
        out.append({"w": w, "c": c, "m": m})
    return out


def label_tensor(sequences: list[list[int]], length: int) -> torch.Tensor:
    t = torch.full((len(sequences), length), -100, dtype=torch.long)
    for b, s in enumerate(sequences):
        t[b, : len(s)] = torch.tensor(s)
    return t


@torch.no_grad()
def score(model, vocab, examples: list[dict], device, batch_size: int = 256) -> dict:
    """Precision, recall and F1 per mark and for capitals, on whole sentences."""
    model.eval()
    tp, fp, fn = Counter(), Counter(), Counter()
    case_right = case_total = 0
    for start in range(0, len(examples), batch_size):
        chunk = examples[start : start + batch_size]
        words = [e["w"] for e in chunk]
        ids, grams, lengths = batch_tensors(vocab, words)
        case_logits, mark_logits = model(ids.to(device), grams.to(device), lengths)
        cases = case_logits.argmax(-1).cpu()
        marks = mark_logits.argmax(-1).cpu()
        for b, e in enumerate(chunk):
            for t in range(len(e["w"])):
                gold, pred = MARKS[e["m"][t]], MARKS[marks[b, t]]
                if gold == pred:
                    if gold:
                        tp[gold] += 1
                else:
                    if pred:
                        fp[pred] += 1
                    if gold:
                        fn[gold] += 1
                gold_up, pred_up = e["c"][t] > 0, cases[b, t].item() > 0
                if gold_up and pred_up:
                    tp["capital"] += 1
                elif pred_up:
                    fp["capital"] += 1
                elif gold_up:
                    fn["capital"] += 1
                case_right += int(e["c"][t] == cases[b, t].item())
                case_total += 1
    model.train()
    report = {}
    for key in (*MARKS[1:], "capital"):
        p = tp[key] / (tp[key] + fp[key]) if tp[key] + fp[key] else 0.0
        r = tp[key] / (tp[key] + fn[key]) if tp[key] + fn[key] else 0.0
        f = 2 * p * r / (p + r) if p + r else 0.0
        report[key or "none"] = {
            "precision": round(p, 4),
            "recall": round(r, 4),
            "f1": round(f, 4),
            "count": tp[key] + fn[key],
        }
    report["case_accuracy"] = round(case_right / max(case_total, 1), 4)
    report["selection_score"] = round(
        sum(report[m]["f1"] for m in SCORED_MARKS) / len(SCORED_MARKS) + report["capital"]["f1"],
        4,
    )
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--language", choices=("en", "es"), required=True)
    p.add_argument("--data", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--vocab", type=int, default=60_000)
    p.add_argument("--dim", type=int, default=192)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--steps", type=int, default=60_000)
    p.add_argument("--eval-every", type=int, default=5_000)
    p.add_argument("--train-limit", type=int)
    p.add_argument("--dev-limit", type=int, default=20_000)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=17)
    a = p.parse_args()
    data = a.data or ROOT / "data/punctuation" / a.language
    out = a.output or ROOT / "data/training" / f"punctuation_{a.language}"
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(a.seed)
    torch.manual_seed(a.seed)
    started = time.time()
    train = read_examples(data / "train.jsonl.gz", a.train_limit)
    dev = read_examples(data / "dev.jsonl.gz", a.dev_limit)
    vocab = build_vocabulary(train, a.vocab)
    print(
        f"{len(train)} training and {len(dev)} dev sentences, {len(vocab.mixed)} mixed-case words"
    )
    shape = {"dim": a.dim, "hidden": a.hidden, "layers": a.layers}
    model = PunctuationModel(len(vocab.words), **shape).to(a.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=a.lr, total_steps=a.steps, pct_start=0.05
    )
    loss_fn = nn.CrossEntropyLoss(ignore_index=-100)
    best, best_report, history = -1.0, None, []
    step = 0
    while step < a.steps:
        rng.shuffle(train)
        batches = windows(train, rng)
        for start in range(0, len(batches), a.batch_size):
            chunk = batches[start : start + a.batch_size]
            ids, grams, lengths = batch_tensors(vocab, [b["w"] for b in chunk])
            length = ids.shape[1]
            case_logits, mark_logits = model(ids.to(a.device), grams.to(a.device), lengths)
            cases = label_tensor([b["c"] for b in chunk], length).to(a.device)
            marks = label_tensor([b["m"] for b in chunk], length).to(a.device)
            loss = loss_fn(case_logits.reshape(-1, len(CASES)), cases.reshape(-1)) + loss_fn(
                mark_logits.reshape(-1, len(MARKS)), marks.reshape(-1)
            )
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            step += 1
            if step % 500 == 0:
                print(f"step {step} loss {loss.item():.4f}", flush=True)
            if step % a.eval_every == 0 or step == a.steps:
                report = score(model, vocab, dev, a.device)
                history.append({"step": step, **report})
                print(json.dumps({"step": step, **report}), flush=True)
                if report["selection_score"] > best:
                    best, best_report = report["selection_score"], {"step": step, **report}
                    save_model(
                        out / "best.pt", model, vocab, a.language, shape, {"dev": best_report}
                    )
            if step >= a.steps:
                break
    summary = {
        "language": a.language,
        "train_sentences": len(train),
        "dev_sentences": len(dev),
        "vocab": len(vocab.words),
        "mixed_case_words": len(vocab.mixed),
        "shape": shape,
        "steps": a.steps,
        "batch_size": a.batch_size,
        "lr": a.lr,
        "seed": a.seed,
        "best": best_report,
        "history": history,
        "minutes": round((time.time() - started) / 60, 1),
    }
    (out / "report.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(best_report))


if __name__ == "__main__":
    main()
