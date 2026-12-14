"""LoRA fine-tuning utilities for NLI verifier and courtroom generator LLM."""

import json
import os
import random
from collections import defaultdict

import courtroom as cr


def load_scifact_train_claims():
    """Load SciFact training claims (never validation) for fine-tuning."""
    from datasets import load_dataset
    claims_ds = load_dataset("allenai/scifact", "claims", split="train", trust_remote_code=True)
    return cr.parse_scifact_claims(claims_ds)


def split_train_val_claims(claims, val_ratio=0.15, seed=42):
    """Split SciFact train claims deterministically into train and val (keeping test/validation untouched)."""
    items = [c for c in claims if c.get("gold_label") in ("SUPPORTED", "CONTRADICTED") and c.get("gold_doc_ids")]
    rng = random.Random(seed)
    by_lbl = defaultdict(list)
    for c in items:
        by_lbl[c["gold_label"]].append(c)
    train_out, val_out = [], []
    for lbl in sorted(by_lbl):
        bucket = list(by_lbl[lbl])
        rng.shuffle(bucket)
        n_val = max(1, int(round(len(bucket) * val_ratio))) if len(bucket) > 1 else 0
        val_out.extend(bucket[:n_val])
        train_out.extend(bucket[n_val:])
    rng.shuffle(train_out)
    rng.shuffle(val_out)
    return train_out, val_out


def _index_chunks_by_doc(chunks):
    """Group corpus chunks by doc_id for fast evidence lookup."""
    by_doc = defaultdict(list)
    for c in chunks:
        by_doc[str(c.get("doc_id", ""))].append(c)
    return by_doc


def build_nli_training_examples(claims, chunks, max_examples=None, seed=42):
    """Build (premise, hypothesis, label) NLI training pairs from SciFact claims."""
    if not claims or not chunks:
        return []
    rng = random.Random(seed)
    by_doc = _index_chunks_by_doc(chunks)
    examples = []
    for item in claims:
        lbl = item.get("gold_label")
        if lbl not in ("SUPPORTED", "CONTRADICTED"):
            continue
        target = "entailment" if lbl == "SUPPORTED" else "contradiction"
        gold_ids = set(str(d) for d in item.get("gold_doc_ids", []))
        pos_chunks = [c for d in gold_ids for c in by_doc.get(d, [])][:2]
        if not pos_chunks:
            continue
        for c in pos_chunks:
            examples.append({"premise": c["text"], "hypothesis": item["claim"], "label": target})
        # Add one neutral negative from a non-gold document
        for _ in range(5):
            neg = rng.choice(chunks)
            if str(neg.get("doc_id", "")) not in gold_ids:
                examples.append({"premise": neg["text"], "hypothesis": item["claim"], "label": "neutral"})
                break
    rng.shuffle(examples)
    return examples[:max_examples] if max_examples else examples


def build_courtroom_sft_examples(claims, chunks, max_examples=200, seed=42):
    """Build grounded 1-shot JSON SFT examples for the courtroom generator LLM."""
    if not claims or not chunks:
        return []
    rng = random.Random(seed)
    by_doc = _index_chunks_by_doc(chunks)
    examples = []
    for item in claims:
        verdict = item.get("gold_label")
        if verdict not in ("SUPPORTED", "CONTRADICTED"):
            continue
        gold_ids = [str(d) for d in item.get("gold_doc_ids", [])]
        gold_chunks = [c for d in gold_ids for c in by_doc.get(d, [])][:2]
        if not gold_chunks:
            continue
        exhibits = list(gold_chunks)
        for _ in range(5):
            if len(exhibits) >= 3:
                break
            cand = rng.choice(chunks)
            if str(cand.get("doc_id", "")) not in set(gold_ids):
                exhibits.append(cand)
        lead_text = exhibits[0]["text"].rstrip(".")
        if verdict == "SUPPORTED":
            target = {
                "prosecution": f"The evidence indicates that {lead_text} [E1].",
                "defence": "No exhibit supports this side.",
                "judge_explanation": f"The claim is supported because {lead_text} [E1].",
            }
        else:
            target = {
                "prosecution": "No exhibit supports this side.",
                "defence": f"The evidence contradicts the claim because {lead_text} [E1].",
                "judge_explanation": f"The claim is contradicted because {lead_text} [E1].",
            }
        examples.append({
            "prompt": cr.build_courtroom_prompt(item["claim"], verdict, exhibits),
            "completion": json.dumps(target, ensure_ascii=False),
        })
    rng.shuffle(examples)
    return examples[:max_examples] if max_examples else examples


def _count_params(model):
    """Return (trainable_params, total_params) counts."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return int(trainable), int(total)


def _save_nli_plots(history, cm, labels, output_dir):
    """Save training/validation loss, accuracy, macro-F1 curves and confusion matrix PNGs."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return []

    os.makedirs(output_dir, exist_ok=True)
    saved = []
    epochs_x = [h["epoch"] for h in history]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].plot(epochs_x, [h["train_loss"] for h in history], marker="o", label="Train Loss")
    if any(h.get("val_loss") is not None for h in history):
        axes[0].plot(epochs_x, [h.get("val_loss") for h in history], marker="s", label="Val Loss")
    axes[0].set_title("Training vs Validation Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()

    axes[1].plot(epochs_x, [h["train_acc"] for h in history], marker="o", label="Train Acc")
    if any(h.get("val_acc") is not None for h in history):
        axes[1].plot(epochs_x, [h.get("val_acc") for h in history], marker="s", label="Val Acc")
    axes[1].set_title("Training vs Validation Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()

    if any(h.get("val_macro_f1") is not None for h in history):
        axes[2].plot(epochs_x, [h.get("val_macro_f1") for h in history], marker="d", color="purple", label="Val Macro-F1")
    else:
        axes[2].plot(epochs_x, [h.get("train_macro_f1", 0.0) for h in history], marker="d", color="purple", label="Train Macro-F1")
    axes[2].set_title("Macro-F1 vs Epochs")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Macro-F1")
    axes[2].legend()

    curves_path = os.path.join(output_dir, "nli_training_curves.png")
    fig.tight_layout()
    fig.savefig(curves_path, dpi=150)
    plt.close(fig)
    saved.append(curves_path)

    if cm is not None:
        fig2, ax = plt.subplots(figsize=(5, 4))
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(len(labels)))
        ax.set_yticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=20, ha="right")
        ax.set_yticklabels(labels)
        for i in range(len(labels)):
            for j in range(len(labels)):
                ax.text(j, i, str(cm[i][j]), ha="center", va="center")
        ax.set_title("NLI Validation Confusion Matrix")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        fig2.colorbar(im, ax=ax)
        cm_path = os.path.join(output_dir, "nli_confusion_matrix.png")
        fig2.tight_layout()
        fig2.savefig(cm_path, dpi=150)
        plt.close(fig2)
        saved.append(cm_path)
    return saved


def _eval_nli_split(model, tok, examples, lbl_map, batch_size, max_length, device, loss_fn):
    """Evaluate NLI model on a split, returning loss, accuracy, macro-F1, and confusion matrix."""
    import torch
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
    model.eval()
    total_loss, n_seen = 0.0, 0
    y_true, y_pred = [], []
    with torch.no_grad():
        for i in range(0, len(examples), batch_size):
            batch = examples[i : i + batch_size]
            enc = tok(
                [x["premise"] for x in batch],
                [x["hypothesis"] for x in batch],
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(device)
            labels = torch.tensor([lbl_map[x["label"]] for x in batch], dtype=torch.long, device=device)
            logits = model(**enc).logits
            loss = loss_fn(logits, labels)
            total_loss += float(loss.item()) * len(batch)
            n_seen += len(batch)
            preds = logits.argmax(dim=-1).cpu().tolist()
            y_true.extend(labels.cpu().tolist())
            y_pred.extend(preds)
    model.train()
    label_ids = [lbl_map["entailment"], lbl_map["contradiction"], lbl_map["neutral"]]
    return {
        "loss": total_loss / max(n_seen, 1),
        "acc": float(accuracy_score(y_true, y_pred)) if y_true else 0.0,
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)) if y_true else 0.0,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=label_ids).tolist() if y_true else [],
    }


def finetune_nli_lora(
    train_examples,
    model_name="cross-encoder/nli-deberta-v3-base",
    output_dir="results/nli_lora",
    epochs=2,
    batch_size=8,
    lr=2e-4,
    lora_r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    max_length=256,
    target_modules=None,
    val_examples=None,
):
    """Fine-tune the NLI cross-encoder with LoRA, logging per-epoch metrics, plots, and best checkpoint."""
    if not train_examples:
        raise ValueError("train_examples must not be empty.")
    import torch
    from peft import LoraConfig, TaskType, get_peft_model
    from sklearn.metrics import accuracy_score, f1_score
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(model_name)
    base_model = AutoModelForSequenceClassification.from_pretrained(model_name)
    id2lbl = {int(k): v.lower() for k, v in base_model.config.id2label.items()}
    lbl_map = {
        "entailment": next(i for i, v in id2lbl.items() if "entail" in v),
        "contradiction": next(i for i, v in id2lbl.items() if "contra" in v),
        "neutral": next(i for i, v in id2lbl.items() if "neut" in v),
    }

    lora_cfg = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=target_modules or ["query_proj", "value_proj"],
    )
    model = get_peft_model(base_model, lora_cfg).to(device)
    model.train()
    trainable_p, total_p = _count_params(model)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=lr)
    loss_fn = torch.nn.CrossEntropyLoss()

    os.makedirs(output_dir, exist_ok=True)
    steps, last_loss = 0, 0.0
    best_score = -1.0
    best_cm = None
    history = []

    for ep in range(1, epochs + 1):
        ep_loss, ep_n = 0.0, 0
        y_tr_true, y_tr_pred = [], []
        for i in range(0, len(train_examples), batch_size):
            batch = train_examples[i : i + batch_size]
            enc = tok(
                [x["premise"] for x in batch],
                [x["hypothesis"] for x in batch],
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(device)
            labels = torch.tensor([lbl_map[x["label"]] for x in batch], dtype=torch.long, device=device)
            optimizer.zero_grad()
            logits = model(**enc).logits
            loss = loss_fn(logits, labels)
            loss.backward()
            optimizer.step()
            last_loss = float(loss.item())
            ep_loss += last_loss * len(batch)
            ep_n += len(batch)
            y_tr_true.extend(labels.cpu().tolist())
            y_tr_pred.extend(logits.argmax(dim=-1).cpu().tolist())
            steps += 1

        tr_acc = float(accuracy_score(y_tr_true, y_tr_pred)) if y_tr_true else 0.0
        tr_f1 = float(f1_score(y_tr_true, y_tr_pred, average="macro", zero_division=0)) if y_tr_true else 0.0
        row = {
            "epoch": ep,
            "train_loss": round(ep_loss / max(ep_n, 1), 4),
            "train_acc": round(tr_acc, 4),
            "train_macro_f1": round(tr_f1, 4),
            "val_loss": None,
            "val_acc": None,
            "val_macro_f1": None,
        }
        score_to_beat = tr_f1
        if val_examples:
            val_m = _eval_nli_split(model, tok, val_examples, lbl_map, batch_size, max_length, device, loss_fn)
            row["val_loss"] = round(val_m["loss"], 4)
            row["val_acc"] = round(val_m["acc"], 4)
            row["val_macro_f1"] = round(val_m["macro_f1"], 4)
            score_to_beat = val_m["macro_f1"]
            if score_to_beat >= best_score:
                best_score = score_to_beat
                best_cm = val_m["confusion_matrix"]
                model.save_pretrained(output_dir)
                tok.save_pretrained(output_dir)
        else:
            if score_to_beat >= best_score:
                best_score = score_to_beat
                model.save_pretrained(output_dir)
                tok.save_pretrained(output_dir)
        history.append(row)

    labels_order = ["entailment", "contradiction", "neutral"]
    plots = _save_nli_plots(history, best_cm, labels_order, output_dir)
    summary = {
        "output_dir": output_dir,
        "best_checkpoint": output_dir,
        "model_name": model_name,
        "lr": lr,
        "batch_size": batch_size,
        "epochs": epochs,
        "steps": steps,
        "final_loss": round(last_loss, 4),
        "best_macro_f1": round(best_score, 4),
        "confusion_matrix": best_cm,
        "trainable_params": trainable_p,
        "total_params": total_p,
        "history": history,
        "plots": plots,
    }
    with open(os.path.join(output_dir, "training_history.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def finetune_llm_lora(
    train_examples,
    model_name="Qwen/Qwen2.5-0.5B-Instruct",
    output_dir="results/llm_lora",
    epochs=2,
    batch_size=2,
    grad_accum=4,
    lr=2e-4,
    lora_r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    max_length=512,
    target_modules=None,
    val_examples=None,
):
    """Fine-tune the courtroom generator LLM with LoRA, logging train/val loss, plots, and best checkpoint."""
    if not train_examples:
        raise ValueError("train_examples must not be empty.")
    import torch
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    base_model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype)

    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=target_modules or ["q_proj", "v_proj"],
    )
    model = get_peft_model(base_model, lora_cfg).to(device)
    model.train()
    trainable_p, total_p = _count_params(model)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=lr)

    def _encode_batch(batch):
        input_ids_list, labels_list = [], []
        for ex in batch:
            p_txt = tok.apply_chat_template([{"role": "user", "content": ex["prompt"]}], tokenize=False, add_generation_prompt=True)
            full_txt = p_txt + ex["completion"] + (tok.eos_token or "")
            p_ids = tok(p_txt, truncation=True, max_length=max_length)["input_ids"]
            full_ids = tok(full_txt, truncation=True, max_length=max_length)["input_ids"]
            lbls = [-100] * min(len(p_ids), len(full_ids)) + full_ids[len(p_ids) :]
            input_ids_list.append(torch.tensor(full_ids, dtype=torch.long))
            labels_list.append(torch.tensor(lbls, dtype=torch.long))
        max_len = max(len(t) for t in input_ids_list)
        pad_id = tok.pad_token_id
        ids_pad = torch.full((len(batch), max_len), pad_id, dtype=torch.long, device=device)
        lbl_pad = torch.full((len(batch), max_len), -100, dtype=torch.long, device=device)
        attn_mask = torch.zeros((len(batch), max_len), dtype=torch.long, device=device)
        for row, (t_id, t_lb) in enumerate(zip(input_ids_list, labels_list)):
            ids_pad[row, : len(t_id)] = t_id.to(device)
            lbl_pad[row, : len(t_lb)] = t_lb.to(device)
            attn_mask[row, : len(t_id)] = 1
        return ids_pad, attn_mask, lbl_pad

    os.makedirs(output_dir, exist_ok=True)
    steps, last_loss = 0, 0.0
    best_val_loss = float("inf")
    history = []
    optimizer.zero_grad()

    for ep in range(1, epochs + 1):
        ep_loss, ep_n = 0.0, 0
        for i in range(0, len(train_examples), batch_size):
            batch = train_examples[i : i + batch_size]
            ids_pad, attn_mask, lbl_pad = _encode_batch(batch)
            loss = model(input_ids=ids_pad, attention_mask=attn_mask, labels=lbl_pad).loss / grad_accum
            loss.backward()
            raw_loss = float(loss.item() * grad_accum)
            last_loss = raw_loss
            ep_loss += raw_loss * len(batch)
            ep_n += len(batch)
            steps += 1
            if steps % grad_accum == 0:
                optimizer.step()
                optimizer.zero_grad()
        if steps % grad_accum != 0:
            optimizer.step()
            optimizer.zero_grad()

        val_loss = None
        if val_examples:
            model.eval()
            v_tot, v_n = 0.0, 0
            with torch.no_grad():
                for i in range(0, len(val_examples), batch_size):
                    vb = val_examples[i : i + batch_size]
                    ids_pad, attn_mask, lbl_pad = _encode_batch(vb)
                    v_tot += float(model(input_ids=ids_pad, attention_mask=attn_mask, labels=lbl_pad).loss.item()) * len(vb)
                    v_n += len(vb)
            val_loss = v_tot / max(v_n, 1)
            model.train()

        tr_loss = ep_loss / max(ep_n, 1)
        score_loss = val_loss if val_loss is not None else tr_loss
        if score_loss <= best_val_loss:
            best_val_loss = score_loss
            model.save_pretrained(output_dir)
            tok.save_pretrained(output_dir)
        history.append({
            "epoch": ep,
            "train_loss": round(tr_loss, 4),
            "val_loss": round(val_loss, 4) if val_loss is not None else None,
        })

    plots = []
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 4))
        xs = [h["epoch"] for h in history]
        ax.plot(xs, [h["train_loss"] for h in history], marker="o", label="Train Loss")
        if any(h["val_loss"] is not None for h in history):
            ax.plot(xs, [h["val_loss"] for h in history], marker="s", label="Val Loss")
        ax.set_title(f"LLM LoRA Loss ({model_name})")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.legend()
        p_path = os.path.join(output_dir, "llm_loss_curve.png")
        fig.tight_layout()
        fig.savefig(p_path, dpi=150)
        plt.close(fig)
        plots.append(p_path)
    except Exception:
        pass

    summary = {
        "output_dir": output_dir,
        "best_checkpoint": output_dir,
        "model_name": model_name,
        "lr": lr,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "epochs": epochs,
        "steps": steps,
        "final_loss": round(last_loss, 4),
        "best_loss": round(best_val_loss, 4),
        "trainable_params": trainable_p,
        "total_params": total_p,
        "history": history,
        "plots": plots,
    }
    with open(os.path.join(output_dir, "training_history.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary
