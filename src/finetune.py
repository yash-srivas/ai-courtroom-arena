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
):
    """Fine-tune the NLI cross-encoder with LoRA on SciFact claim-evidence pairs."""
    if not train_examples:
        raise ValueError("train_examples must not be empty.")
    import torch
    from peft import LoraConfig, TaskType, get_peft_model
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

    steps, last_loss = 0, 0.0
    for _ in range(epochs):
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
            steps += 1

    os.makedirs(output_dir, exist_ok=True)
    model.save_pretrained(output_dir)
    tok.save_pretrained(output_dir)
    return {
        "output_dir": output_dir,
        "steps": steps,
        "final_loss": round(last_loss, 4),
        "trainable_params": trainable_p,
        "total_params": total_p,
    }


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
):
    """Fine-tune the courtroom generator LLM with LoRA on grounded JSON examples."""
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

    steps, last_loss = 0, 0.0
    optimizer.zero_grad()
    for _ in range(epochs):
        for i in range(0, len(train_examples), batch_size):
            batch = train_examples[i : i + batch_size]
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

            loss = model(input_ids=ids_pad, attention_mask=attn_mask, labels=lbl_pad).loss / grad_accum
            loss.backward()
            last_loss = float(loss.item() * grad_accum)
            steps += 1
            if steps % grad_accum == 0:
                optimizer.step()
                optimizer.zero_grad()
    if steps % grad_accum != 0:
        optimizer.step()
        optimizer.zero_grad()

    os.makedirs(output_dir, exist_ok=True)
    model.save_pretrained(output_dir)
    tok.save_pretrained(output_dir)
    return {
        "output_dir": output_dir,
        "steps": steps,
        "final_loss": round(last_loss, 4),
        "trainable_params": trainable_p,
        "total_params": total_p,
    }
