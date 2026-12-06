import argparse
import json
from pathlib import Path

import torch
import torch.backends.python_native as python_native

python_native.triton.enabled = False

import yaml
from datasets import load_dataset
from peft import PeftModel
from sklearn.metrics import accuracy_score, classification_report, f1_score
from transformers import AutoModelForCausalLM, AutoTokenizer

from constrained import LabelTrie


MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
ADAPTER_PATH = "artifacts/models/qwen-banking77"
REPORT_PATH = "artifacts/reports/evaluation.json"
CONSTRAINED_REPORT_PATH = "artifacts/reports/evaluation_constrained.json"
CONFIG_PATH = "config.yaml"

LABELS = []

UNKNOWN = "unknown"


def training_prompt(request, tokenizer=None):
    return (
        "Classify this banking request.\n"
        f"Request: {request}\n"
        "Category:"
    )


def zero_shot_prompt(request, tokenizer):
    labels = "\n".join(f"- {label}" for label in LABELS)
    messages = [
        {
            "role": "system",
            "content": "You are a banking intent classifier. "
                       "Answer with exactly one category name from the list, nothing else.",
        },
        {
            "role": "user",
            "content": f"Categories:\n{labels}\n\nRequest: {request}\nCategory:",
        },
    ]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )


def normalize(text):
    return text.strip().lower().replace(" ", "_").replace("?", "")


def parse_category(generated_text):
    text = normalize(generated_text)
    by_normalized = {normalize(label): label for label in LABELS}

    first_word = text.split("\n")[0].strip(".\"'`")
    if first_word in by_normalized:
        return by_normalized[first_word]

    found = []
    for key, label in by_normalized.items():
        pos = text.find(key)
        if pos != -1:
            found.append((pos, -len(key), label))
    if found:
        return min(found)[2]

    return UNKNOWN


def generate(model, tokenizer, prompts, batch_size, trie=None, max_new_tokens=24):
    outputs = []
    for start in range(0, len(prompts), batch_size):
        batch = prompts[start:start + batch_size]
        inputs = tokenizer(batch, return_tensors="pt", padding=True).to(model.device)
        prompt_length = inputs["input_ids"].shape[1]
        allowed = trie.allowed_tokens_fn(prompt_length) if trie else None

        with torch.no_grad():
            generated = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                prefix_allowed_tokens_fn=allowed,
            )

        new_tokens = generated[:, prompt_length:]
        outputs.extend(tokenizer.batch_decode(new_tokens, skip_special_tokens=True))

        print(f"  {min(start + batch_size, len(prompts))}/{len(prompts)}", end="\r")
    print()
    return outputs


def evaluate(name, model, tokenizer, requests, expected, prompt_fn, batch_size, trie=None):
    print(f"\n=== {name} ===")
    prompts = [prompt_fn(r, tokenizer) for r in requests]
    raw_outputs = generate(model, tokenizer, prompts, batch_size, trie)
    predicted = [parse_category(o) for o in raw_outputs]

    acc = accuracy_score(expected, predicted)
    f1 = f1_score(expected, predicted, labels=LABELS, average="macro", zero_division=0)
    unknown = predicted.count(UNKNOWN)

    print(f"accuracy : {acc:.3f}")
    print(f"macro F1 : {f1:.3f}")
    print(f"sorties non reconnues : {unknown}/{len(predicted)}")
    print(classification_report(expected, predicted, labels=LABELS, zero_division=0))

    print("Exemples :")
    for request, exp, raw, pred in list(zip(requests, expected, raw_outputs, predicted))[:3]:
        print(f"  Request  : {request}")
        print(f"  Raw      : {raw.strip()!r}")
        print(f"  Expected : {exp} | Predicted : {pred}")

    return {
        "accuracy": acc,
        "macro_f1": f1,
        "unknown_outputs": unknown,
        "samples": [
            {"request": r, "expected": e, "raw_output": o, "predicted": p}
            for r, e, o, p in zip(requests, expected, raw_outputs, predicted)
        ],
    }


def load_test_set(limit):
    dataset = load_dataset("PolyAI/banking77")
    label_names = dataset["test"].features["label"].names

    LABELS[:] = label_names

    test = dataset["test"]
    if limit:
        test = test.shuffle(seed=42).select(range(min(limit, len(test))))

    requests = list(test["text"])
    expected = [label_names[label] for label in test["label"]]
    return requests, expected


def main():
    parser = argparse.ArgumentParser(description="Évaluation avant/après fine-tuning sur Banking77")
    parser.add_argument("--adapter", default=ADAPTER_PATH)
    parser.add_argument("--limit", type=int, default=0, help="nombre max de requêtes test (0 = toutes)")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--report", default=None)
    parser.add_argument("--constrained", action="store_true", help="force la sortie à être l'un des 77 labels")
    args = parser.parse_args()

    minimum_f1 = None
    if Path(CONFIG_PATH).exists():
        config = yaml.safe_load(Path(CONFIG_PATH).read_text())
        minimum_f1 = config.get("evaluation", {}).get("minimum_f1")

    print("Loading Banking77 test split...")
    requests, expected = load_test_set(args.limit)
    print(f"Test samples: {len(requests)}")

    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("Loading base model + LoRA adapter...")
    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        dtype=torch.float16,
        device_map="auto",
    )
    model = PeftModel.from_pretrained(base_model, args.adapter)
    model.generation_config.temperature = None
    model.generation_config.top_p = None
    model.generation_config.top_k = None
    model.eval()

    zero_shot_trie = LabelTrie(tokenizer, LABELS) if args.constrained else None
    finetuned_trie = LabelTrie(tokenizer, LABELS, prefix=" ") if args.constrained else None

    results = {}

    with model.disable_adapter():
        results["base_zero_shot"] = evaluate(
            "AVANT fine-tuning (zero-shot, labels listés)",
            model, tokenizer, requests, expected, zero_shot_prompt, args.batch_size, zero_shot_trie,
        )

    results["finetuned"] = evaluate(
        "APRÈS fine-tuning (LoRA)",
        model, tokenizer, requests, expected, training_prompt, args.batch_size, finetuned_trie,
    )

    print("\n=== Résumé ===")
    print(f"{'modèle':<20} {'accuracy':>9} {'macro F1':>9}")
    for name, res in results.items():
        print(f"{name:<20} {res['accuracy']:>9.3f} {res['macro_f1']:>9.3f}")

    delta = results["finetuned"]["macro_f1"] - results["base_zero_shot"]["macro_f1"]
    print(f"\nGain de F1 vs modèle de base (zero-shot) : {delta:+.3f}")

    if minimum_f1 is not None:
        passed = results["finetuned"]["macro_f1"] >= minimum_f1
        print(f"Seuil config (minimum_f1={minimum_f1}) : {'OK' if passed else 'ÉCHEC'}")

    report_path = Path(args.report or (CONSTRAINED_REPORT_PATH if args.constrained else REPORT_PATH))
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(
        {
            "model": MODEL_NAME,
            "adapter": args.adapter,
            "labels": LABELS,
            "test_samples": len(requests),
            "minimum_f1": minimum_f1,
            "constrained": args.constrained,
            "results": results,
        },
        indent=2,
        ensure_ascii=False,
    ))
    print(f"Rapport détaillé : {report_path}")


if __name__ == "__main__":
    main()
