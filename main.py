import argparse

import torch
import torch.backends.python_native as python_native

python_native.triton.enabled = False

from datasets import load_dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.ft_slm_factory.evaluation.constrained import LabelTrie


MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
DEFAULT_REQUEST = "My card still hasn't arrived after two weeks"


def load_model(adapter):
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        dtype=torch.float16,
        device_map="auto",
    )
    if adapter:
        model = PeftModel.from_pretrained(model, adapter)
    model.generation_config.temperature = None
    model.generation_config.top_p = None
    model.generation_config.top_k = None
    model.eval()
    return model, tokenizer


def predict(model, tokenizer, request, trie=None):
    prompt = (
        "Classify this banking request.\n"
        f"Request: {request}\n"
        "Category:"
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    prompt_length = inputs["input_ids"].shape[1]

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=24,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
            prefix_allowed_tokens_fn=trie.allowed_tokens_fn(prompt_length) if trie else None,
        )

    new_tokens = output[0, prompt_length:]
    text = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    return text.split("\n")[0].strip()


def main():
    parser = argparse.ArgumentParser(description="Classe une requête bancaire avec Qwen")
    parser.add_argument("--request", default=DEFAULT_REQUEST)
    parser.add_argument("--adapter", default=None, help="chemin de l'adaptateur LoRA (absent = modèle de base)")
    parser.add_argument("--constrained", action="store_true", help="force la sortie à être l'un des 77 labels")
    args = parser.parse_args()

    model, tokenizer = load_model(args.adapter)
    trie = None
    if args.constrained:
        labels = load_dataset("PolyAI/banking77")["train"].features["label"].names
        trie = LabelTrie(tokenizer, labels, prefix=" ")

    print(f"Model    : {MODEL_NAME}" + (f" + {args.adapter}" if args.adapter else " (base)"))
    print(f"Request  : {args.request}")
    print(f"Category : {predict(model, tokenizer, args.request, trie)}")


if __name__ == "__main__":
    main()
