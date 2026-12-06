from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer

import torch
import torch.backends.python_native as python_native

python_native.triton.enabled = False


MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

OUTPUT_DIR = "artifacts/models/qwen-banking77"


def main():
    print("Loading Banking77...")

    dataset = load_dataset("PolyAI/banking77")

    label_names = dataset["train"].features["label"].names

    train_dataset = dataset["train"]

    def format_example(row):
        label_name = label_names[row["label"]]

        text = (
            "Classify this banking request.\n"
            f"Request: { row['text'] }\n"
            f"Category: { label_name }"
        )

        return {"text": text}

    train_dataset = train_dataset.map(format_example)

    print(train_dataset.select(range(3)))

    print("Loading tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    print("Loading model...")

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        device_map="auto",
    )


    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
        ],
        task_type="CAUSAL_LM",
    )

    training_config = SFTConfig(
        output_dir=OUTPUT_DIR,
        num_train_epochs=1,
        per_device_train_batch_size=1, # Ma carte graphique est trop faible donc je mets 1
        gradient_accumulation_steps=8,
        learning_rate=2e-4,
        max_length=128, # taille maximale de token attendue
        fp16=True,
        logging_steps=10,
        save_strategy="epoch",
        report_to="none",
        dataset_text_field="text",
    )

    trainer = SFTTrainer(
        model=model,
        train_dataset=train_dataset,
        peft_config=lora_config,
        args=training_config,
        processing_class=tokenizer,
    )

    trainer.train()

    print(f"Training samples: {len(train_dataset)}")
    print(f"GPU available: {torch.cuda.is_available()}")

    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    trainer.save_model(OUTPUT_DIR)

    print("Training finished.")


if __name__ == "__main__":
    main()
