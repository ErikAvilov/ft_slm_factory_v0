PYTHON  ?= .venv/bin/python
ADAPTER ?= artifacts/models/qwen-banking77
REQUEST ?= My card still hasn't arrived after two weeks

.PHONY: help base train finetuned evaluate plot

help:
	@echo "make base       - lance le modèle de base sur REQUEST"
	@echo "make train      - fine-tune le modèle sur Banking77"
	@echo "make finetuned  - lance le modèle + adaptateur LoRA (ADAPTER) sur REQUEST"
	@echo "make evaluate   - F1 avant/après fine-tuning"
	@echo "make plot       - graphe interactif du F1 (survol = détails)"
	@echo ""
	@echo "ex: make finetuned REQUEST=\"I was charged twice for a payment\""

base:
	$(PYTHON) main.py --request "$(REQUEST)"

train:
	$(PYTHON) src/ft_slm_factory/training/train.py

finetuned:
	$(PYTHON) main.py --request "$(REQUEST)" --adapter $(ADAPTER)

evaluate:
	$(PYTHON) src/ft_slm_factory/evaluation/evaluate.py --adapter $(ADAPTER)

plot:
	$(PYTHON) src/ft_slm_factory/evaluation/plot.py
