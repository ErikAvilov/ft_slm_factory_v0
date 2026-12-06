PYTHON      ?= .venv/bin/python
ADAPTER     ?= artifacts/models/qwen-banking77
REQUEST     ?= My card still hasn't arrived after two weeks
CONSTRAINED ?=

CONSTRAINED_FLAG = $(if $(CONSTRAINED),--constrained)
REPORT = artifacts/reports/evaluation$(if $(CONSTRAINED),_constrained).json

.PHONY: help base train finetuned evaluate plot

help:
	@echo "make base       - lance le modèle de base sur REQUEST"
	@echo "make train      - fine-tune le modèle sur Banking77"
	@echo "make finetuned  - lance le modèle + adaptateur LoRA (ADAPTER) sur REQUEST"
	@echo "make evaluate   - F1 avant/après fine-tuning"
	@echo "make plot       - graphe interactif du F1 (survol = détails)"
	@echo ""
	@echo "CONSTRAINED=1 force la sortie à être l'un des 77 labels (base, finetuned, evaluate, plot)"
	@echo ""
	@echo "ex: make finetuned REQUEST=\"I was charged twice for a payment\""
	@echo "    make evaluate CONSTRAINED=1 && make plot CONSTRAINED=1"

base:
	$(PYTHON) main.py --request "$(REQUEST)" $(CONSTRAINED_FLAG)

train:
	$(PYTHON) src/ft_slm_factory/training/train.py

finetuned:
	$(PYTHON) main.py --request "$(REQUEST)" --adapter $(ADAPTER) $(CONSTRAINED_FLAG)

evaluate:
	$(PYTHON) src/ft_slm_factory/evaluation/evaluate.py --adapter $(ADAPTER) $(CONSTRAINED_FLAG)

plot:
	$(PYTHON) src/ft_slm_factory/evaluation/plot.py --report $(REPORT)
