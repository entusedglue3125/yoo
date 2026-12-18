.PHONY: doctor test smoke build serve mcp run install-app uninstall-app

BRAIN_DIR := services/brain
NOTCH_DIR := apps/notch-ui
YOO_BIN := $(BRAIN_DIR)/.venv/bin/yoo

doctor:
	$(YOO_BIN) doctor

test:
	cd $(BRAIN_DIR) && .venv/bin/pytest -v

smoke:
	cd $(BRAIN_DIR) && PYTHONPATH=. .venv/bin/python ../../scripts/smoke_test_perception_actuation.py

build:
	cd $(NOTCH_DIR) && npm run build

serve:
	$(YOO_BIN) serve

mcp:
	$(YOO_BIN) mcp

run:
	./start.sh

install-app:
	./scripts/install-app.sh

uninstall-app:
	./scripts/uninstall-app.sh
