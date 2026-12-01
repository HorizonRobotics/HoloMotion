# Shared by ops/makefiles/Makefile.*: the deployment base (the copied Makefile's directory) holds `current`, the
# active immutable payload (ops/runtime/sync_payload.sh), and every module is read from that payload, so a payload
# switch updates the logic without re-copying the Makefile. Set by the top Makefile before including: HOLODEPLOY_HOME.
SHELL := /bin/bash
.DEFAULT_GOAL := help
CURRENT := $(HOLODEPLOY_HOME)/current
HOLODEPLOY_HELP ?=

.PHONY: help version
help:
	@printf '%s\n' $(HOLODEPLOY_HELP)

version: ## active payload
	@echo "payload $$(readlink $(CURRENT)) version $$(cat $(CURRENT)/VERSION 2>/dev/null)"
