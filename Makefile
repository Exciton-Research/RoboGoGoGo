.DEFAULT_GOAL := help

PORT ?= 8765
ARGS ?=

.PHONY: help robogogogo run workbench setup check doctor packages

help: ## List commands and options
	@awk 'BEGIN {FS = ":.*## "} /^[a-zA-Z_-]+:.*## / {printf "  make %-16s %s\n", $$1, $$2}' Makefile
	@printf '\nOptions: PORT=8765 ARGS="--no-browser" PYTHON=/path/to/python3.12\n'

robogogogo: ## Set up the local environment and launch the robotics workbench
	./robogogogo --port "$(PORT)" $(ARGS)

run: robogogogo ## Alias for robogogogo

workbench: robogogogo ## Alias for robogogogo

setup: check ## Prepare the local environment without starting a server

doctor: ## Check installation without a GPU or model download
	./robogogogo doctor $(ARGS)

check: ## Show installed simulator/model environments without starting a server
	./robogogogo --check

packages: ## List installed content packages in the local workbench workspace
	./robogogogo package list
