PYTHON ?= python3
HERE := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
REPO ?= $(shell git -C "$(HERE)" rev-parse --show-toplevel 2>/dev/null)
.PHONY: build verify source-only verify-source check-env
build verify source-only verify-source:
	$(PYTHON) -B "$(HERE)/repro.py" $@ --repo "$(REPO)" --out "$(OUT)"

check-env:
	$(PYTHON) -B "$(HERE)/check_env.py"
