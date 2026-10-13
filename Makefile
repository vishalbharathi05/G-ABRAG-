# G-ABRAG — every target delegates to make.py so that Linux/macOS (`make all`)
# and Windows (`python make.py all`) run exactly the same steps.
PY ?= python

.PHONY: setup test reproduce traces signals fusion run ablate stats figures tables paper check all

setup reproduce traces signals fusion run ablate stats figures tables paper check test:
	$(PY) make.py $@

all:
	$(PY) make.py all
