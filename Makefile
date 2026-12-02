# G-ABRAG — every target delegates to make.py so that Linux/macOS (`make all`)
# and Windows (`python make.py all`) run exactly the same steps.
PY ?= python

.PHONY: setup test reproduce traces signals fusion run ablate stats figures tables web paper check verify all

setup reproduce traces signals fusion run ablate stats figures tables web paper check test verify:
	$(PY) make.py $@

all:
	$(PY) make.py all
