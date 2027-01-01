#!/bin/sh
while [ ! -f results/raw/framework_jacobi.json ]; do sleep 5; done
PYTHONIOENCODING=utf8 .venv/Scripts/python.exe experiments/framework.py run gsnso_s0 > results/logs/heldout/framework_gsnso_s0.log 2>&1
PYTHONIOENCODING=utf8 .venv/Scripts/python.exe experiments/framework.py table > results/logs/heldout/framework_table.log 2>&1
