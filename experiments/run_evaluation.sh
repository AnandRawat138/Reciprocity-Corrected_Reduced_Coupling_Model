#!/bin/sh
# Waits for the training queue, then runs every evaluation in sequence on an otherwise idle GPU.
P=.venv/Scripts/python.exe
until grep -q "QUEUE COMPLETE" results/logs/queue.log; do sleep 10; done
for s in accuracy trace calibrate ensemble openems timing scaling; do $P experiments/evaluate.py $s || echo "FAILED $s"; done
$P experiments/fresnel_gsnso.py || echo "FAILED fresnel"
$P experiments/extras.py austria design || echo "FAILED extras"
echo EVALUATION COMPLETE
