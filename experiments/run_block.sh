#!/bin/sh
# Stronger classical baseline through all held-out tests (all methods re-timed together), then the remaining training and evaluation.
P=.venv/Scripts/python.exe; L=results/logs/heldout; export PYTHONIOENCODING=utf8
$P experiments/evaluate.py trace op=block > $L/trace_block.log 2>&1; $P experiments/evaluate.py calibrate > $L/calibrate.log 2>&1; echo "BLOCK TRACE done $(date +%T)"
$P experiments/evaluate.py timing > $L/timing.log 2>&1; echo "TIMING done $(date +%T)"
$P experiments/evaluate.py scaling scaling_matched > $L/scaling.log 2>&1; $P experiments/extras.py austria design > $L/extras.log 2>&1; echo "BLOCK COMPLETE $(date +%T)"
$P experiments/run_training.py > results/logs/queue.log 2>&1; grep FAILED results/logs/queue.log; echo "TRAINING done $(date +%T)"
for t in abl_nogeo abl_sup abl_res; do $P experiments/evaluate.py trace op=$t > $L/trace_$t.log 2>&1 & done; wait
for t in gsnso_s1 gsnso_s2; do $P experiments/evaluate.py trace op=$t > $L/trace_$t.log 2>&1 & done
rm -f results/raw/accuracy.json; $P experiments/evaluate.py accuracy > $L/accuracy.log 2>&1 & wait
$P experiments/evaluate.py calibrate ensemble > $L/ensemble.log 2>&1
echo "REMAINING COMPLETE $(date +%T)"; grep -l Traceback $L/*.log
