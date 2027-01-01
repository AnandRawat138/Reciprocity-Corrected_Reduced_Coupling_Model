P=.venv/Scripts/python.exe; T="$P -m src.training.train --lr 3e-3 --steps 2500 --every 500 --long .33 --unroll 2"
$T --tag dev_B --ch 8 --layers 2 --width 48
$T --tag dev_C --ch 8 --layers 1 --width 48
$T --tag dev_A --ch 16 --layers 4 --width 64
$P scripts/dev_compare.py gsnso_s0 dev_A dev_B dev_C
