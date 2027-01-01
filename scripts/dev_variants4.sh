P=.venv/Scripts/python.exe; T="$P -m src.training.train --lr 3e-3 --steps 2500 --every 1250 --long .4 --unroll 2 --ch 8 --layers 4 --width 64 --bound 3"
$T --tag dev_I --damp .3
$T --tag dev_J --damp .5
$P scripts/dev_compare.py dev_G dev_I dev_J
