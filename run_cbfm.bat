@echo off
rem CBFM-enhanced baselines; needs the results of run_3d.bat
set P=.venv\Scripts\python.exe
%P% experiments\cbfm3d.py run cal test shapes tight eps12 freq size16 finecal fine finetight || exit /b 1
%P% experiments\cbfm3d.py iter || exit /b 1
%P% experiments\cbfm_stats.py || exit /b 1
%P% experiments\cbfm_time.py free8 free16 fine8 fine10
