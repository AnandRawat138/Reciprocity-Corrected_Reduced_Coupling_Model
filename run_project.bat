@echo off
rem Data, tests, numerical verification (about 10 minutes on the reference laptop). Every step is resumable.
cd /d "%~dp0"
set PY=.venv\Scripts\python.exe
%PY% -m pytest -q tests || exit /b 1
%PY% scripts\download_data.py || exit /b 1
%PY% scripts\generate_dataset.py || exit /b 1
if exist .venv-openems (
  .venv-openems\Scripts\python.exe simulations\benchmarks\mie_openems.py
  .venv-openems\Scripts\python.exe experiments\run_openems_cases.py
)
%PY% experiments\convergence.py
%PY% experiments\fresnel_reference.py
