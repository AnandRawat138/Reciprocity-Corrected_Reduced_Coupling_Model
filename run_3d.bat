@echo off
rem 3-D study: tests, Mie check, held-out queries, analysis, timing, design example, openEMS comparison
set PY=.venv\Scripts\python.exe
%PY% -m pytest -q tests || exit /b 1
%PY% experiments\mie3d.py || exit /b 1
%PY% experiments\study3d.py cal test shapes tight eps12 freq size16 || exit /b 1
%PY% experiments\fine3d.py finecal fine finetight || exit /b 1
%PY% experiments\reref3d.py finetight || exit /b 1
%PY% experiments\substrate3d.py sub sub16 subfine || exit /b 1
%PY% experiments\analyse3d.py || exit /b 1
%PY% experiments\timing3d.py || exit /b 1
%PY% experiments\timing_ext3d.py fine sub || exit /b 1
%PY% experiments\memory3d.py run || exit /b 1
%PY% experiments\design3d.py || exit /b 1
if exist .venv-openems (
  .venv-openems\Scripts\python.exe experiments\openems3d_cases.py run || exit /b 1
  %PY% experiments\openems3d_cases.py compare || exit /b 1
  %PY% experiments\phase3d.py solve || exit /b 1
  %PY% experiments\phase3d.py compare || exit /b 1
  .venv-openems\Scripts\python.exe experiments\openems_sub_cases.py run || exit /b 1
  %PY% experiments\openems_sub_cases.py compare || exit /b 1
)
