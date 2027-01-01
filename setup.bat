@echo off
rem Creates both environments. Needs: uv (https://docs.astral.sh/uv/), NVIDIA driver, openEMS Windows package.
setlocal
cd /d "%~dp0"
where uv >nul 2>nul || (echo uv not found. Install it from https://docs.astral.sh/uv/ and re-run. & exit /b 1)
if not exist .venv uv venv --python 3.11 .venv || exit /b 1
uv pip install --python .venv\Scripts\python.exe -r requirements.txt --index-strategy unsafe-best-match || exit /b 1
.venv\Scripts\python.exe -c "import torch;print('torch',torch.__version__,'CUDA',torch.cuda.is_available())"
if "%OPENEMS_INSTALL_PATH%"=="" (
  echo OPENEMS_INSTALL_PATH is not set. Download the Windows package from https://www.openems.de, unpack it, set the
  echo variable to the folder that contains openEMS.exe, and re-run. openEMS steps are skipped for now.
  exit /b 0
)
if not exist .venv-openems uv venv --python 3.13 .venv-openems || exit /b 1
uv pip install --python .venv-openems\Scripts\python.exe -r requirements-openems.txt || exit /b 1
for %%f in ("%OPENEMS_INSTALL_PATH%\python\*cp313*.whl") do uv pip install --python .venv-openems\Scripts\python.exe "%%f" || exit /b 1
.venv-openems\Scripts\python.exe simulations\benchmarks\smoke_openems.py
