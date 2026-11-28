@echo off
cd /d "%~dp0.."
REM Run once, in cmd, from the repo root. Needs Python 3.10-3.12 and Git on PATH.
python -m venv .venv
call .venv\Scripts\activate
python -m pip install --upgrade pip
REM PyTorch with CUDA: confirm the exact line on https://pytorch.org/get-started/locally/ (Windows, Pip). nvidia-smi shows your driver's max CUDA.
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
python -c "import torch; print('cuda:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
git init
git add -A
git commit -m "initial: dehaze loop scaffold"
REM Keep the laptop awake while plugged in (long runs):
powercfg /change standby-timeout-ac 0
powercfg /change hibernate-timeout-ac 0
echo Setup done. Next: python prep.py --raw ^<path to IDDAW folder^>
