@echo off
cd /d %~dp0
python -m venv .venv || (echo Python 3.10+ is required & pause & exit /b 1)
call .venv\Scripts\activate
python -m pip install -U pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r backend\requirements.txt
cd frontend && call npm install && cd ..
python -c "import torch;print('CUDA available:',torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'running on CPU')"
pause
