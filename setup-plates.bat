@echo off
cd /d %~dp0
call .venv\Scripts\activate
python --version
echo.
echo Installing plate support. This can take a few minutes...
pip install huggingface_hub
pip install paddlepaddle
pip install paddleocr
echo.
echo ===== CHECK =====
python -c "import huggingface_hub; print('huggingface_hub: OK')" 2>nul || echo huggingface_hub: FAILED
python -c "import paddle; print('paddlepaddle: OK')" 2>nul || echo paddlepaddle: FAILED
python -c "import paddleocr; print('paddleocr: OK')" 2>nul || echo paddleocr: FAILED
echo.
echo If all three say OK, close the VISION-X windows and run run.bat.
echo If any says FAILED, take a screenshot of this whole window and send it.
pause
