@echo off
chcp 65001 >nul
cd /d "%~dp0"

echo ============================================
echo  Step4  Sentence-Transformer 句对基线
echo ============================================
echo.

set HF_ENDPOINT=https://hf-mirror.com
set PYTHONIOENCODING=utf-8

".venv\Scripts\python.exe" step4_sentence_model.py

echo.
echo ============================================
echo  运行结束，产出在 outputs\ 目录（sentence_ 开头）
echo ============================================
pause
