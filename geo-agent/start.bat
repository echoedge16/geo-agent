@echo off
cd /d "%~dp0"
echo [1/3] 准备虚拟环境...
if not exist ".venv\Scripts\python.exe" (
    python -m venv .venv
)
call ".venv\Scripts\activate.bat"

echo [2/3] 安装依赖（首次较慢）...
python -m pip install -r requirements.txt -q

echo [3/3] 启动服务： http://127.0.0.1:8000
start "" http://127.0.0.1:8000
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
