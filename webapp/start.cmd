@echo off
chcp 65001 >nul
rem Запуск вебінтерфейсу аналізу датасетів
cd /d "%~dp0"
if not exist "frontend\node_modules" (pushd frontend & call npm install & popd)
if not exist "frontend\dist\index.html" (pushd frontend & call npm run build & popd)
python -m pip install -q -r "backend\requirements.txt"
start "" http://127.0.0.1:8765
cd backend
python -X utf8 -m uvicorn app:app --host 127.0.0.1 --port 8765
