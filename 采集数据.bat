@echo off
chcp 936 >nul
title 结印 - 采集与识别工作台
cd /d "%~dp0"

rem ============================================================
rem  自动选择一个“能跑本项目”的 Python：
rem    1) 项目文件夹里的 .venv
rem    2) 环境变量 SEAL_PYTHON
rem    3) 用户目录下的 conda 环境 seal
rem    4) PATH 里的 python
rem    5) Windows 的 py -3.12
rem  判断标准不是“有没有 Python”，而是能不能导入
rem  mediapipe.python.solutions.hands（本项目依赖这个旧接口）。
rem ============================================================
set "PY="

if not defined PY if exist "%~dp0.venv\Scripts\python.exe" call :try_py "%~dp0.venv\Scripts\python.exe"
if not defined PY if defined SEAL_PYTHON call :try_py "%SEAL_PYTHON%"
if not defined PY if exist "%USERPROFILE%\.conda\envs\seal\python.exe" call :try_py "%USERPROFILE%\.conda\envs\seal\python.exe"
if not defined PY call :try_py python
if not defined PY call :try_py py -3.12

if not defined PY (
  echo [错误] 没有找到能运行本项目的 Python。
  echo.
  echo 本项目需要 Python 3.12 + mediapipe 0.10.x（旧 solutions.hands 接口）。
  echo 请解压后在本文件夹执行：
  echo     python -m venv .venv
  echo     .venv\Scripts\activate
  echo     pip install -r requirements.txt
  echo 或者先激活正确的 conda 环境，再双击本文件；
  echo 也可以设置环境变量 SEAL_PYTHON 指向那个 python.exe。
  pause
  exit /b 1
)

set "PYTHONIOENCODING=utf-8"
echo 使用 Python: %PY%
echo 正在启动采集与识别工作台...
echo 浏览器会自动打开 http://127.0.0.1:8765
echo 如果没打开，请手动访问这个地址。
echo 关闭本窗口即停止服务。
echo.

%PY% "src\server.py" %*

chcp 936 >nul
echo.
echo Server stopped.
pause
exit /b 0

rem ------------------------------------------------------------
rem  子程序：尝试一个解释器，只有 mediapipe 的 hands 接口可用才采用
rem ------------------------------------------------------------
:try_py
%* -c "import mediapipe; from mediapipe.python.solutions import hands" >nul 2>nul
if not errorlevel 1 set "PY=%*"
goto :eof
