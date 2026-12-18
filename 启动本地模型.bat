@echo off
setlocal EnableExtensions DisableDelayedExpansion
chcp 65001 >nul
pushd "%~dp0" || exit /b 1
set "rc=1"
if not exist ".venv\Scripts\python.exe" (
    echo 请先按 README.md 的快速开始步骤创建 .venv 环境。
    goto done
)
set "mode="
if /i "%~1"=="--check" set "mode=--check"
".venv\Scripts\python.exe" -X utf8 scripts\start_local_model.py %mode%
set "rc=%errorlevel%"
if not "%rc%"=="0" echo [观弈] 未启动新服务，请查看上方提示。
:done
popd
if /i not "%~1"=="--check" pause
exit /b %rc%
