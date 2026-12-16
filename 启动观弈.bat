@echo off
setlocal EnableExtensions DisableDelayedExpansion
chcp 65001 >nul
pushd "%~dp0" || exit /b 1

if not exist ".venv\Scripts\pythonw.exe" (
    echo [观弈] 找不到 .venv\Scripts\pythonw.exe，请按 README.md 的“快速开始”配置项目虚拟环境。
    goto failed
)
if not exist "guanyi\ui\__main__.py" (
    echo [观弈] 找不到界面入口。请把此文件留在项目根目录，需要放到桌面时请创建快捷方式。
    goto failed
)

rem 只启动界面，不自动启动模型服务或请求管理员权限。
start "" ".venv\Scripts\pythonw.exe" -m guanyi.ui
if errorlevel 1 (
    echo [观弈] 无法启动界面，请检查项目虚拟环境。
    goto failed
)
popd
exit /b 0

:failed
popd
pause
exit /b 1
