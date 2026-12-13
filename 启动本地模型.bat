@echo off
setlocal EnableExtensions DisableDelayedExpansion
chcp 65001 >nul
rem 从脚本所在的项目根目录启动；无需激活 Python 虚拟环境。
set "server=%LOCALAPPDATA%\Programs\llama.cpp\cuda-b12977\llama-server.exe"
set "model=models\Qwen3.5-4B\Qwen3.5-4B-Q4_K_M.gguf"
set "projector=models\Qwen3.5-4B\mmproj-Qwen3.5-4B-Q8_0.gguf"
set "alias=qwen3.5-4b"
set "port=18080"
set "url=http://127.0.0.1:%port%"
set "rc=1"
pushd "%~dp0" || exit /b 1

echo [观弈] 正在检查本地模型服务 %url% ...
rem 0 = 空闲；10 = 相同别名已就绪；11 = 端口占用或仍在加载。只检查本机，不结束进程。
powershell.exe -NoProfile -NonInteractive -Command ^
  "$ErrorActionPreference='Stop'; $listeners=[Net.NetworkInformation.IPGlobalProperties]::GetIPGlobalProperties().GetActiveTcpListeners();" ^
  "if ($listeners.Port -notcontains %port%) {exit 0};" ^
  "try { $health=Invoke-RestMethod '%url%/health' -TimeoutSec 3 -MaximumRedirection 0;" ^
  "$models=Invoke-RestMethod '%url%/v1/models' -TimeoutSec 3 -MaximumRedirection 0;" ^
  "if ($health.status -eq 'ok' -and $models.data.id -contains '%alias%') {exit 10} } catch {exit 11}; exit 11"
if "%errorlevel%"=="10" goto ready
if "%errorlevel%"=="11" goto occupied
if not "%errorlevel%"=="0" goto check_failed

for %%F in ("%server%" "%model%" "%projector%") do (
    if not exist "%%~fF" (
        echo [错误] 找不到文件："%%~fF"
        echo 请按 docs\本地模型部署与训练指南.md 第 1 节检查安装位置。
        goto done
    )
)
if /i "%~1"=="--check" goto preflight

echo [观弈] 正在加载 %alias% 和视觉投影，首次启动请稍候。
echo [观弈] 加载完成后请保留此窗口，可最小化。按 Ctrl+C 可停止服务。
echo [观弈] 再次双击本脚本可查看服务是否就绪。
"%server%" -m "%model%" --mmproj "%projector%" --alias %alias% ^
  --reasoning off --host 127.0.0.1 --port %port% -c 8192 -np 1 ^
  -ngl 99 --device CUDA0 -fa on -ub 512 -ctk q8_0 -ctv q8_0 ^
  --spec-type ngram-mod --spec-ngram-mod-n-match 6 ^
  --spec-ngram-mod-n-min 8 --spec-ngram-mod-n-max 16 ^
  --ctx-checkpoints 0 --cache-ram 0 --image-max-tokens 1536 ^
  --sleep-idle-seconds 1800 --offline
set "rc=%errorlevel%"
if not "%rc%"=="0" echo [错误] 服务已退出，退出码 %rc%。请查看上方日志，检查显存和 CUDA 运行库。
goto done

:ready
echo [观弈] %alias% 已就绪，无需重复启动。请保留原来的服务窗口。
set "rc=0"
goto done

:occupied
echo [提示] 端口 %port% 已占用，可能正在加载或运行其他模型。未启动第二个服务。
echo 请稍后重试，或查看原服务窗口。不要关闭不认识的进程。
goto done

:check_failed
echo [错误] 无法用 Windows PowerShell 检查端口，未启动服务。
goto done

:preflight
echo [观弈] 端口空闲，启动文件齐全。以下只列出计算设备，不加载模型。
"%server%" --list-devices
set "rc=%errorlevel%"

:done
popd
if /i not "%~1"=="--check" pause
exit /b %rc%
