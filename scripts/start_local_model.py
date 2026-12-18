"""供启动本地模型.bat 调用。只检查本机，已有服务由用户管理。"""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from guanyi.ai.llm_client import NoRedirect
from guanyi.app.model_settings import SettingsStore, installed_models

PORT = 18080
HOST = "127.0.0.1"
SERVER = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs/llama.cpp/cuda-b12977/llama-server.exe"


def arguments(alias, model):
    args = [str(SERVER), "-m", str(model.file), "--alias", alias]
    if model.projector:
        args.extend(["--mmproj", str(model.projector), "--image-max-tokens", "1536"])
    args.extend(f"""--reasoning off --host {HOST} --port {PORT} -c 8192 -np 1
        -ngl 99 --device CUDA0 -fa on -ub 512 -ctk q8_0 -ctv q8_0
        --spec-type ngram-mod --spec-ngram-mod-n-match 6
        --spec-ngram-mod-n-min 8 --spec-ngram-mod-n-max 16
        --ctx-checkpoints 0 --cache-ram 0 --sleep-idle-seconds 1800 --offline""".split())
    return args


def ready(alias):
    # 禁用代理和重定向，不把本机请求转给其他服务。
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    def query(path):
        with opener.open(f"http://{HOST}:{PORT}/{path}", timeout=3) as response:
            return json.load(response)
    try:
        return (query("health")["status"] == "ok"
                and any(item["id"] == alias for item in query("v1/models")["data"]))
    except (OSError, ValueError, KeyError, TypeError):
        return False


def main(check):
    alias = SettingsStore().load().local_model
    print(f"[观弈] 已选择 {alias}，正在检查本机端口 {PORT}。", flush=True)
    with socket.socket() as probe:
        try:
            probe.bind((HOST, PORT))
        except OSError:
            if ready(alias):
                print(f"{alias} 已就绪，请保留原来的服务窗口。")
                return 0
            print("端口已占用，服务可能仍在加载或运行其他模型。切换前请先手动停止原服务。")
            return 1
    model = installed_models().get(alias)
    if not model:
        print("未找到匹配的 GGUF 权重，请检查 models 目录。自定义别名请自行启动对应的服务。")
        return 1
    if not SERVER.is_file():
        print(f"找不到 {SERVER}，请检查 llama.cpp 安装位置。")
        return 1
    print("模型文件", model.file)
    print("视觉投影", model.projector or "未匹配到唯一投影，仅用于文字分析。")
    if check:
        return subprocess.call([str(SERVER), "--list-devices"])
    print("正在加载，请保留本窗口。按 Ctrl+C 停止服务。", flush=True)
    return subprocess.call(arguments(alias, model))


if __name__ == "__main__":
    try:
        sys.exit(main("--check" in sys.argv))
    except (ValueError, OSError) as error:
        sys.exit(f"无法启动本地模型。{error}")
    except KeyboardInterrupt:
        sys.exit(0)
