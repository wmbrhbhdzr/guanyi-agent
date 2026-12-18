"""桌面模型偏好。与命令行 .env 隔离，不把凭据写入任务、日志或对局。"""
import json
import os
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

from ..ai.llm_client import DEFAULT_BASE_URL, PROJECT_ROOT, LlmClient, load_dotenv
from ..ai.llamacpp import LOCAL_MODEL, LlamaCppTextClient, LlamaCppVisionClient
from ..analysis import config as analysis
from ..vision import config as vision

ROOT = Path(PROJECT_ROOT)
SETTINGS_PATH = ROOT / "secrets" / "desktop.json"


@dataclass(frozen=True)
class LocalModel:
    file: Path
    projector: Path | None


def installed_models(directory=ROOT / "models"):
    """保留已发布的两个别名。其他权重按文件名区分，不将投影当成模型。"""
    aliases = {"Qwen3.5-4B-Q4_K_M": "qwen3.5-4b", "Qwen3VL-2B-Instruct-Q4_K_M": "qwen3-vl-2b"}
    models = {}
    for path in sorted(directory.rglob("*.gguf")):
        if path.name.lower().startswith("mmproj") or not path.is_file():
            continue
        projections = list(path.parent.glob("mmproj*.gguf"))
        projector = projections[0] if len(projections) == 1 else None
        alias = aliases.get(path.stem, path.stem.lower())
        if alias in models:
            alias = path.relative_to(directory).with_suffix("").as_posix()
        models[alias] = LocalModel(path, projector)
    return models


def base_address(value):
    address = value.strip().rstrip("/")
    try:
        parts = urlsplit(address)
        valid = (parts.scheme == "https" and parts.hostname and parts.username is None
                 and not parts.query and not parts.fragment and parts.port != 0
                 and not any(ch.isspace() or ch == "\\" for ch in address))
    except ValueError:
        valid = False
    if not valid:
        raise ValueError("请填写 HTTPS 服务地址，不含账号、查询参数或空格。")
    if parts.path.endswith("/chat/completions"):
        raise ValueError("服务地址请去掉末尾的 /chat/completions，观弈会自动添加。")
    return address


@dataclass(frozen=True)
class CloudSettings:
    base_url: str
    model: str
    # None 只沿用同址的环境密钥，空字符串明确停用该环节的密钥。
    api_key: str | None = field(default=None, repr=False)

    def validated(self):
        if not isinstance(self.model, str) or not self.model.strip() or not self.model.isprintable():
            raise ValueError("请填写模型名称。")
        if self.api_key is not None and not isinstance(self.api_key, str):
            raise ValueError("密钥格式错误。")
        if self.api_key and (not self.api_key.isascii() or not self.api_key.isprintable()
                             or any(ch.isspace() for ch in self.api_key)):
            raise ValueError("密钥包含空格或无效字符，请重新粘贴。")
        return CloudSettings(base_address(self.base_url), self.model.strip(), self.api_key)


@dataclass(frozen=True)
class ModelSettings:
    vision: CloudSettings
    analysis: CloudSettings
    local_model: str = LOCAL_MODEL
    analysis_image: bool = True

    def validated(self):
        if not isinstance(self.local_model, str) or not self.local_model.strip() or not self.local_model.isprintable():
            raise ValueError("请填写本地模型名称。")
        if type(self.analysis_image) is not bool:
            raise ValueError("请检查分析附图设置。")
        return ModelSettings(self.vision.validated(), self.analysis.validated(),
                             self.local_model.strip(), self.analysis_image)


DEFAULT_TRANSPARENCY = 8
MAX_TRANSPARENCY = 75


def _save_json(path, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False)
    try:
        with temp:
            json.dump(fields, temp, ensure_ascii=False, indent=2)
        os.replace(temp.name, path)
    finally:
        Path(temp.name).unlink(missing_ok=True)


class SettingsStore:
    def __init__(self, path=SETTINGS_PATH):
        self.path = Path(path)
        env = load_dotenv()
        self.default_url = (os.getenv("DEEPSEEK_BASE_URL") or env.get("DEEPSEEK_BASE_URL")
                            or DEFAULT_BASE_URL).rstrip("/")
        self._env_key = os.getenv("DEEPSEEK_API_KEY") or env.get("DEEPSEEK_API_KEY", "")

    def key_for(self, settings):
        if settings.api_key is not None:
            return settings.api_key
        return self._env_key if settings.base_url == self.default_url else ""

    def load(self):
        try:
            fields = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {}
            if not isinstance(fields, dict):
                raise ValueError("桌面设置格式错误")
            if "vision" in fields or "analysis" in fields:
                fields["vision"] = CloudSettings(**fields["vision"])
                fields["analysis"] = CloudSettings(**fields["analysis"])
            else:
                # 旧版两项共用一个地址和密钥。只在用户保存时写回新版结构。
                url = fields.pop("base_url", self.default_url)
                key = fields.pop("api_key", None)
                fields["vision"] = CloudSettings(url, fields.pop("vision_model", vision.MODEL), key)
                fields["analysis"] = CloudSettings(url, fields.pop("analysis_model", analysis.MODEL), key)
            return ModelSettings(**fields).validated()
        except (KeyError, TypeError, AttributeError, ValueError) as exc:
            raise ValueError("无法读取桌面设置，请检查 secrets/desktop.json 或重新保存。") from exc

    def save(self, settings):
        _save_json(self.path, asdict(settings.validated()))

    def load_transparency(self):
        # 外观单独存放，拖动滑块不读写模型或尚未保存的密钥。
        try:
            value = json.loads(self.path.with_name("overlay.json").read_text(encoding="utf-8"))["transparency"]
            if type(value) is int and 0 <= value <= MAX_TRANSPARENCY:
                return value
        except (OSError, ValueError, KeyError, TypeError):
            pass
        return DEFAULT_TRANSPARENCY

    def save_transparency(self, value):
        if type(value) is not int or not 0 <= value <= MAX_TRANSPARENCY:
            raise ValueError("透明度超出可用范围。")
        _save_json(self.path.with_name("overlay.json"), {"transparency": value})

    def apply(self, settings, vision_service, analysis_service):
        """两个客户端各自取地址、密钥和模型，不从另一个客户端回退。"""
        for service, endpoint, config in ((vision_service, settings.vision, vision),
                                          (analysis_service, settings.analysis, analysis)):
            service.client = LlmClient(model=endpoint.model, base_url=endpoint.base_url,
                                       api_key=self.key_for(endpoint), max_tokens=config.MAX_TOKENS,
                                       retries=vision.RETRIES)
        analysis_service.attach_image = settings.analysis_image
        vision_service.local_client = LlamaCppVisionClient(settings.local_model)
        analysis_service.local_client = LlamaCppTextClient(settings.local_model)
