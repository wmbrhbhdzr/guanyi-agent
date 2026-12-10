# 杀戮尖塔2视觉适配资料

用途：给截图识别提供公开的外形→名称参照与界面显示约定，不是读取游戏内存/存档的通道。
在“杀戮尖塔2”适配下，云端识图附加4张敌人外形和11张状态图。本地识图优先读取 `data/power-gallery/manifest.json` 中的263个透明状态模板（缺少本机缓存时退回清单中 kind 为 power 的11个随库模板），定位当前画面战斗区域的血条，再按图标槽位比较多个缩放、位置以及前景相对背景的对比度增益。只有颜色误差足够小、明显显著于背景且能区分次优候选时才采用名称。匹配证据和是否采用记录在识别结果的 `icon_gallery`，`raw_response` 保留本地模型原始输出。
匹配候选和来自本次截图的状态栏放大图会交给本机模型核对数值。敌人须能按血条数量及从左到右的序号关联；绑定不明应请玩家核对。局面命名优先采用可关联的悬停标题。通用识别不启用 STS2 图标匹配。

图片来源：[Spire Codex](https://spire-codex.com)，清单`references.json`逐项保存源地址和SHA-256。
身份元数据源自 `https://spire-codex.com/api/monsters?lang=zhs`；图片版权归Mega Crit Games，
本项目仅用少量社区公开参考图辅助课程研究，沿用现有知识库来源说明。
随仓库附带外骨骼虫、缩小甲虫、熟睡甲虫、虱虫之祖四张图。云端仍使用这个小集合。本地模式另有完整的稳定版敌人外形缓存。

### 本地敌人外形图库

中文稳定数据目录快照 `198a4ea1446c6e4e62a39aba46baa9a8c8776519` 有 115 个敌人条目（82 普通、18 精英、15 Boss）。本机已取回全部 113 个不同图片地址。对手的三个型号共用占位图，碾碎爪和火箭的两个文件内容相同，因此当前有 110 个可供独立比对的身份模板。稳定目录的 PNG 和 WebP 均纳入；可选的测试版替代图不参与识别。[上游中文清单](https://github.com/ptrlrd/spire-codex/blob/198a4ea1446c6e4e62a39aba46baa9a8c8776519/data/zhs/monsters.json)

游戏图片缓存在 `data/monster-gallery/assets/`，`manifest.json` 记录条目、来源、图像尺寸、校验值及未参与命名的原因。游戏美术版权归 Mega Crit Games。新设备在项目根目录执行下列命令即可重建缓存。运行时从磁盘读取；缺少缓存清单时，使用仓库附带的四张图。

```powershell
# 安装项目依赖，包括用于外形特征匹配的 OpenCV 无界面版
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
# 按固定版本拉取中文条目和外形图；默认复用已有图片，--refresh 会重新下载
.\.venv\Scripts\python.exe scripts/sync_sts2_monsters.py
```

本地识图在每条敌人血条上方搜索可见外形，检查多个局部特征能否同时按相同的旋转、缩放、位移对齐。高于阈值且明显优于次选的名称作为候选提示送给 Qwen。若血条数和模型的敌人数不同，跳过按位置回填；若候选与识别名称冲突，提示悬停核对。识别记录的 `monster_gallery` 含实际索引规模、逐血条搜索区域、候选名及匹配证据。

### 本地状态图标图库

同一上游快照 `198a4ea1446c6e4e62a39aba46baa9a8c8776519` 的 `data/zhs/powers.json` 共有 265 个状态条目。本机同步后，`HYPERBEAM_FOCUS_DOWN` 无图标路径（`no_image`），`SHACKLING_POTION` 与中文条目 `DARK_SHACKLES`（黑暗镣铐）共用同一图片哈希并归并为 `duplicate_alias`，其余 **263 个状态图标**均作为可独立比对的模板缓存在 `data/power-gallery/assets/`（其中5组共享显示名的不同图标按各自 `rule_id` 分别建模板，不互相覆盖）。新设备可执行以下命令重建本地状态图标缓存；缺少缓存时自动退回随库附带的 11 张状态图：

```powershell
.\.venv\Scripts\python.exe scripts/sync_sts2_powers.py
```

增减益原始资料 `data/knowledge_raw/powers.json` 有257项，含图标路径、Buff/Debuff分类及计数类型。
首批8项为难以杀灭、力量、易伤、虚弱、脆弱、敏捷、荆棘、中毒。
2026-12-08 从 Spire Codex 补入势不可当（JUGGERNAUT，角盔）和薪火之源（PYRE，火球）；2026-12-09 按稳定快照 `198a4ea1446c6e4e62a39aba46baa9a8c8776519` 补入逃脱大师（ESCAPE_ARTIST，锁头）。这些在旧原始表中均有记录，先前的视觉清单缺对应图标。参考图文件、下载地址、SHA-256 及中文元数据版本见 `references.json`。清晰的悬停文字可用于复核小图标。
名称可依据图标匹配，数值只读当前截图，不因stack_type=Single/Counter而擅自补1或补0。
难以杀灭的可见数值表示单次伤害/生命减少上限，不称作“层数”。状态元数据不代表已触发的对局效果。

`card_rules.json`来源为既有本地原始卡牌数据及 `https://spire-codex.com/api/cards?lang=zhs`。
收录笨拙（CLUMSY）：诅咒、不能被打出、虚无。原始费用-1不是普通能量费用，统一表示为null。
规则字段只在精确识别出卡名后补充，并用rules_source和normalizations标明来源；不把资料当作直接OCR结果。
当前仅支持基础规则，特殊遗物/临时效果使诅咒可打出的情况暂未覆盖。

适配程序位于`guanyi/vision/profiles.py`，与通用模型通信层分开，后续PVZ等游戏应增加独立适配。
