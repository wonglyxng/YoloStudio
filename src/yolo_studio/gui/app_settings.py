"""桌面端全局共享设置模型、持久化存储与凭据校验工具。

职责：
    集中维护跨标签页共享的三类应用配置，避免不同页面各自维护一份或互相穿透读取控件：
    1. **AI 大模型配置**（模型接口、常用预设、Base URL、模型名称、思考/推理级别与仅驻留内存的 API Key），
       同时服务「2. 标注工作台」单框局部 AI 精修与「3. 自动智能标注」批量任务；
    2. **本地视觉模型配置**（默认本地 SAM 2.1 收框/点选权重、SAM 3 权重路径与 GPU 加速默认偏好），
       让工作台与自动智能标注共享同一套 SAM 模型；
    3. **通用偏好设置**（标注工作台自动保存/标签显示/保持视野默认状态、启动记住上次目录等）。

运行环境与协作边界：
    运行于 PyQt6 主线程，通过外部注入的 `QSettings` 持久化至 `app/global_settings_json`；
    出于凭据安全约束，手动输入的明文 `api_key` 仅在当前进程内存中共享，绝不写入磁盘配置。
    首次加载若尚未存在全局设置键，会自动从历史 `review_tab/state_json` 无损迁移已有 AI 与 SAM 配置。
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import ipaddress
import json
import os
from pathlib import Path
from urllib.parse import urlparse

from PyQt6.QtCore import QObject, QSettings, pyqtSignal as Signal

from yolo_studio.core.annotation_io import (
    normalize_custom_label_colors,
    set_custom_label_colors,
)
from yolo_studio.core.mllm_reviewer import (
    GEMINI_MODELS,
    OPENAI_MODELS,
    MllmProvider,
    MllmReviewConfig,
    ReasoningEffort,
    resolve_effective_reasoning_effort,
)
from yolo_studio.gui.annotation_canvas import (
    DEFAULT_BOX_FILL_OPACITY,
    DEFAULT_BOX_STROKE_OPACITY,
    DEFAULT_CROSSHAIR_COLOR,
    DEFAULT_CROSSHAIR_DASH,
    DEFAULT_LABEL_FONT_SIZE,
    DEFAULT_LABEL_POSITION,
    clamp_box_opacity,
    clamp_label_font_size,
    normalize_crosshair_color_key,
    normalize_crosshair_dash_key,
    normalize_label_position,
)

APP_SETTINGS_KEY = "app/global_settings_json"
LEGACY_REVIEW_SETTINGS_KEY = "review_tab/state_json"

# 标注工作台右侧检查器布局模式与页签键名（仅控制界面停靠布局，不影响任何标注文件协议）
WORKBENCH_SIDEBAR_MODE_TABBED = "tabbed"
WORKBENCH_SIDEBAR_MODE_SPLIT = "split"
WORKBENCH_SIDEBAR_TABS: tuple[str, ...] = ("classes", "objects", "files")


def normalize_workbench_sidebar_mode(value: object) -> str:
    """规范化工作台右侧检查器布局模式（`tabbed` 单页聚焦 / `split` 三段同屏），未知值回退 `tabbed`。"""
    key = str(value or "").strip().lower()
    if key == WORKBENCH_SIDEBAR_MODE_SPLIT:
        return WORKBENCH_SIDEBAR_MODE_SPLIT
    return WORKBENCH_SIDEBAR_MODE_TABBED


def normalize_workbench_sidebar_tab(value: object) -> str:
    """规范化工作台右侧检查器当前页签键名（`classes` / `objects` / `files`），未知值回退 `files`。"""
    key = str(value or "").strip().lower()
    if key in WORKBENCH_SIDEBAR_TABS:
        return key
    return "files"

_PROVIDER_DISPLAY_NAMES: dict[MllmProvider, str] = {
    MllmProvider.GEMINI: "Google Gemini",
    MllmProvider.OPENAI: "OpenAI 官方",
    MllmProvider.OPENAI_COMPAT: "OpenAI 兼容",
}


def is_local_or_lan_url(base_url: str) -> bool:
    """判断接口 Base URL 是否指向本机或局域网服务（如 Ollama / vLLM，通常免填 API Key）。"""
    raw = base_url.strip()
    if not raw:
        return False
    parsed = urlparse(raw if "://" in raw else f"http://{raw}")
    host = (parsed.hostname or "").strip().lower()
    if not host:
        return False
    if host in {"localhost", "0.0.0.0"} or host.endswith(".local"):
        return True
    try:
        ip = ipaddress.ip_address(host)
        return ip.is_loopback or ip.is_private or ip.is_link_local
    except ValueError:
        return False


@dataclass
class AppPreferences:
    """桌面端全局共享设置快照。

    字段分组与生命周期：
        - AI 大模型：`provider` / `base_url` / `model_name` / `custom_model` / `reasoning_effort` 均持久化；
          `api_key` 仅驻留当前会话内存，保存至 `QSettings` 时强制置空。
        - 本地视觉模型：`sam_model_name` 同时驱动工作台 SAM 点选/收框与智能标注页 SAM 收紧；
          `sam3_weights_path` 留空时由 `resolve_sam3_weights()` 自动发现 `weights/sam3.pt`。
        - 通用偏好：`workbench_*`、`remember_last_dir` 与 `default_prefer_gpu` 控制各页初始默认行为；
          其中 `workbench_crosshair_color` 是十字准星颜色配置键，读写时都会规范化为合法预设；
          `workbench_crosshair_dashed` / `workbench_crosshair_halo` 控制准星线型与黑色描边（默认细虚线、无描边），
          `workbench_crosshair_dash` 为虚线长度预设键（默认 medium：实 8 / 空 4 屏幕像素）。
    """

    # AI 大模型全局配置
    provider: MllmProvider = MllmProvider.GEMINI
    base_url: str = ""
    model_name: str = GEMINI_MODELS[0][0]
    custom_model: bool = False
    reasoning_effort: ReasoningEffort = ReasoningEffort.AUTO
    api_key: str = ""

    # 本地视觉模型配置
    sam_model_name: str = "sam2.1_t.pt"
    sam3_weights_path: str = ""

    # 通用偏好设置
    workbench_auto_save: bool = True
    workbench_show_labels: bool = True
    # 目标框标签字号（pt，范围 6~14，默认 8 参考 X-AnyLabeling）与位置（inside 框内 / outside 框外上方）
    workbench_label_font_size: int = DEFAULT_LABEL_FONT_SIZE
    workbench_label_position: str = DEFAULT_LABEL_POSITION
    # 画框模式 (R/W) 每完成一个矩形框后是否自动切回编辑模式（默认开启防误画；密集手标时可关闭以连续画框）
    workbench_exit_draw_after_box: bool = True
    workbench_keep_view: bool = False
    # 十字准星颜色配置键，取值见 `annotation_canvas.CROSSHAIR_COLOR_PRESETS`，未知值回退白色
    workbench_crosshair_color: str = DEFAULT_CROSSHAIR_COLOR
    # 十字准星线型：True 为细虚线（默认，视觉更轻），False 为实线
    workbench_crosshair_dashed: bool = True
    # 十字准星是否加黑色描边：默认关闭，复杂/高亮背景下可开启提高对比度
    workbench_crosshair_halo: bool = False
    # 十字准星虚线长度配置键（short / medium / long），仅虚线线型下生效，未知值回退 medium
    workbench_crosshair_dash: str = DEFAULT_CROSSHAIR_DASH
    # 目标框填充与描边不透明度（百分比：`fill ∈ [0,80]`，0=仅描边；`stroke ∈ [20,100]`）
    workbench_box_fill_opacity: int = DEFAULT_BOX_FILL_OPACITY
    workbench_box_stroke_opacity: int = DEFAULT_BOX_STROKE_OPACITY
    # 画完矩形框或 SAM 落框后是否自动弹出可搜索类别选择器（默认关闭，不打断连续画同类框）
    workbench_prompt_label_after_draw: bool = False
    # 类别自定义显示颜色映射（{类别名: "#rrggbb"}），不改动 .json 或 classes.txt 协议
    workbench_class_colors: dict[str, str] = field(default_factory=dict)
    # 标注工作台右侧检查器展开状态、布局模式（tabbed 单页聚焦 / split 三段分栏）与当前页签（classes / objects / files）
    workbench_sidebar_visible: bool = True
    workbench_sidebar_mode: str = WORKBENCH_SIDEBAR_MODE_TABBED
    workbench_sidebar_tab: str = "files"
    remember_last_dir: bool = True
    default_prefer_gpu: bool = True

    def clone(self) -> AppPreferences:
        """返回一份独立的配置副本，避免调用方原地修改污染存储内部快照。"""
        return replace(self, workbench_class_colors=dict(self.workbench_class_colors))


def normalize_llm_preferences(prefs: AppPreferences) -> AppPreferences:
    """按当前内置预设与模型能力矩阵规范化 AI 配置（含旧版下线模型迁移与思考级别平滑回退）。"""
    normalized = prefs.clone()
    provider = normalized.provider
    model = normalized.model_name.strip()
    if provider == MllmProvider.OPENAI_COMPAT:
        normalized.base_url = normalized.base_url.strip()
        normalized.model_name = model
    else:
        normalized.base_url = ""
        builtin_models = {
            model_id
            for model_id, _ in (GEMINI_MODELS if provider == MllmProvider.GEMINI else OPENAI_MODELS)
        }
        default_model = GEMINI_MODELS[0][0] if provider == MllmProvider.GEMINI else OPENAI_MODELS[0][0]
        if model in builtin_models:
            normalized.model_name = model
            normalized.custom_model = False
        elif model and normalized.custom_model:
            normalized.model_name = model
        else:
            normalized.model_name = default_model
            normalized.custom_model = False

    effective_effort, _ = resolve_effective_reasoning_effort(
        provider, normalized.model_name, normalized.reasoning_effort
    )
    normalized.reasoning_effort = effective_effort
    normalized.sam_model_name = normalized.sam_model_name.strip() or "sam2.1_t.pt"
    normalized.sam3_weights_path = normalized.sam3_weights_path.strip()
    return normalized


def validate_llm_credentials(prefs: AppPreferences) -> tuple[bool, str]:
    """统一校验当前全局 AI 配置是否满足调用远程或本地 LLM 的前置条件。

    返回 `(是否通过, 失败时的中文引导说明)`；通过时第二项为空字符串。
    """
    model_name = prefs.model_name.strip()
    if not model_name:
        return False, "请先在右上角「⚙ 设置 → AI 大模型」中填写模型名称。"

    manual_key = prefs.api_key.strip()
    if prefs.provider == MllmProvider.GEMINI:
        if not (manual_key or os.environ.get("GEMINI_API_KEY", "").strip()):
            return (
                False,
                "未检测到 Gemini API Key：请在右上角「⚙ 设置 → AI 大模型」中填写 API Key，"
                "或配置环境变量 GEMINI_API_KEY。",
            )
        return True, ""

    if prefs.provider == MllmProvider.OPENAI:
        if not (manual_key or os.environ.get("OPENAI_API_KEY", "").strip()):
            return (
                False,
                "未检测到 OpenAI API Key：请在右上角「⚙ 设置 → AI 大模型」中填写 API Key，"
                "或配置环境变量 OPENAI_API_KEY。",
            )
        return True, ""

    base_url = prefs.base_url.strip()
    if not base_url:
        return False, "请先在右上角「⚙ 设置 → AI 大模型」中填写 OpenAI 兼容接口的 Base URL。"
    if (
        not manual_key
        and not os.environ.get("OPENAI_API_KEY", "").strip()
        and not is_local_or_lan_url(base_url)
    ):
        return (
            False,
            "未检测到 API Key 或环境变量 OPENAI_API_KEY。\n"
            "请在右上角「⚙ 设置 → AI 大模型」中填写 API Key；如使用本地服务请确认 Base URL 为本地或局域网地址。",
        )
    return True, ""


def describe_api_key_status(prefs: AppPreferences) -> tuple[str, str]:
    """返回当前全局 AI 凭据就绪状态的 `(中文摘要, 文字颜色)`，供设置弹窗与智能标注页复用。"""
    if prefs.api_key.strip():
        return "已使用手动填写的 API Key（仅本次会话生效，不落盘明文）", "#1a7f37"

    if prefs.provider == MllmProvider.GEMINI:
        if os.environ.get("GEMINI_API_KEY", "").strip():
            return "已检测到环境变量 GEMINI_API_KEY，API Key 可保持留空", "#1a7f37"
        return "未检测到环境变量 GEMINI_API_KEY，请在设置中填写或配置环境变量", "#9a6700"

    has_openai_env = bool(os.environ.get("OPENAI_API_KEY", "").strip())
    if prefs.provider == MllmProvider.OPENAI:
        if has_openai_env:
            return "已检测到环境变量 OPENAI_API_KEY，API Key 可保持留空", "#1a7f37"
        return "未检测到环境变量 OPENAI_API_KEY，请在设置中填写或配置环境变量", "#9a6700"

    if has_openai_env:
        return "已检测到环境变量 OPENAI_API_KEY，API Key 可保持留空", "#1a7f37"
    if is_local_or_lan_url(prefs.base_url):
        return "当前为本地/局域网服务地址（如 Ollama / vLLM），API Key 可留空直接连接", "#0969da"
    return "未检测到环境变量 OPENAI_API_KEY，请在设置中填写或配置环境变量", "#9a6700"


def format_llm_summary(prefs: AppPreferences) -> str:
    """将当前全局 AI 配置格式化为单行紧凑摘要，供智能标注页与工作台提示展示。"""
    prov_name = _PROVIDER_DISPLAY_NAMES.get(prefs.provider, prefs.provider.value)
    model = prefs.model_name.strip() or "(未填写模型)"
    effort_text = "模型默认" if prefs.reasoning_effort == ReasoningEffort.AUTO else prefs.reasoning_effort.value
    if prefs.provider == MllmProvider.OPENAI_COMPAT and prefs.base_url.strip():
        parsed = urlparse(
            prefs.base_url.strip() if "://" in prefs.base_url else f"http://{prefs.base_url.strip()}"
        )
        host = parsed.netloc or prefs.base_url.strip()
        return f"{prov_name} ({host}) · {model} · 推理: {effort_text}"
    return f"{prov_name} · {model} · 推理: {effort_text}"


def build_llm_probe_config(prefs: AppPreferences, workspace_root: Path) -> MllmReviewConfig:
    """按全局 AI 设置构建用于连通性测试或单框精修的基础 `MllmReviewConfig`。"""
    return MllmReviewConfig(
        images_dir=workspace_root,
        output_dir=workspace_root / "data" / "smart_labeled",
        provider=prefs.provider,
        model_name=prefs.model_name.strip(),
        api_key=prefs.api_key.strip(),
        base_url=prefs.base_url.strip(),
        reasoning_effort=prefs.reasoning_effort,
        sam_model_name=prefs.sam_model_name.strip() or "sam2.1_t.pt",
    )


class AppSettingsStore(QObject):
    """桌面端全局共享配置存储中心（持有内存态、变更信号与 `QSettings` 持久化）。

    生命周期与线程约束：
        仅在 PyQt6 主线程读写；`preferences` 属性始终返回当前快照副本，
        修改必须通过 `set_preferences` / `update` / `restore` / `reset_defaults` 进行，
        以确保订阅标签页同步收到 `changed` 及细粒度分域信号。
    """

    changed = Signal()
    llm_changed = Signal()
    sam_changed = Signal()
    general_changed = Signal()

    def __init__(
        self,
        workspace_root: Path | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.workspace_root = workspace_root
        self._prefs = AppPreferences()
        self._dirty = False

    @property
    def preferences(self) -> AppPreferences:
        """返回当前全局设置的只读快照副本。"""
        return self._prefs.clone()

    @property
    def is_dirty(self) -> bool:
        """当前内存态是否包含尚未写入 `QSettings` 的用户改动。"""
        return self._dirty

    def set_preferences(self, new_prefs: AppPreferences, *, mark_dirty: bool = True) -> bool:
        """用新的 `AppPreferences` 更新存储，并在发生实际变化时发射细粒度与总变更信号。"""
        old = self._prefs
        updated = new_prefs.clone()
        updated.api_key = updated.api_key.strip()
        updated.base_url = updated.base_url.strip()
        updated.model_name = updated.model_name.strip()
        updated.sam_model_name = updated.sam_model_name.strip() or "sam2.1_t.pt"
        updated.sam3_weights_path = updated.sam3_weights_path.strip()
        updated.workbench_crosshair_color = normalize_crosshair_color_key(updated.workbench_crosshair_color)
        updated.workbench_crosshair_dash = normalize_crosshair_dash_key(updated.workbench_crosshair_dash)
        updated.workbench_label_font_size = clamp_label_font_size(updated.workbench_label_font_size)
        updated.workbench_label_position = normalize_label_position(updated.workbench_label_position)
        updated.workbench_exit_draw_after_box = bool(updated.workbench_exit_draw_after_box)
        updated.workbench_box_fill_opacity, updated.workbench_box_stroke_opacity = clamp_box_opacity(
            updated.workbench_box_fill_opacity,
            updated.workbench_box_stroke_opacity,
        )
        updated.workbench_prompt_label_after_draw = bool(updated.workbench_prompt_label_after_draw)
        updated.workbench_class_colors = normalize_custom_label_colors(updated.workbench_class_colors)
        updated.workbench_sidebar_visible = bool(updated.workbench_sidebar_visible)
        updated.workbench_sidebar_mode = normalize_workbench_sidebar_mode(updated.workbench_sidebar_mode)
        updated.workbench_sidebar_tab = normalize_workbench_sidebar_tab(updated.workbench_sidebar_tab)

        llm_diff = (
            old.provider != updated.provider
            or old.base_url != updated.base_url
            or old.model_name != updated.model_name
            or old.custom_model != updated.custom_model
            or old.reasoning_effort != updated.reasoning_effort
            or old.api_key != updated.api_key
        )
        sam_diff = (
            old.sam_model_name != updated.sam_model_name
            or old.sam3_weights_path != updated.sam3_weights_path
        )
        gen_diff = (
            old.workbench_auto_save != updated.workbench_auto_save
            or old.workbench_show_labels != updated.workbench_show_labels
            or old.workbench_label_font_size != updated.workbench_label_font_size
            or old.workbench_label_position != updated.workbench_label_position
            or old.workbench_exit_draw_after_box != updated.workbench_exit_draw_after_box
            or old.workbench_keep_view != updated.workbench_keep_view
            or old.workbench_crosshair_color != updated.workbench_crosshair_color
            or old.workbench_crosshair_dashed != updated.workbench_crosshair_dashed
            or old.workbench_crosshair_halo != updated.workbench_crosshair_halo
            or old.workbench_crosshair_dash != updated.workbench_crosshair_dash
            or old.workbench_box_fill_opacity != updated.workbench_box_fill_opacity
            or old.workbench_box_stroke_opacity != updated.workbench_box_stroke_opacity
            or old.workbench_prompt_label_after_draw != updated.workbench_prompt_label_after_draw
            or old.workbench_class_colors != updated.workbench_class_colors
            or old.workbench_sidebar_visible != updated.workbench_sidebar_visible
            or old.workbench_sidebar_mode != updated.workbench_sidebar_mode
            or old.workbench_sidebar_tab != updated.workbench_sidebar_tab
            or old.remember_last_dir != updated.remember_last_dir
            or old.default_prefer_gpu != updated.default_prefer_gpu
        )
        if not (llm_diff or sam_diff or gen_diff):
            return False

        self._prefs = updated
        set_custom_label_colors(updated.workbench_class_colors)
        # 明文 API Key 不落盘，仅当持久化字段变化时置位脏标记
        persisted_diff = (
            old.provider != updated.provider
            or old.base_url != updated.base_url
            or old.model_name != updated.model_name
            or old.custom_model != updated.custom_model
            or old.reasoning_effort != updated.reasoning_effort
            or sam_diff
            or gen_diff
        )
        if mark_dirty and persisted_diff:
            self._dirty = True
        if llm_diff:
            self.llm_changed.emit()
        if sam_diff:
            self.sam_changed.emit()
        if gen_diff:
            self.general_changed.emit()
        self.changed.emit()
        return True

    def update(self, *, mark_dirty: bool = True, **fields: object) -> bool:
        """按关键字增量更新部分配置字段并触发对应变更信号。"""
        updated = replace(self._prefs, **fields)  # type: ignore[arg-type]
        return self.set_preferences(updated, mark_dirty=mark_dirty)

    def reset_defaults(self, *, keep_api_key: bool = False) -> bool:
        """将全部全局设置恢复为出厂默认值。"""
        fresh = AppPreferences()
        if keep_api_key:
            fresh.api_key = self._prefs.api_key
        return self.set_preferences(fresh, mark_dirty=True)

    def save(self, settings: QSettings, *, force: bool = False) -> None:
        """将全局设置持久化写入 `QSettings`（强制剥离明文 `api_key`，绝不落盘保存密钥）。"""
        if not force and not self._dirty:
            return
        p = self._prefs
        payload: dict[str, object] = {
            "version": 1,
            "provider": p.provider.value,
            "base_url": p.base_url.strip(),
            "model_name": p.model_name.strip(),
            "custom_model": bool(p.custom_model),
            "reasoning_effort": p.reasoning_effort.value,
            "sam_model_name": p.sam_model_name.strip() or "sam2.1_t.pt",
            "sam3_weights_path": p.sam3_weights_path.strip(),
            "workbench_auto_save": bool(p.workbench_auto_save),
            "workbench_show_labels": bool(p.workbench_show_labels),
            "workbench_label_font_size": clamp_label_font_size(p.workbench_label_font_size),
            "workbench_label_position": normalize_label_position(p.workbench_label_position),
            "workbench_exit_draw_after_box": bool(p.workbench_exit_draw_after_box),
            "workbench_keep_view": bool(p.workbench_keep_view),
            "workbench_crosshair_color": normalize_crosshair_color_key(p.workbench_crosshair_color),
            "workbench_crosshair_dashed": bool(p.workbench_crosshair_dashed),
            "workbench_crosshair_halo": bool(p.workbench_crosshair_halo),
            "workbench_crosshair_dash": normalize_crosshair_dash_key(p.workbench_crosshair_dash),
            "workbench_box_fill_opacity": int(p.workbench_box_fill_opacity),
            "workbench_box_stroke_opacity": int(p.workbench_box_stroke_opacity),
            "workbench_prompt_label_after_draw": bool(p.workbench_prompt_label_after_draw),
            "workbench_class_colors": dict(p.workbench_class_colors),
            "workbench_sidebar_visible": bool(p.workbench_sidebar_visible),
            "workbench_sidebar_mode": normalize_workbench_sidebar_mode(p.workbench_sidebar_mode),
            "workbench_sidebar_tab": normalize_workbench_sidebar_tab(p.workbench_sidebar_tab),
            "remember_last_dir": bool(p.remember_last_dir),
            "default_prefer_gpu": bool(p.default_prefer_gpu),
        }
        settings.setValue(APP_SETTINGS_KEY, json.dumps(payload, ensure_ascii=False))
        self._dirty = False

    def restore(self, settings: QSettings) -> bool:
        """从 `QSettings` 恢复全局设置；若尚无新版键则尝试从旧版 `review_tab/state_json` 无损迁移。

        返回值：
            成功解析并恢复（或迁移）配置时返回 `True`，无配置或数据损坏时保持默认并返回 `False`。
            恢复过程不置位 `_dirty`，防止空打开窗口覆写用户配置。
        """
        raw = settings.value(APP_SETTINGS_KEY, "")
        migrated_from_legacy = False
        if not raw or not isinstance(raw, str):
            raw = settings.value(LEGACY_REVIEW_SETTINGS_KEY, "")
            migrated_from_legacy = True
        if not raw or not isinstance(raw, str):
            return False
        try:
            state = json.loads(raw)
        except Exception:
            return False
        if not isinstance(state, dict):
            return False

        prefs = AppPreferences()
        prov_val = str(state.get("provider") or "")
        for prov in MllmProvider:
            if prov.value == prov_val:
                prefs.provider = prov
                break

        saved_url = str(state.get("base_url") or "").strip()
        saved_model = str(state.get("model_name") or "").strip()
        if migrated_from_legacy:
            schema_version = int(state.get("version") or 1)
            explicit_custom = bool(state.get("custom_model", False)) if schema_version >= 2 else False
        else:
            explicit_custom = bool(state.get("custom_model", False))

        prefs.base_url = saved_url
        prefs.model_name = saved_model
        prefs.custom_model = explicit_custom

        effort_val = str(state.get("reasoning_effort") or "")
        for effort in ReasoningEffort:
            if effort.value == effort_val:
                prefs.reasoning_effort = effort
                break

        sam_model = str(state.get("sam_model_name") or "").strip()
        if sam_model:
            prefs.sam_model_name = sam_model
        if not migrated_from_legacy:
            prefs.sam3_weights_path = str(state.get("sam3_weights_path") or "").strip()
            if "workbench_auto_save" in state:
                prefs.workbench_auto_save = bool(state["workbench_auto_save"])
            if "workbench_show_labels" in state:
                prefs.workbench_show_labels = bool(state["workbench_show_labels"])
            if "workbench_label_font_size" in state:
                prefs.workbench_label_font_size = clamp_label_font_size(state["workbench_label_font_size"])
            if "workbench_label_position" in state:
                prefs.workbench_label_position = normalize_label_position(state["workbench_label_position"])
            if "workbench_exit_draw_after_box" in state:
                prefs.workbench_exit_draw_after_box = bool(state["workbench_exit_draw_after_box"])
            if "workbench_keep_view" in state:
                prefs.workbench_keep_view = bool(state["workbench_keep_view"])
            if "workbench_crosshair_color" in state:
                prefs.workbench_crosshair_color = normalize_crosshair_color_key(
                    state["workbench_crosshair_color"]
                )
            if "workbench_crosshair_dashed" in state:
                prefs.workbench_crosshair_dashed = bool(state["workbench_crosshair_dashed"])
            if "workbench_crosshair_halo" in state:
                prefs.workbench_crosshair_halo = bool(state["workbench_crosshair_halo"])
            if "workbench_crosshair_dash" in state:
                prefs.workbench_crosshair_dash = normalize_crosshair_dash_key(state["workbench_crosshair_dash"])
            if "workbench_box_fill_opacity" in state or "workbench_box_stroke_opacity" in state:
                f_op, s_op = clamp_box_opacity(
                    state.get("workbench_box_fill_opacity", DEFAULT_BOX_FILL_OPACITY),
                    state.get("workbench_box_stroke_opacity", DEFAULT_BOX_STROKE_OPACITY),
                )
                prefs.workbench_box_fill_opacity = f_op
                prefs.workbench_box_stroke_opacity = s_op
            if "workbench_prompt_label_after_draw" in state:
                prefs.workbench_prompt_label_after_draw = bool(state["workbench_prompt_label_after_draw"])
            if "workbench_class_colors" in state:
                prefs.workbench_class_colors = normalize_custom_label_colors(state["workbench_class_colors"])
            if "workbench_sidebar_visible" in state:
                prefs.workbench_sidebar_visible = bool(state["workbench_sidebar_visible"])
            if "workbench_sidebar_mode" in state:
                prefs.workbench_sidebar_mode = normalize_workbench_sidebar_mode(
                    state["workbench_sidebar_mode"]
                )
            if "workbench_sidebar_tab" in state:
                prefs.workbench_sidebar_tab = normalize_workbench_sidebar_tab(
                    state["workbench_sidebar_tab"]
                )
            if "remember_last_dir" in state:
                prefs.remember_last_dir = bool(state["remember_last_dir"])
            if "default_prefer_gpu" in state:
                prefs.default_prefer_gpu = bool(state["default_prefer_gpu"])

        normalized = normalize_llm_preferences(prefs)
        # 绝不从磁盘恢复明文 API Key
        normalized.api_key = ""
        self.set_preferences(normalized, mark_dirty=False)
        self._dirty = False
        return True
