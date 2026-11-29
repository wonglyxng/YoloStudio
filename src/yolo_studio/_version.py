"""YoloStudio 项目单一版本源模块。

职责与协作边界：
    作为全仓库唯一版本号定义文件，统一供 `pyproject.toml`（setuptools 动态版本）、
    桌面主窗口标题栏、启动欢迎图、CLI `--version` 选项及 `scripts/build_portable.py`
    （构建产物命名与 `YoloStudio.exe` Windows PE 文件版本属性）共享读取。
    发布新版本时可通过 `build_portable.ps1 --auto-version` 按 Git 提交自动递增版本号并注入
    `__git_commit__` 短哈希（也可使用 `--bump` / `--set-version` 手动指定）。
"""

__version__ = "1.1.0"
__git_commit__ = "19df937"


def format_version_display(include_commit: bool = True) -> str:
    """格式化面向 CLI 与排障日志展示的版本字符串（如 `v1.1.0 (7274225)` 或 `v1.1.0`）。"""
    commit = __git_commit__.strip()
    if include_commit and commit:
        return f"v{__version__} ({commit})"
    return f"v{__version__}"
