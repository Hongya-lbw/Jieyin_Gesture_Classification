"""控制台编码修正。

现实问题：Windows 的 cmd / PowerShell 默认代码页是 GBK(936)，Python 输出
emoji（✅⚠️❌）或部分中文时会直接抛 UnicodeEncodeError: 'gbk' codec can't encode。
这在学生的电脑上几乎必然出现，所以在**每个入口脚本**开头统一调用 setup()。

策略：
  1) 把 stdout/stderr 重新配置成 UTF-8（errors="replace" 兜底，绝不因为一个字符崩掉程序）
  2) 尝试把 Windows 控制台代码页切到 65001，让终端本身也能正确显示
"""

from __future__ import annotations

import sys


def setup(fallback_ascii: bool = False) -> None:
    """在脚本入口调用一次。

    fallback_ascii=True 时把 emoji 换成 ASCII 记号（给完全无法显示 UTF-8 的终端）。
    """
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except Exception:
            pass

    if sys.platform == "win32":
        try:
            import ctypes

            ctypes.windll.kernel32.SetConsoleOutputCP(65001)
            ctypes.windll.kernel32.SetConsoleCP(65001)
        except Exception:
            pass

    if fallback_ascii:
        import builtins

        _orig_print = builtins.print

        table = {"✅": "[OK]", "❌": "[FAIL]", "⚠": "[WARN]", "⏭": "[SKIP]", "→": "->", "·": "-"}

        def print(*args, **kwargs):  # type: ignore[no-redef]
            args = tuple(
                _replace(str(a), table) if isinstance(a, str) else a for a in args
            )
            _orig_print(*args, **kwargs)

        builtins.print = print  # type: ignore[assignment]


def _replace(s: str, table: dict[str, str]) -> str:
    for k, v in table.items():
        s = s.replace(k, v)
    return s
