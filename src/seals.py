"""十二地支结印的类别定义。

设计约定（重要）：
    CSV / 文件名 / 命令行统一使用 **ASCII 拼音 id**（zi / chou / yin ...），
    屏幕上显示时才映射成汉字。原因：
      1) Windows 控制台与 OpenCV 的编码链路对中文不友好，容易出乱码；
      2) ASCII id 可直接用于文件名、CSV 列值、JSON key，不会因编码产生歧义；
      3) 前端 labels.json 也用同一套 id，前后端映射只有一份表。
"""

from __future__ import annotations

# (id, 汉字, 排序备注) —— 顺序即前端 labels.json 的默认类别顺序
SEALS: list[tuple[str, str]] = [
    ("zi", "子"),
    ("chou", "丑"),
    ("yin", "寅"),
    ("mao", "卯"),
    ("chen", "辰"),
    ("si", "巳"),
    ("wu", "午"),
    ("wei", "未"),
    ("shen", "申"),
    ("you", "酉"),
    ("xu", "戌"),
    ("hai", "亥"),
]

# 拒识类：无手 / 自然手型。训练时必须包含，否则模型会对一切手型强行给答案。
NONE_ID, NONE_CN = "none", "无"

ID2CN: dict[str, str] = {sid: cn for sid, cn in SEALS}
ID2CN[NONE_ID] = NONE_CN

CN2ID: dict[str, str] = {cn: sid for sid, cn in SEALS}
CN2ID[NONE_CN] = NONE_ID

ALL_IDS: list[str] = [sid for sid, _ in SEALS] + [NONE_ID]

# MVP 批次：原文档 11/19-11/23 要求先做 3-4 个
MVP_IDS: list[str] = ["zi", "chou", "yin", NONE_ID]


def cn(label_id: str) -> str:
    """id -> 汉字；未知 id 原样返回，便于调试。"""
    return ID2CN.get(label_id, label_id)


def resolve(label: str) -> str:
    """允许命令行里直接写汉字或拼音 id。"""
    label = label.strip()
    if label in ID2CN:
        return label
    if label in CN2ID:
        return CN2ID[label]
    raise SystemExit(f"未知类别: {label!r}\n可用: {', '.join(ALL_IDS)}")


if __name__ == "__main__":
    for sid, cn_ in SEALS:
        marker = " (MVP)" if sid in MVP_IDS else ""
        print(f"{sid:6s} {cn_}{marker}")
    print(f"{NONE_ID:6s} {NONE_CN} (MVP)")
