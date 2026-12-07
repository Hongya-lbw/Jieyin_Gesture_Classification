# 贡献指南 / Contributing

感谢你愿意改进这个项目。它首先是一个青少年科创/教学项目，欢迎 Issue、文档修正、示例数据、模型改进和前端交互建议。

## 1. 开发环境

- Windows 10 / 11，Python 3.12（64 位）；
- 运行依赖：`pip install -r requirements.txt`
- 训练依赖：`pip install -r requirements-train.txt`
- 默认路径不需要 TensorFlow；推理使用 NumPy。

```powershell
python -m venv .venv
.\.venv\Scripts\activate
python -m pip install -r requirements.txt
python src\server.py
```

打开 `http://127.0.0.1:8765/`，顶栏可切换「采集数据 / 推理测试」。

## 2. 提交前自检

```powershell
python src\dataset.py check
python src\selftest.py
python -m compileall -q src
# 可选：只对设计原型做结构/语法检查
node mockup\check.js mockup\frontend-mockup.html
```

- 摄像头被占用时，先关闭会议软件/其他识别程序。
- 修改前端后请强制刷新（`Ctrl+F5`）或重启服务。
- 重新训练会覆盖 `models/`；提交前不要误把实验模型当默认模型。

## 3. 代码约定

- 注释/文档用中文为主，标识符用英文；
- 归一化、标签顺序、特征维度必须保持“单一真源”：
  - 归一化：`src/features.py`
  - 标签：`models/labels.json`
  - 特征维度：由模型输入维度决定（63 / 128）
- 前端不重复实现归一化；推理仍在 Python 侧。
- 新增类别/数据时，请同步更新 `DATASET_CARD.md` 与 `MODEL_CARD.md`。

## 4. 数据与隐私

- **不要提交**人脸照片、姓名、联系方式、学校班级等个人信息。
- 数据只使用 21 个手部关键点；如需贡献照片，请先取得监护人/学校同意，并只拍手部。
- 公开数据前请阅读 `DATASET_CARD.md` 的隐私与许可说明。
- 不要提交 `data/_logs/`、`data/_archive/`、`data/_selftest/` 或运行日志。

## 5. 版权与素材

- 不要提交《火影忍者》官方角色图、标志、截图、周边扫描件；
  本项目只在文字中引用“结印文化”作为灵感，详见 `THIRD_PARTY_NOTICES.md`。
- 新增第三方代码/模型/图片时，请注明来源与许可证。
- 使用 AI Agent 辅助生成/修改的代码或文档，请在 PR 描述里说明，并确保你能解释其行为。

## 6. Issue / PR

- Issue 请附：系统版本、Python 版本、复现步骤、报错原文、期望结果；
- PR 请小而聚焦：一个 PR 解决一个问题；
- 涉及模型/数据变更时，请附上 `dataset.py check` 与 `metrics.json` 的前后对比；
- 不要提交密钥、token、个人路径（可用相对路径或占位符）。

## 7. 行为准则

这是一个面向青少年的项目：请保持友善、具体、可执行；不发布羞辱性、歧视性或不适龄的内容。
