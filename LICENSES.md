# 许可范围 / Licensing

本项目按“代码、数据、文档”分别授权，避免把不同性质的资产混在同一个许可证里。

| 内容 | 路径 | 许可证 |
|---|---|---|
| 代码 | `src/`、`web/`、`mockup/`、根目录脚本 | **MIT**（见 `LICENSE`） |
| 模型权重 | `models/seal_mlp.npz`、`labels.json`、`norm_stats.json` 等 | **MIT** |
| 数据集 | `data/raw/`（手部关键点 CSV + meta.json） | **CC BY 4.0** |
| 文档 | `README*.md`、`RUN.md`、`DESIGN.md` | **CC BY 4.0** |
| 第三方组件 | MediaPipe、OpenCV、scikit-learn、NumPy 等 | 各自许可证，见 `THIRD_PARTY_NOTICES.md` |

- CC BY 4.0 全文：<https://creativecommons.org/licenses/by/4.0/>
- 如果你希望**禁止商业使用**数据集/文档，可把上表中的 CC BY 4.0 改为
  **CC BY-NC-SA 4.0**；但请注意它不属于 OSI 定义的“开源”，代码仍可保持 MIT。
- 《火影忍者》的角色、标志、截图等**不在**本项目许可证覆盖范围内；
  本项目仅在文字中把它作为“结印文化”的灵感来源，不包含官方素材，也不与权利方存在关联。
- 数据只包含 21 个手部关键点坐标和采集元信息，**不包含照片或人脸图像**。
  如果学校/家长对数据公开有额外要求，请在发布前删除 `data/raw/`，只保留模型与代码。
