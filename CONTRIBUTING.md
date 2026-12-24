# 贡献与开发指南

## 开发环境初始化

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
```

## 提交前质量门禁

所有变更在提交前均应通过以下四项检查：

```bash
ruff check .
ruff format --check .
pytest -q
python -m build
```

## 代码分层与测试规范

- **模块化原则**：新增实现必须放入 `src/vive_tag_tracker/` 对应分层子包（`core` / `data` / `tracking` / `hands` / `visualization` / `reporting` / `pipeline` / `cli`），不要向顶层兼容别名文件添加业务逻辑。详见 [docs/architecture.md](docs/architecture.md)。
- **测试分层**：测试位于 `tests/`，按 `unit/`、`integration/`、`regression/` 组织。所有测试均使用合成轨迹、临时 Parquet 与合成视频，**不依赖任何私有采集数据**。
- **回归要求**：涉及坐标变换、时间同步、重定位分段、质量状态或数据集重建逻辑的修改，必须附带对应回归测试。

## 提交与数据安全规范

- 提交信息应清晰说明问题背景、行为变化与验证方式。
- **严禁提交**：真实采集数据集、个人本机路径、实测安装参数、访问令牌或本地处理产物。仓库内的公开配置模板须保持未标定状态。设备矩阵保存在 `configs/local.camera.json` 或 `VIVE_CAMERA_CONFIG` 指向的本地文件中。批次清单及特定服务器的运维脚本独立维护。

## 启用 GitHub Actions CI

`ci/github-actions.yml` 提供了 Python 3.10 / 3.12 的 Lint、格式检查、测试覆盖率与构建流水线模板。使用具备 `workflow` 权限的凭据移至 `.github/workflows/ci.yml` 即可启用：

```bash
mkdir -p .github/workflows
git mv ci/github-actions.yml .github/workflows/ci.yml
git commit -m 'ci: enable GitHub Actions checks'
git push
```
