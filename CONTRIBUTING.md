# 开发

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[dev,preview]'
ruff check .
ruff format --check .
pytest
python -m build
```

测试使用临时生成的轨迹、Parquet 和标签视频，不依赖私有采集数据。涉及坐标变换、时间同步、重定位、质量状态或文件重建的修改，应附带对应回归测试。

提交时说明问题、行为变化和验证方式。不要提交实际数据集、个人路径、安装测量结果、访问令牌或本地处理输出。公开配置应保持未标定状态。

## GitHub Actions

`ci/github-actions.yml` 提供 Python 3.10 / 3.12 的格式检查、测试和构建任务。当前文件是配置模板，尚未启用自动运行。使用具有 `workflow` 写权限的 GitHub 授权后，将其移入 `.github/workflows/ci.yml` 并提交，即可启用：

```bash
mkdir -p .github/workflows
git mv ci/github-actions.yml .github/workflows/ci.yml
git commit -m 'ci: enable GitHub Actions checks'
git push
```
