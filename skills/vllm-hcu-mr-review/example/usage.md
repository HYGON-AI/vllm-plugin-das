# 审查示例

在 Plugin 根目录运行。脚本只依赖 Python 3.10+ 和 Git。远程模式另需已登录的 GitHub CLI。
本地示例默认使用已有的 `v0.36.0` 基线，也可通过 `--base` 指定已核实的提交。
选择一个新的输出目录，防止覆盖已有报告。

```bash
python skills/vllm-hcu-mr-review/scripts/mr_review.py local --out-dir ../review-local
python skills/vllm-hcu-mr-review/scripts/mr_review.py local --staged --out-dir ../review-index
python skills/vllm-hcu-mr-review/scripts/mr_review.py list
python skills/vllm-hcu-mr-review/scripts/mr_review.py full --pr 789 --out-dir ../review-789
```

`full` 只读取 GitHub 元数据、获取 Git 对象、生成差异与报告模板，不切换工作分支。
先核对 `meta.json` 的目标、提交、变更文件和 `change.diff`，再填写 `review.md`。
对照源代码与实测日志，确认变更责任边界。以下命令供可信 checkout 使用。

```bash
VLLM_TARGET_ROOT=/path/to/vllm-0.36.0 python -I tools/run_v036_ci.py --tier source --junit source.xml
python -m pytest -q tests/ci/test_v036*.py tests/patch/test_hcu_ci_selector.py
```

若用户要求在原 PR 上发布审查意见，先再次核对 base 和 head 均未变化，再把填写好的报告
作为普通评论发布。请勿发布仅供作者自审的报告。

```bash
gh pr view 789 --repo HYGON-AI/vllm-plugin-das --json baseRefName,baseRefOid,headRefOid
gh pr comment 789 --repo HYGON-AI/vllm-plugin-das --body-file ../review-789/review.md
```
