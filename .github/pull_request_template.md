## 这个 PR 做了什么

<!-- 一句话说明动机；关联 issue 请写 "Closes #123" -->

## 变更类型

- [ ] 修复（bug / 文档错误）
- [ ] 新功能
- [ ] 重构（不改变行为）
- [ ] 评测协议 / 复现实验
- [ ] 数字口径变更（**必须**同步 `指标口径登记表-SSOT.md`）

## 自查清单

- [ ] `python -m pytest tests/ -q` 通过
- [ ] `python tools/run_all_checks.py --allow-dirty` 通过（或说明哪些项因数据缺失跳过）
- [ ] 没有提交数据、权重（除 `raw/README-models.md` 白名单）、日志或本地路径
- [ ] 没有在文档/注释里引入**未经 SSOT 登记**的数字
- [ ] 若改了 `/predict`、`/api/state` 的响应字段，已同步更新契约测试
- [ ] 若改了论文 md，已运行 `python tools/make_journal_docx.py --all` 重建 docx

## 证据（可选但推荐）

<!-- 命令、关键日志、对照数字。负结果同样欢迎贴出来。 -->
