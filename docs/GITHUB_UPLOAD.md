# GitHub 上传说明

这个项目适合上传源码、实验协议、实验报告和目录索引。模型权重、训练检查点、数据集、日志和大型运行结果保留在本地。

## 上传前检查

在 `LLM-Inference` 目录运行：

~~~bash
git status --short
git check-ignore -v models/Qwen3-8B 2>/dev/null || true
git check-ignore -v experiments/category_draft_recovery/training 2>/dev/null || true
~~~

确认以下内容没有进入待提交列表：

- 模型权重和量化权重
- 训练检查点
- 原始数据集和下载缓存
- results/、runs/、logs/ 等运行产物
- 本地虚拟环境和上游仓库
- 访问凭据、服务日志和临时输出

## 推荐的上传内容

~~~text
README.md
.gitignore
experiments/**/IDEA.md
experiments/**/README.md
experiments/**/REPORT.md
experiments/**/PROTOCOL.md
experiments/**/REPRODUCE.md
experiments/**/*.py
docs/
deployment/
tools/
~~~

`references/` 默认被忽略，因为其中包含上游源码。需要公开某个上游实现时，应先确认许可证和上游仓库的分发要求。

## 创建独立仓库

当前工作区的 Git 根目录位于上层目录。若要把 `LLM-Inference` 作为独立 GitHub 仓库，先在该目录初始化新的仓库：

~~~bash
cd LLM-Inference
git init
git add README.md .gitignore experiments docs deployment tools
git status
git commit -m "Document inference research experiments"
git branch -M main
git remote add origin <your-github-repository-url>
git push -u origin main
~~~

第一次提交前先检查 `git status`。如果希望保留早期探索源码，可以单独添加其中的代码文件。不要用 `git add -f` 把被忽略的权重、数据和运行产物加入仓库。

## GitHub 页面入口

- [项目总览](../README.md)
- [实验目录](../experiments/README.md)
- [Idea 索引](IDEA_INDEX.md)
- [当前结论](CONCLUSIONS.md)
- [实验台账](EXPERIMENT_INDEX.md)
- [实验目录路径映射](experiment_path_mapping.md)

## English summary

Publish source code, protocols, reports, indexes, and small metadata. Keep
weights, checkpoints, datasets, logs, caches, and large run directories local.
The active repository paths use English names, while frozen migration backups
may retain historical path text for provenance.
