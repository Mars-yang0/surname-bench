# 发布 SurnameBench

在 GitHub 创建空仓库 `surname-bench`，创建时跳过 README、许可证和 .gitignore 初始化。本地已有这些文件。

仓库 Description：

> A reproducible CPU benchmark for surname classification with character n-grams, RNNs, and GRUs.

先检查并提交要发布的改动。用 `git ls-files` 查看跟踪的文件，原始数据、处理后的样本、权重和虚拟环境应留在本地。

把命令中的 `YOUR_USERNAME` 换成自己的 GitHub 用户名：

```bash
git remote add origin https://github.com/YOUR_USERNAME/surname-bench.git
git remote -v
git push -u origin main
```

已配置 `origin` 时，用 `git remote set-url origin <仓库地址>` 更新地址。上传后可以从新克隆的目录按 README 跑一次。填写了姓名和学号的课程报告请另存到仓库外。

[GitHub 官方上传说明](https://docs.github.com/en/migrations/importing-source-code/using-the-command-line-to-import-source-code/adding-locally-hosted-code-to-github)
