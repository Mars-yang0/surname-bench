# 发布到 GitHub

1. 在本地使用 `git status --short --branch` 和 `git ls-files` 核对提交内容。Git 忽略原始人名、处理后的数据、模型权重、虚拟环境和本地运行目录。
2. 在 GitHub 创建一个空仓库。已有本地历史时，创建界面可以跳过 README、许可证及 .gitignore 初始化。
3. 将下面的远程地址替换成自己的仓库地址，再推送本地分支。

```bash
git remote add origin https://github.com/YOUR_USERNAME/name-origin-classification.git
git remote -v
git push -u origin main
```

发布前，用一次全新克隆按 README 复现。MIT 文件适用于本项目的代码，数据及第三方资料按各自许可处理。若报告包含需要打印提交的个人信息，建议把填写后的版本保存在仓库外。

参考 [GitHub 官方上传说明](https://docs.github.com/en/migrations/importing-source-code/using-the-command-line-to-import-source-code/adding-locally-hosted-code-to-github)。
