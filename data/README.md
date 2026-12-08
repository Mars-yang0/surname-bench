# 数据来源与格式

一次正式对比只选一套语料，三个模型使用相同的数据划分。

- **课程数据**。如果你有 `name_classfication.txt`，将它复制为 `data/raw/names.tsv`。文件采用 UTF-8，每行两列，用制表符分隔，依次是人名和类别，无表头。
- **可复现的公开下载来源**。从 PyTorch 官方字符级人名分类教程的 **Preparing the Data** 一节下载数据包。将解压后包含类别文本文件的 `names` 目录放到 `data/raw/names`。每个 UTF-8 文本文件的文件名代表类别，每行一个人名。 [PyTorch 官方教程](https://docs.pytorch.org/tutorials/intermediate/char_rnn_classification_tutorial.html#preparing-the-data)


本地起始项目使用的是 2026-12-08 从官方教程链接获取的 `data.zip`。原始压缩包的 SHA-256 为：

```text
fb317e80248faeb62dc25ef3390ae24ca34b94e276bbc5141fd8862c2200bff5
```

开始正式实验时记录来源链接、获取日期、文件校验值、清洗规则、各类别样本量以及去重前后的数量。若使用课程语料，应注明课程来源，并另行确认再分发授权。公开仓库可以发布数据获取说明和实验代码，原始数据以及处理后的逐条人名文件留在本地。
