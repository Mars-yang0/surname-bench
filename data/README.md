# 数据

参考实验用的是 PyTorch 字符级 RNN 教程中的姓氏语料，共 20,074 条原始记录和 18 个语言标签。下面的命令下载数据、校验压缩包，并将姓氏文件放到 `data/raw/names`。每个文件对应一个标签，每行一个姓氏。 [PyTorch 教程的数据说明](https://docs.pytorch.org/tutorials/intermediate/char_rnn_classification_tutorial.html#preparing-the-data)

```bash
python -m name_classification download
```

2026-12-08 下载的 `data.zip` 的 SHA-256：

```text
fb317e80248faeb62dc25ef3390ae24ca34b94e276bbc5141fd8862c2200bff5
```

也可以用自己的 UTF-8 TSV。每行是姓氏和标签，用制表符隔开，无表头。放在 `data/raw/names.tsv` 后执行：

```bash
python -m name_classification prepare --source data/raw/names.tsv
```

用同一份数据划分比较三个模型。原始数据和处理后的逐条记录由 Git 忽略。数据分发条件以原始来源为准。
