# 字符级姓氏分类

用同一套训练、验证和测试数据，比较字符 TF-IDF＋逻辑回归、普通 RNN 和 GRU。输入是一段姓氏拼写，输出是它在教程语料中的候选语言类别。

- [实验设计](docs/experiments.md) · [课程报告](docs/report.md) · [可打印 PDF](output/pdf/name-classification-report.pdf)
- [正式实验指标](results/reference/metrics.json) · [学习曲线](results/reference/learning-curves.png) · [混淆矩阵](results/reference/confusion.png)

## 参考结果

固定测试集共 1,800 条记录，训练与测试集之间的规范拼写无交叉。

| 模型 | Accuracy | Macro-F1 |
|---|---:|---:|
| 字符 n-gram＋逻辑回归 | 82.17% | 51.23% |
| RNN | 76.37% | 45.49% |
| GRU | 78.06% | 48.43% |

RNN 和 GRU 的结果为三个训练种子的均值。默认配置下，GRU 在三个种子上都超过普通 RNN，但字符 n-gram 的两项指标最高。

## 从新克隆的仓库复现

下面的命令在项目根目录运行。正式实验使用 Python 3.12 和 CPU。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m name_classification download
python -m name_classification.audit data/raw/names
python -m name_classification prepare
python -m name_classification run
```

已有原始数据时跳过 `download`。已有同名划分目录或训练输出时，请使用新的目录，程序会保护已有结果。运行短流程可以用 `python -m name_classification run --epochs 1 --seeds 42 --output runs/smoke`。短流程用于验证程序，正式对照使用默认的三个种子与训练轮数。

如果移动项目或重命名项目根目录，请在新目录下重新创建 `.venv` 并安装依赖。激活脚本和部分命令会记录虚拟环境的绝对路径。

## 使用训练好的模型

```bash
python -m name_classification predict "Garcia" --model gru
python -m name_classification predict "Garcia" --model ngram --top 5
python -m unittest discover -s tests -v
```

`predict` 默认读取本地 `runs/course`，可用 `--run` 指定其他训练目录。只加载自己训练的或来自可信来源的检查点。预测分数用于排列数据集标签，不能用来判断个人的国籍或族裔。

## 输出与目录

| 路径 | 内容 |
|---|---|
| `name_classification/` | 下载、审计、分组划分、模型、训练、评估和命令行 |
| `data/` | 数据来源说明。本地原始数据和处理后的划分由 Git 忽略 |
| `runs/course/` | 默认为每次训练保存权重、验证曲线、测试指标和图表 |
| `results/reference/` | 本项目正式运行的汇总指标与图表 |
| `docs/` | 实验设计、可编辑报告和 GitHub 发布步骤 |
| `output/pdf/` | A4 打印版课程报告 |
| `tests/` | 数据划分和序列填充检查 |

代码使用 MIT 许可证。原始数据由 PyTorch 教程页面提供，分发条件应以原始来源为准。参见 [数据说明](data/README.md) 和 [GitHub 发布步骤](docs/github.md)。
