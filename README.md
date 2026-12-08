# SurnameBench

Can character n-grams beat RNNs on surname classification? On this dataset, character TF-IDF with logistic regression scored **51.23% Macro-F1**, ahead of both recurrent models.

[中文说明](#中文说明) · [Metrics](results/reference/metrics.json) · [Learning curves](results/reference/learning-curves.png) · [Confusion matrices](results/reference/confusion.png)

| Model | Accuracy | Macro-F1 |
| --- | ---: | ---: |
| Character TF-IDF + logistic regression | **82.17%** | **51.23%** |
| RNN | 76.37% | 45.49% |
| GRU | 78.06% | 48.43% |

The test set has 1,800 examples across 18 language labels. All three models use the same split, and identical normalized spellings stay together. RNN and GRU scores are averages over three training seeds.

## Reproduce on a CPU

Run these commands from the project root with Python 3.12:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m name_classification download
python -m name_classification prepare
python -m name_classification run
```

The last command writes metrics, plots, and checkpoints to `runs/course/`. Skip `download` if you already have the raw data and `prepare` if you already have the split. For a rerun, choose a fresh output directory with `--output runs/recheck`.

To check the pipeline with one epoch per recurrent model, use `python -m name_classification run --epochs 1 --seeds 42 --output runs/smoke`. Run the tests with `python -m unittest discover -s tests -v`.

## Try a surname

```bash
python -m name_classification predict "Garcia" --model ngram
```

Use `--model rnn` or `--model gru` to switch models, and `--run` to load a different local run. Use checkpoints from sources you trust. For a Chinese surname, enter its pinyin, such as `Zhang`. The scores rank the language labels in the dataset.

## 中文说明

这是一套可以用 CPU 复跑的姓氏分类实验。字符 n-gram 基线在本次测试中得分最高，GRU 在三个种子下都优于普通 RNN。报告还比较了短姓氏、长姓氏和同一拼写对应多个标签时的错分。

如果你挪过项目目录，在新目录重建 `.venv`，然后重新安装依赖。虚拟环境的激活脚本会记录原路径。

[实验设置](docs/experiments.md) · [数据来源](data/README.md) · [课程报告](docs/report.md) · [打印版 PDF](output/pdf/name-classification-report.pdf) · [GitHub 发布步骤](docs/github.md) · [MIT 许可证](LICENSE)
