# SmartJob Sprout · 新芽

**用一句话，看懂语言模型怎样从零学会预测下一个字。**

读到「小猫来到森林，发出」时，你大概会想到「喵」。随机初始化的模型却把「出」排在了第一位。如果训练 120 步，它会改变判断吗？

Sprout 是 SmartJob 的开源教学项目。用两层 Transformer、451,328 个可训练参数和一份随库提供的中文合成语料，从随机权重开始预训练。普通 CPU 即可运行，也可用一张 NVIDIA CUDA 显卡。安装好依赖后无需联网、下载基模或注册账号。

[跟着三节课动手](LESSONS.md) · [看训练循环](sprout/experiment.py) · [看模型实现](sprout/model_minimind.py) · [看训练和验证样本](sprout/samples.json)

## 跑第一次实验

使用 Python 3.12，在一个空目录执行以下命令。

```bash
git clone https://github.com/smartjobtop/sprout.git
cd sprout
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m sprout
python -m sprout --predict "小猫来到森林，发出"
```

Windows PowerShell 中可用 `py -3.12 -m venv .venv` 创建环境，用 `.\.venv\Scripts\Activate.ps1` 激活。需要 CUDA 时，请先按[PyTorch 安装说明](https://pytorch.org/get-started/previous-versions/)安装适配设备的 PyTorch 2.10.0。使用 `python -m sprout --device cuda --out runs/gpu`。指定 CUDA 时若不可用会报错。

在 `runs/first/` 查看实验。每次训练需要新的输出目录，避免误覆盖。

| 文件 | 可以查什么 |
| --- | --- |
| curve.jsonl | 每次更新的训练损失、学习率，以及每 10 步的验证结果 |
| best.safetensors | 验证集平均交叉熵最低的一份权重 |
| report.json | 配置、数据摘要、字表、训练前后预测和重载验证成绩 |

## 读懂结果

默认抽样种子 39，每批 16 句，前 10 步将学习率线性提升到 0.0005，此后保持不变。在 Mac CPU 和 Linux RTX 4060 上分别运行默认 120 步，得到以下四舍五入后的验证记录。不同环境的数值可能略有差异。

| 更新步数 | 验证交叉熵 ↓ | 叫声首字答对数 ↑ |
| ---: | ---: | ---: |
| 10 | 2.7861 | 2 / 16 |
| 20 | 1.9987 | 16 / 16 |
| 40 | 1.1114 | 16 / 16 |
| 120 | 0.4104 | 16 / 16 |

第 20 步时，首字已经全部答对。为什么损失还能继续下降？试试[第三课](LESSONS.md#lesson-3)，比较概率排序和整句损失。

本例有 96 句训练文本和 16 句验证文本。验证集用于选择检查点。这些数值只描述固定句型上的课堂实验，不能证明模型具备开放式问答能力。想检验自由对话，需要新的语料、目标和独立评测。

## 修改和测试

```bash
python -m sprout --steps 40 --out runs/short
python -m sprout --steps 120 --lr 0.0003 --out runs/slower
python -m sprout --out runs/short --predict "小猫来到森林，发出"
python -m unittest -v
```

测试覆盖字表、预热、因果掩码、标签移位、权重重载和防覆盖。模型使用 50 个字符和 3 个特殊编号。只能输入字表中的短文本，最长 63 字。

## 来源和许可

网络实现来自 [MiniMind 3](https://github.com/jingyaogong/minimind/blob/7ba28a9718f71705aa2201ac687aab55a0fa660e/model/model_minimind.py)，按固定提交原样保留。SmartJob 编写教学配置、中文合成样本、训练与推理程序、练习和测试。所有代码按 [Apache-2.0](LICENSE) 提供，详见 [NOTICE](NOTICE)。仓库不含预训练权重。
