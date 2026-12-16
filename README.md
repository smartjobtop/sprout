# SmartJob Sprout · 新芽

**用一句话，看懂语言模型怎样从零学会预测下一个字。**

读到「小猫来到森林，发出」时，你大概会想到「喵」。随机初始化的模型却把「出」排在了第一位。如果训练 120 步，它会改变判断吗？

Sprout 是 SmartJob 的开源教学项目。用两层 Transformer、451,328 个可训练参数和一份随库提供的中文合成语料，从随机权重开始预训练。普通 CPU 即可运行，也可用一张 NVIDIA CUDA 显卡。安装好依赖后无需联网、下载基模或注册账号。

[九节实验课](LESSONS.md) · [看训练循环](sprout/experiment.py) · [看模型实现](sprout/model_minimind.py) · [看训练和验证样本](sprout/samples.json)

## 九课路线

| 阶段 | 从问题开始 | 代码与练习 |
| --- | --- | --- |
| 1–3 | 字怎样变成概率、损失和参数更新 | [分词、注意力、预训练](LESSONS.md) · [训练代码](sprout/experiment.py) |
| 4–6 | 为什么会续写却不会短答，怎样做全量 SFT 和 LoRA | [生成与微调](LESSONS.md#lesson-4) · [任务与梯度](sprout/tasks.py) |
| 7–8 | 小模型能学到多少，能否利用视觉信息 | [蒸馏对照](LESSONS.md#lesson-7) · [视觉符号对齐](sprout/vision.py) |
| 9 | 如何让别人重跑、查错、解释差异 | [复验](LESSONS.md#lesson-9) · [作业本](WORKBOOK.md) |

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

## 一次跑完九课

按上面的方法安装依赖后，从仓库根目录运行。进阶实验创建独立的基模和训练记录，可直接从这里开始。

```bash
python -m sprout.lab --out runs/lab
python -m sprout.lab --out runs/lab --ask "森林，小猫发出"
python -m sprout.lab --out runs/lab --verify
```

在浏览器中打开 `runs/lab/report.html` 看真实验证曲线和文件大小。CUDA 实验可在每条命令后添加 `--device cuda`。只读复验不会重新训练。每次训练都要指定未使用的输出目录。

同一组 16 个验证组合，基模能按原句续写完整答对 16 个，换成简短回答时仅首字对 7 个，整句对 0 个。下面是默认种子下的短答实验。交叉熵只统计回答部分，与上面预训练的整句损失范围不同。

| 路线 | 更新参数 | CPU 验证交叉熵 | RTX 4060 验证交叉熵 | 完整回答 |
| --- | ---: | ---: | ---: | ---: |
| 全量监督微调 | 451,328 | 0.00287 | 0.00287 | 16/16 |
| LoRA | 7,168 | 0.04771 | 0.04771 | 16/16 |
| 硬标签学生 | 65,760 | 0.01095 | 0.01095 | 16/16 |
| 蒸馏学生 | 65,760 | 0.00308 | 0.00308 | 16/16 |

视觉投影用 8 × 8 合成符号，正确配图命中 15/16，循环错配后 0/16。只能据此讨论符号对齐。蒸馏没有提高本次整句正确率。独立业务测试、真实图像识别和生产推理性能都不在这些数据的测量范围内。

新预训练报告会记录权重摘要。旧版报告缺少摘要时，程序会提示并重新计算验证成绩。若需核对文件身份，请保留来自可信来源的独立校验记录。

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

## 在自己的程序中记录训练进度

可以把回调传给 `sprout.lab.run`，每次更新后得到阶段、该阶段内的步号、当前学习率、训练目标值和可选的验证交叉熵。步号从 1 开始，每换一个阶段重新计数。默认共 680 次更新，每个语言模型每 10 步验证一次。视觉投影使用均方误差，最终单独做换图对照。

```python
from pathlib import Path
import torch
from sprout.lab import run

def record(phase, step, lr, loss, dev_loss):
    if step % 10 == 0:
        print(phase, step, lr, loss, dev_loss)

torch.set_num_threads(2)
run(Path("runs/observed"), "cpu", progress=record)
```

回调只接收训练统计。它和训练在同一个进程执行，若回调抛出异常，实验会停止。

[混合训练加练](LESSONS.md#replay) · [训练与复验源码](sprout/replay.py)

## 两个尺寸与三种精度的对照

[密度实验代码](sprout/density.py)固定同一批合成样本，比较单层宽 32 和 64。每个尺寸各跑直接监督、只学教师分布、硬标签与教师分布各占一半三条路线。后两条的温度为 2。用两种回答格式的平均验证损失选取学生权重。

每条路线可比较 FP32、INT8、INT4。后两者只量化注意力和前馈的线性层，每个输出通道使用一个刻度。INT4 每字节两个权重。前向时解包并还原为浮点再计算，延迟包含解包开销，无原生低位矩阵乘加速。计时需要 CUDA。

已有密度实验包时可在解压目录的上层使用下列代码。模型名由 direct、soft、hybrid 加宽度组成，末尾是位宽。先核对实验包摘要，再按清单读取文件。

```python
from pathlib import Path
from sprout.density import reload

model = reload("direct32", 4, Path("scale/direct32_4.safetensors"))
```

从源码研究实验时，依次阅读 fit 中的监督损失、PackedLinear 的存储方式和 measure 的计时区间。run(folder, "cuda", progress) 需要一个尚未创建的输出目录，回调依次收到阶段、步、学习率、损失、可选验证损失。训练输出的原始学生文件可用 variant 和 serialize 生成各位宽文件。请把独立评估材料与训练程序分开。

## 从基础张量手写 SproutLM

在仓库根目录装好上文依赖后，执行 `python -m sprout.hand 1`。把最后一个数字换成 1 到 20，分别对应[学习中心第 55–74 课](https://learn.smartjob.top/#course/55)的独立练习。命令只做前向、梯度或对照检查，无需下载权重。先预测输出，再打开 [20 个小实验](sprout/hand/__main__.py)，逐个改输入复算。

| 实验 | 文件 | 检查方法 |
|---|---|---|
| 1–6 | [微分、网络与计数](sprout/hand/basics.py)、[分词](sprout/hand/tokenizer.py) | 改斜率，检查梯度，合并后还原原文 |
| 7–12 | [注意力、旋转、归一化和门控](sprout/hand/layers.py) | 改后文不应改变前缀输出 |
| 13–17 | [完整模型](sprout/hand/model.py)、[生成](sprout/hand/generate.py) | 逐字缓存和整段计算的误差应很小 |
| 18–20 | [训练和复验](sprout/hand/train.py) | 四档参数计数、同权重对照 |

`python -m unittest test_hand -v` 检查基础实现。核心网络只依赖 PyTorch。第 20 个实验和 `python -m sprout.hand.train` 会用上文 MiniMind 3 作为参考实现。两者共享参数命名，实验把同一组参数放进两份实现，比较验证集上的 logits。拿到工厂基础档权重后可运行 `python -m sprout.hand.train --weights best.safetensors`，请先独立核对工单上的文件摘要。此命令只做复验。

训练入口是 train.py 的 run，由工厂在一张自有 CUDA 卡上调用。四档共用字符编码、批次顺序和预算，分别初始化。只保存基础档检查点。1M、10M、50M 是近似名称，后面三档仅作容量实验。合成短句的分数不能代表通用问答能力。

## 模型工程实验 · 75–154

在仓库根目录运行，建议 Python 3.11 或 3.12。另有[十二个入门演算](sprout/studio/foundations.py)对应第 1、2、4–7、9、10、12、13、16、17 课。共九十二个小实验只用标准库，每行依次输出输入、中间值和结果。编辑 [studio](sprout/studio) 中对应函数或输入列表，即可复算。数值例子和模拟场景不代表设备测试、训练成绩或业务承诺。

```bash
python -m sprout.studio 75
python -m sprout.studio --all --json
python -m unittest -v test_studio.LessonTest
```

| 编号 | 模块 |
|---|---|
|75–84|[数据、稳定性、恢复游标](sprout/studio/data.py)|
|85–94|[监督信号、偏好和奖励](sprout/studio/alignment.py)|
|95–104|[图块、投影与图文对齐](sprout/studio/vision.py)|
|105–114|[专家、窗口与分片](sprout/studio/scale.py)|
|115–124|[量化误差与推理预算](sprout/studio/edge.py)|
|125–134|[检索、工具约束与记忆](sprout/studio/agents.py)|
|135–144|[状态预测与虚拟环境](sprout/studio/world.py)|
|145–154|[采集、评估、成本与交付](sprout/studio/delivery.py)|

安装本仓库的 PyTorch 依赖后，可再运行如下检查。它们不下载权重、不更新参数，不需要 GPU。

```bash
python -m sprout.studio.preference
python -m sprout.studio.tiny_vlm
python -m unittest -v test_studio
```

[偏好目标](sprout/studio/preference.py)验证梯度方向、冻结参考、负优势截断和常数组。[TinyVLM](sprout/studio/tiny_vlm.py)将两个 16×16 合成图案投影到冻结的手写 SproutLM，验证换图、因果隔离和视觉编码器梯度。随机权重只用于检查计算路径。
