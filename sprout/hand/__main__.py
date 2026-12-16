"""python -m sprout.hand 1 至 20，CPU 演算与实现检查。不会更新模型权重。"""
import argparse
import torch
from .basics import Linear, slope, bigram, lookup
from .tokenizer import Tokenizer
from .layers import attend, Attention, rotate, RMSNorm
from .model import Block, SproutLM, SIZES, count
from .generate import distribution, generate
from .train import samples, compare


def demo(n):
    torch.manual_seed(39)
    torch.set_num_threads(2)
    if n == 1:
        print("损失、斜率", slope(1), "向右走 0.8 后", slope(1.8))
    elif n == 2:
        layer = Linear(2, 1)
        with torch.no_grad():
            layer.W.copy_(torch.tensor([[2.0], [-1.0]]))
            layer.b.fill_(1)
        y = layer(torch.tensor([[2.0, 1.0], [0.0, 3.0]]))
        print("线性输出、ReLU", y.tolist(), y.relu().tolist())
        y.relu().sum().backward()
        print("梯度", layer.W.grad)
    elif n in (3, 4):
        tok = Tokenizer(["小猫小猫", "小猫叫"], n - 3)
        ids = tok.encode("小猫叫")
        print("词表、规则、编号、还原", tok.symbols, tok.rules, ids, tok.decode(ids))
    elif n == 5:
        w = torch.tensor([[1.0, 0.0], [0.0, 1.0], [2.0, 3.0]], requires_grad=True)
        x = lookup(w, torch.tensor([2, 0, 2]))
        x.sum().backward()
        print("查表", x, "梯度", w.grad)
    elif n == 6:
        print("转移概率", bigram([[0, 1], [0, 1], [0, 0]], 2))
    elif n == 7:
        print(
            "注意力输出",
            attend(
                torch.tensor([[1.0]]),
                torch.tensor([[0.0], [1.0]]),
                torch.tensor([[2.0], [6.0]]),
            ),
        )
    elif n == 8:
        q = torch.zeros(3, 1)
        print("逐行平均", attend(q, q, torch.tensor([[1.0], [3.0], [5.0]])))
    elif n == 9:
        for kv in (4, 2, 1):
            _, (k, v) = Attention(128, 4, kv)(torch.ones(1, 8, 128))
            print("KV 头、两份缓存字节", kv, (k.numel() + v.numel()) * k.element_size())
    elif n == 10:
        print("转过 1 弧度", rotate(torch.tensor([[1.0, 0.0]]), 1))
    elif n == 11:
        print("归一化", RMSNorm(2)(torch.tensor([3.0, 4.0])))
    elif n == 12:
        x = torch.tensor([-1.0, 0.0, 1.0])
        print("两倍门值", x * x.sigmoid() * 2)
    elif n == 13:
        x = torch.randn(1, 3, 128)
        print("残差前后", x.shape, Block(128, 448)(x, None)[0].shape)
    elif n == 14:
        _, ids = samples("cpu")
        m = SproutLM()
        print(
            "输入与打分",
            ids.shape,
            m(ids).logits.shape,
            "共享权重",
            m.lm_head.weight is m.model.embed_tokens.weight,
        )
    elif n == 15:
        _, ids = samples("cpu")
        m = SproutLM()
        loss = m(ids, labels=ids).loss
        loss.backward()
        print(
            "预测目标数、交叉熵、嵌入梯度范数",
            ids[:, 1:].numel(),
            loss.item(),
            m.lm_head.weight.grad.norm().item(),
        )
    elif n == 16:
        print("保留概率", distribution(torch.tensor([0.6, 0.3, 0.1]).log(), p=0.8))
    elif n == 17:
        _, ids = samples("cpu")
        m = SproutLM()
        pre = m(ids[:1, :9])
        cached = m(ids[:1, 9:10], cache=pre.cache)
        print(
            "缓存误差",
            (cached.logits[:, -1] - m(ids[:1, :10]).logits[:, -1]).abs().max().item(),
        )
        print("随机模型续写编号", generate(m, ids[:1, :10], 4))
    elif n == 18:
        train, dev = samples("cpu")
        print(
            "训练、验证形状",
            train.shape,
            dev.shape,
            "每档预测目标总数",
            120 * 16 * (train.size(1) - 1),
        )
    elif n == 19:
        for size in SIZES:
            with torch.device("meta"):
                actual = sum(p.numel() for p in SproutLM(size).parameters())
            assert actual == count(size)
            print(size, actual, actual * 4 / 2**20, "MiB")
    else:
        from ..experiment import initialize

        print("同权重误差", compare(SproutLM(), initialize(), samples("cpu")[1]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("lesson", type=int, choices=range(1, 21))
    demo(parser.parse_args().lesson)
