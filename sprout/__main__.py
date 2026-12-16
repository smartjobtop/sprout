"""运行 python -m sprout --help 查看参数。"""
import argparse
import json
from pathlib import Path
import torch
from .experiment import train, predict, corpus, reload_best, PREFIX


def main():
    parser = argparse.ArgumentParser(description="SmartJob Sprout · 第一个字级语言模型")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--out", type=Path, default=Path("runs/first"))
    parser.add_argument("--steps", type=int, choices=[40, 120, 240], default=120)
    parser.add_argument(
        "--lr", type=float, choices=[0.00015, 0.0003, 0.0005], default=0.0005
    )
    parser.add_argument(
        "--predict", metavar="前缀", help="只重载 --out 中已有的最佳检查点"
    )
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("当前环境没有可用 CUDA，请检查安装或明确选择 --device cpu")
    torch.set_num_threads(2)
    if args.predict is not None:
        _, _, alphabet, digest = corpus()
        path = args.out / "report.json"
        if not path.is_file() or not (args.out / "best.safetensors").is_file():
            parser.error("请先完成一次训练，再指定对应的 --out")
        report = json.loads(path.read_text(encoding="utf-8"))
        if report["data_sha256"] != digest or report["alphabet"] != alphabet:
            parser.error("训练字表或数据已改变")
        model = reload_best(args.out, args.device)
        try:
            result = predict(model, alphabet, args.predict)
        except ValueError as error:
            parser.error(str(error))
        for token, prob in result:
            print(f"{token}  {prob:.2%}")
        return
    if args.out.exists():
        parser.error("输出目录已存在。请用 --out 选择新目录，原实验不会被覆盖")
    report = train(args.out, args.device, args.steps, args.lr)
    print(f"选中第 {report['best_step']} 步，结果保存在 {args.out}")
    print(f"输入「{PREFIX}」后，概率最高的词元")
    for key, title in [("prediction_before", "初始化"), ("prediction_after", "训练后")]:
        print(title, *(f"{token} {prob:.2%}" for token, prob in report[key]))


if __name__ == "__main__":
    main()
