"""把本轮的真实曲线和复评结果写成可离线查看的实验卡。"""

import json
import math

NAMES = {"sft": "全量 SFT", "lora": "LoRA 增量", "hard": "硬标签学生", "kd": "蒸馏学生"}


def render(folder, report):
    v = report["visual"]
    rows = []
    lines = []
    stages = {**report["runs"]}
    for i, (key, stats) in enumerate(stages.items()):
        color = ["#087966", "#b35818", "#4f63b4", "#85429a"][i]
        curve = [
            json.loads(s) for s in (folder / (key + ".jsonl")).read_text().splitlines()
        ]
        points = " ".join(
            f"{56 + 6 * p['step']},{48 - 60 * math.log10(max(1e-4, p['dev_ce'])):.2f}"
            for p in curve
            if "dev_ce" in p
        )
        lines.append(
            f'<polyline stroke="{color}" points="{points}" fill="none" stroke-width="2.8"><title>{NAMES[key]}</title></polyline>'
        )
        rows.append(
            f'<tr><th style="color:{color}">● {NAMES[key]}</th><td>{stats["trained"]:,}</td><td>{stats["step"]}</td><td>{stats["loss"]:.5f}</td><td>{stats["first"]}</td><td>{stats["exact"]}</td><td>{stats["bytes"]:,}</td></tr>'
        )
    grid = "".join(
        f'<text x="1" y="{y + 5}">{val}</text><path d="M56 {y}H656" stroke="#d9e6e1"/>'
        for y, val in [(48, 1), (108, 0.1), (168, 0.01), (228, 0.001), (288, 0.0001)]
    )
    marks = "".join(
        f'<text x="{56 + 6 * step}" y="312" text-anchor="middle">{step}</text>'
        for step in range(10, 101, 10)
    )
    page = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Sprout · 新芽实验记录</title>
<style>body{{max-width:880px;margin:40px auto;padding:0 18px;color:#163e38;font:16px/1.7 system-ui}}b{{color:#087966}}section{{overflow:auto}}table{{min-width:680px;width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}}th,td{{padding:10px 6px;border-bottom:1px solid #dbe6e3;text-align:right}}th:first-child{{text-align:left}}svg{{width:100%;font:14px system-ui;fill:#58706e}}small{{overflow-wrap:anywhere}}</style>
<b>SmartJob Sprout ／ {report["device"].upper()} ／ 种子 {report["seed"]}</b><h1>同样的 16 句，换个问法</h1>
<p>预训练模型原句续写完全正确 {report["base_original"]["exact"]}/16。改写为短答后，首字正确 {report["base_prompt"]["first"]}/16，包含句号和结束符的完整回答正确 {report["base_prompt"]["exact"]}/16。</p>
<h2>回答部分的验证交叉熵</h2><p>横轴为更新步，纵轴采用对数刻度。每 10 步验证一次，颜色对应下表。</p>
<svg viewBox="0 0 700 330" role="img" aria-label="四组验证损失曲线">{grid}{marks}{"".join(lines)}</svg>
<section><table><tr><th>方法</th><th>更新参数</th><th>选中步</th><th>交叉熵</th><th>首字</th><th>完整</th><th>文件字节</th></tr>{"".join(rows)}</table></section>
<p>LoRA 的文件只含增量，运行时还需基模。两名学生按相同初始化与批次训练。验证集用于选型，分数仅适用于本次合成任务。</p>
<h2>视觉符号对照</h2><p>正确配图时首字命中 {v["matched"]}/{v["count"]}，轮换配图后命中 {v["swapped"]}/{v["count"]}。亮条只代表类别，不衡量真实动物识别。</p>
<small>语料 SHA-256 · {report["data_sha256"]}</small></html>"""
    (folder / "report.html").write_text(page, encoding="utf-8")
