"""读取 DDXPlus 的两个教学子集，把一条样本拆成特征字典 x 与标签 label。

- data/ddxplus.js      ：课程提供的 5 种上呼吸道疾病子集；
- data/ddxplus_extra.js：本项目从完整 DDXPlus 抽取的 5 种不同疾病队列。

两个文件都是 ``window.XXX = {...};`` 的 JSON 包装，这里只解析 JSON 文本，
不执行任何脚本。
"""

import json
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DATA_PATH = DATA_DIR / "ddxplus.js"
EXTRA_PATH = DATA_DIR / "ddxplus_extra.js"


def age_group(age):
    """把连续年龄切成 4 个区间，供按离散取值分裂的决策树使用。"""
    if age < 18:
        return "未成年"
    if age < 40:
        return "18–39"
    if age < 65:
        return "40–64"
    return "65+"


def _parse(path, marker):
    source = Path(path).read_text(encoding="utf-8")
    _, found, payload = source.partition(marker)
    if not found:
        raise ValueError(f"未找到 {marker} 包装的 JSON 内容：{path}")
    return json.loads(payload.strip().removesuffix(";"))


def _decode(raw):
    features = {item["k"]: item["n"] for item in raw["features"]}
    labels = {item["k"]: item["n"] for item in raw["diseases"]}
    label_keys = list(labels)

    def decode(split):
        rows = []
        for index, (age, sex, label_index, mask) in enumerate(raw[split]):
            # 第 bit 位对应 features 中第 bit 个证据：右移后与 1 做按位与。
            x = {key: (mask >> bit) & 1 for bit, key in enumerate(features)}
            x["age"] = age_group(age)
            x["sex"] = "男" if sex else "女"
            # label 只用于训练与核对，预测阶段只把 x 交给模型。
            rows.append({"id": f"{split}-{index}", "x": x, "label": label_keys[label_index]})
        return rows

    return decode("train"), decode("test"), features, labels


def load_dataset(path=DATA_PATH):
    """课程子集：返回 (训练病例, 测试病例, 证据名称表, 疾病名称表)。"""
    return _decode(_parse(path, "window.DDXPLUS ="))


def load_extra(path=EXTRA_PATH):
    """扩展队列（肺结核 / 支气管扩张 / HIV 初次感染 / 恰加斯病 / 鲭鱼中毒）。"""
    return _decode(_parse(path, "window.DDXPLUS_EXTRA ="))


def meta(path=DATA_PATH, marker="window.DDXPLUS ="):
    """读取文件自带的元数据，用于在报告中标注数据来源。"""
    return _parse(path, marker)["meta"]
