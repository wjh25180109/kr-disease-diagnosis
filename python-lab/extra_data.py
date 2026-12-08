"""从完整 DDXPlus 数据集（官方 train.csv / test.csv）中抽取一套与教程不同的队列。

教程用的是 5 种上呼吸道疾病。本模块换一组临床上差异更大的疾病：
肺结核、支气管扩张症、HIV 初次感染、恰加斯病、鲭鱼中毒，症状与风险因素
也重新挑选，用来检验同一套知识表达与推理代码能否迁移到新领域。

做法：流式扫描 CSV，只保留目标疾病的前若干条记录，把 EVIDENCES 里的
二元证据解码成位掩码，缓存成与课程文件同格式的 ``window.DDXPLUS_EXTRA``，
浏览器端可以直接复用同一份加载逻辑。

运行（首次会扫描约 670 MB 的训练文件，之后只读缓存）：

    python python-lab/extra_data.py --source ../ddxplus-raw/ddxplus-raw
"""

import argparse
import json
import re
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data" / "raw_extra.json"
OUT = Path(__file__).resolve().parents[1] / "data" / "ddxplus_extra.js"

# 目标疾病：PATHOLOGY 原文、中文名、内部代码。
DISEASES = [
    ("Tuberculosis", "肺结核", "tb"),
    ("Bronchiectasis", "支气管扩张症", "bex"),
    ("HIV (initial infection)", "HIV 初次感染", "hiv"),
    ("Chagas", "恰加斯病", "chg"),
    ("Scombroid food poisoning", "鲭鱼中毒", "sco"),
]

# 25 个二元证据。挑选方法：先在这 5 个病种的训练行上统计每个 E_xxx 的阳性率，
# 只保留在各病种之间差异明显（极差 > 0.5）且临床可解释的项，详见实验报告。
FEATURES = [
    ("E_201", "咳嗽", "symptom"),
    ("E_77", "咳脓痰", "symptom"),
    ("E_45", "咯血", "symptom"),
    ("E_66", "呼吸困难", "symptom"),
    ("E_91", "发热", "symptom"),
    ("E_50", "多汗", "symptom"),
    ("E_9", "淋巴结肿大压痛", "symptom"),
    ("E_88", "乏力卧床", "symptom"),
    ("E_175", "新发乏力/全身不适", "symptom"),
    ("E_162", "近 3 个月体重下降", "symptom"),
    ("E_148", "恶心呕吐", "symptom"),
    ("E_51", "腹泻", "symptom"),
    ("E_129", "皮肤病变/皮疹", "symptom"),
    ("E_92", "面颊突发潮红", "symptom"),
    ("E_155", "心悸", "symptom"),
    ("E_123", "COPD 史", "risk"),
    ("E_118", "既往肺炎史", "risk"),
    ("E_208", "体重过轻（BMI<18.5）", "risk"),
    ("E_78", "酗酒", "risk"),
    ("E_69", "糖尿病", "risk"),
    ("E_44", "使用糖皮质激素", "risk"),
    ("E_61", "静脉吸毒", "risk"),
    ("E_115", "多性伴无保护性行为", "risk"),
    ("E_189", "与 HIV 阳性伴侣性行为", "risk"),
    ("E_187", "近期进食深色鱼肉", "risk"),
]

CODE = re.compile(r"'E_(\d+)'")
# 一行形如 33,"[['Bronchitis', 0.19], ...]",M,URTI,"['E_48', ...]",E_91
# 性别与疾病字段都不带引号，用一次正则即可取出，避免解析整张差分诊断表。
ROW = re.compile(r"^([\d.]+),.*?,([MF]),([^,]+),")


def scan(path, per_class):
    """流式读取一个 CSV，按疾病各取前 per_class 条，返回 (分桶记录, 扫描行数)。"""
    wanted = {en: i for i, (en, _, _) in enumerate(DISEASES)}
    buckets = {en: [] for en in wanted}
    seen = 0
    with path.open("r", encoding="utf-8", newline="") as handle:
        handle.readline()
        for line in handle:
            seen += 1
            match = ROW.match(line)
            if not match:
                continue
            pathology = match.group(3)
            if pathology not in wanted or len(buckets[pathology]) >= per_class:
                continue
            age = int(round(float(match.group(1) or 0)))
            sex = 1 if match.group(2) == "M" else 0
            # 只取完整写法的 'E_xx'，'E_54_@_V_161' 这类多值证据不会被误判成 E_54。
            evidences = sorted(set(CODE.findall(line)))
            buckets[pathology].append((age, sex, wanted[pathology], evidences))
            if all(len(bucket) >= per_class for bucket in buckets.values()):
                break
    return buckets, seen


def project(bucket, codes):
    """把证据集合投影成位掩码，位序与 FEATURES 一致。"""
    rows = []
    for age, sex, label_index, evidences in bucket:
        mask = 0
        for bit, code in enumerate(codes):
            if code[2:] in evidences:
                mask |= 1 << bit
        rows.append([age, sex, label_index, mask])
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True,
                        help="包含 train.csv 与 test.csv 的目录")
    parser.add_argument("--per-train", type=int, default=400)
    parser.add_argument("--per-test", type=int, default=100)
    parser.add_argument("--force", action="store_true", help="忽略缓存，重新扫描完整 CSV")
    args = parser.parse_args()

    if RAW.exists() and not args.force:
        raw = json.loads(RAW.read_text(encoding="utf-8"))
        print(f"使用缓存 {RAW}（{raw['meta']['scanned']}）")
    else:
        train, n_train = scan(args.source / "train.csv", args.per_train)
        test, n_test = scan(args.source / "test.csv", args.per_test)
        raw = {
            "meta": {
                "name": "DDXPlus",
                "source": str(args.source),
                "scanned": f"train.csv 扫描 {n_train} 行，test.csv 扫描 {n_test} 行",
                "sampling": f"每个病种取文件中前 {args.per_train} / {args.per_test} 条匹配记录",
            },
            "buckets": {
                "train": {en: train[en] for en, _, _ in DISEASES},
                "test": {en: test[en] for en, _, _ in DISEASES},
            },
        }
        RAW.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
        print(f"已缓存原始抽取结果：{RAW}")

    codes = [code for code, _, _ in FEATURES]
    payload = {
        "meta": {
            "name": "DDXPlus 扩展队列",
            "cite": "Tchango et al. DDXPlus (NeurIPS 2022 D&B)",
            "source": raw["meta"]["scanned"],
            "sampling": raw["meta"]["sampling"],
            "note": "与教程不同的 5 种疾病，25 个二元证据 + 年龄 + 性别",
            "trainRows": args.per_train * len(DISEASES),
            "testRows": args.per_test * len(DISEASES),
        },
        "features": [{"k": c, "n": n, "type": t} for c, n, t in FEATURES],
        "diseases": [{"en": e, "n": n, "k": k} for e, n, k in DISEASES],
        "train": [row for en, _, _ in DISEASES for row in project(raw["buckets"]["train"][en], codes)],
        "test": [row for en, _, _ in DISEASES for row in project(raw["buckets"]["test"][en], codes)],
    }
    OUT.write_text(
        "/* DDXPlus 扩展队列 —— 由 extra_data.py 从官方 train.csv / test.csv 抽取，勿手工编辑 */\n"
        "window.DDXPLUS_EXTRA = " + json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + ";\n",
        encoding="utf-8",
    )
    print(f"训练 {len(payload['train'])} 条，测试 {len(payload['test'])} 条 → {OUT}")

    # 打印各病种下每个证据的阳性率，便于检查特征是否有区分度。
    projected = {en: project(raw["buckets"]["train"][en], codes) for en, _, _ in DISEASES}
    print("\n各病种证据阳性率（行=证据，列=疾病）")
    print(f"{'证据':<22}" + "".join(f"{name:>12}" for _, name, _ in DISEASES))
    for bit, (_, name, _) in enumerate(FEATURES):
        cells = []
        for en, _, _ in DISEASES:
            rows = projected[en]
            positive = sum(1 for row in rows if (row[3] >> bit) & 1)
            cells.append(f"{positive / len(rows):>11.0%} ")
        print(f"{name:<20}" + "".join(cells))


if __name__ == "__main__":
    main()
