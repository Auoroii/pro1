#!/usr/bin/env python3
"""
分析K-EmoCon数据集的arousal和valence分布
用于确定合适的四象限划分阈值
"""

import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import argparse


def analyze_labels(sample_index_path: str):
    """分析标签分布"""

    # 加载样本索引
    with open(sample_index_path, 'r', encoding='utf-8') as f:
        sample_index = json.load(f)

    # 收集所有arousal和valence值
    arousal_values = []
    valence_values = []

    for sample in sample_index['multimodal'] + sample_index['physio_only']:
        arousal_values.append(sample['arousal'])
        valence_values.append(sample['valence'])

    arousal_values = np.array(arousal_values)
    valence_values = np.array(valence_values)

    # 统计信息
    print("=" * 80)
    print("K-EmoCon 标签分布分析")
    print("=" * 80)
    print(f"\n总样本数: {len(arousal_values)}")

    print(f"\nArousal 统计:")
    print(f"  最小值: {arousal_values.min():.4f}")
    print(f"  最大值: {arousal_values.max():.4f}")
    print(f"  平均值: {arousal_values.mean():.4f}")
    print(f"  中位数: {np.median(arousal_values):.4f}")
    print(f"  标准差: {arousal_values.std():.4f}")
    print(f"  25%分位: {np.percentile(arousal_values, 25):.4f}")
    print(f"  50%分位: {np.percentile(arousal_values, 50):.4f}")
    print(f"  75%分位: {np.percentile(arousal_values, 75):.4f}")

    print(f"\nValence 统计:")
    print(f"  最小值: {valence_values.min():.4f}")
    print(f"  最大值: {valence_values.max():.4f}")
    print(f"  平均值: {valence_values.mean():.4f}")
    print(f"  中位数: {np.median(valence_values):.4f}")
    print(f"  标准差: {valence_values.std():.4f}")
    print(f"  25%分位: {np.percentile(valence_values, 25):.4f}")
    print(f"  50%分位: {np.percentile(valence_values, 50):.4f}")
    print(f"  75%分位: {np.percentile(valence_values, 75):.4f}")

    # 测试不同阈值下的四象限分布
    print(f"\n{'=' * 80}")
    print("不同阈值下的四象限分布:")
    print(f"{'=' * 80}")

    for threshold in [2.5, 3.0, 3.5, np.median(arousal_values), np.median(valence_values)]:
        print(f"\n阈值 = {threshold:.4f}:")

        # 使用中位数作为阈值
        arousal_threshold = threshold if threshold != np.median(valence_values) else np.median(arousal_values)
        valence_threshold = threshold if threshold != np.median(arousal_values) else np.median(valence_values)

        hahv = np.sum((arousal_values >= arousal_threshold) & (valence_values >= valence_threshold))
        halv = np.sum((arousal_values >= arousal_threshold) & (valence_values < valence_threshold))
        lahv = np.sum((arousal_values < arousal_threshold) & (valence_values >= valence_threshold))
        lalv = np.sum((arousal_values < arousal_threshold) & (valence_values < valence_threshold))

        total = hahv + halv + lahv + lalv

        print(f"  HAHV (高唤醒高效价): {hahv:4d} ({hahv / total * 100:5.2f}%)")
        print(f"  HALV (高唤醒低效价): {halv:4d} ({halv / total * 100:5.2f}%)")
        print(f"  LAHV (低唤醒高效价): {lahv:4d} ({lahv / total * 100:5.2f}%)")
        print(f"  LALV (低唤醒低效价): {lalv:4d} ({lalv / total * 100:5.2f}%)")

    # 推荐阈值
    print(f"\n{'=' * 80}")
    print("推荐阈值:")
    print(f"{'=' * 80}")

    # 使用中位数作为阈值可以保证四个象限相对平衡
    arousal_median = np.median(arousal_values)
    valence_median = np.median(valence_values)

    print(f"\n推荐使用中位数作为阈值:")
    print(f"  Arousal 阈值: {arousal_median:.4f}")
    print(f"  Valence 阈值: {valence_median:.4f}")

    # 使用推荐阈值的分布
    hahv = np.sum((arousal_values >= arousal_median) & (valence_values >= valence_median))
    halv = np.sum((arousal_values >= arousal_median) & (valence_values < valence_median))
    lahv = np.sum((arousal_values < arousal_median) & (valence_values >= valence_median))
    lalv = np.sum((arousal_values < arousal_median) & (valence_values < valence_median))

    total = hahv + halv + lahv + lalv

    print(f"\n使用推荐阈值的四象限分布:")
    print(f"  HAHV: {hahv:4d} ({hahv / total * 100:5.2f}%)")
    print(f"  HALV: {halv:4d} ({halv / total * 100:5.2f}%)")
    print(f"  LAHV: {lahv:4d} ({lahv / total * 100:5.2f}%)")
    print(f"  LALV: {lalv:4d} ({lalv / total * 100:5.2f}%)")

    return arousal_median, valence_median


def main():
    parser = argparse.ArgumentParser(description='分析K-EmoCon标签分布')
    parser.add_argument('--sample_index', type=str,
                        default='/root/autodl-tmp/projectkemo/output/data/sample_index.json',
                        help='sample_index.json路径')

    args = parser.parse_args()

    if not Path(args.sample_index).exists():
        print(f"错误: 找不到文件 {args.sample_index}")
        return

    analyze_labels(args.sample_index)


if __name__ == '__main__':
    main()
