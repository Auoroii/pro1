#!/usr/bin/env python3
"""
分析 K-EmoCon 数据集中两个参与者的 segment_id 对齐关系
找出如何将 p01 和 p02 的时间段正确对齐
"""

import json
import sys
import numpy as np
from pathlib import Path
from collections import defaultdict


def analyze_segment_alignment(sample_index_path: str):
    """分析两个参与者的 segment 对齐关系"""

    with open(sample_index_path, 'r') as f:
        data = json.load(f)

    all_samples = data.get('multimodal', []) + data.get('physio_only', [])

    # 按参与者分组
    participants = defaultdict(list)
    for sample in all_samples:
        pid = sample['participant_id']
        participants[pid].append(sample)

    # 找出所有存在的参与者
    available_pids = sorted(participants.keys())
    print(f"可用参与者: {available_pids}")
    print(f"总数: {len(available_pids)}")

    # 根据配对规则找出完整的配对（奇数和偶数）
    pairs = []
    for pid in available_pids:
        pid_num = int(pid[1:])
        if pid_num % 2 == 1:  # 奇数，找对应的偶数
            partner = f'p{pid_num + 1:02d}'
            if partner in participants:
                pairs.append((pid, partner))

    print(f"\n找到 {len(pairs)} 对完整配对:")
    for p1, p2 in pairs:
        print(f"  {p1} - {p2}")

    for p1, p2 in pairs[:5]:  # 只分析前5对

        print(f"\n{'=' * 70}")
        print(f"分析配对: {p1} 和 {p2}")
        print(f"{'=' * 70}")

        p1_samples = sorted(participants[p1], key=lambda x: x['segment_id'])
        p2_samples = sorted(participants[p2], key=lambda x: x['segment_id'])

        p1_segs = [s['segment_id'] for s in p1_samples]
        p2_segs = [s['segment_id'] for s in p2_samples]

        print(f"\n{p1}:")
        print(f"  样本数: {len(p1_samples)}")
        print(f"  Segment 范围: {min(p1_segs)} - {max(p1_segs)}")
        print(f"  多模态: {sum(1 for s in p1_samples if s.get('has_audio'))}")
        print(f"  单模态: {sum(1 for s in p1_samples if not s.get('has_audio'))}")

        print(f"\n{p2}:")
        print(f"  样本数: {len(p2_samples)}")
        print(f"  Segment 范围: {min(p2_segs)} - {max(p2_segs)}")
        print(f"  多模态: {sum(1 for s in p2_samples if s.get('has_audio'))}")
        print(f"  单模态: {sum(1 for s in p2_samples if not s.get('has_audio'))}")

        # 检查 segment_id 是否有重叠
        p1_set = set(p1_segs)
        p2_set = set(p2_segs)
        overlap = p1_set & p2_set

        print(f"\n重叠的 segment_id 数量: {len(overlap)}")
        if len(overlap) > 0:
            print(f"  重叠范围: {min(overlap)} - {max(overlap)}")
            print(f"  重叠示例: {sorted(list(overlap))[:10]}")

        # 检查是否可以通过偏移对齐
        if len(overlap) == 0:
            print(f"\n尝试寻找偏移量...")
            # 假设 p1 和 p2 的 segment 是连续的，但起始点不同
            p1_min, p1_max = min(p1_segs), max(p1_segs)
            p2_min, p2_max = min(p2_segs), max(p2_segs)

            # 计算可能的对齐方式
            print(f"\n可能的对齐策略:")
            print(f"  1. 归一化对齐: 将两者都映射到 [0, N] 范围")
            print(f"     {p1}: {p1_min}-{p1_max} ({p1_max - p1_min + 1} 段)")
            print(f"     {p2}: {p2_min}-{p2_max} ({p2_max - p2_min + 1} 段)")

            # 检查前10个样本的模态模式
            print(f"\n  前10个样本的模态模式:")
            print(f"  {p1}: ", end="")
            for s in p1_samples[:10]:
                print('A' if s.get('has_audio') else 'S', end='')
            print()

            print(f"  {p2}: ", end="")
            for s in p2_samples[:10]:
                print('A' if s.get('has_audio') else 'S', end='')
            print()
            print(f"  (A=有音频, S=沉默)")

            # 如果长度相近，可能是归一化对齐
            len_diff = abs(len(p1_samples) - len(p2_samples))
            print(f"\n  样本数差异: {len_diff}")
            if len_diff <= 5:
                print(f"  ✓ 样本数接近，可以使用索引对齐（第i个样本对第i个样本）")
            else:
                print(f"  ✗ 样本数差异较大，需要其他对齐策略")


if __name__ == "__main__":
    sample_index_path = sys.argv[1] if len(sys.argv) > 1 else \
        "/root/autodl-tmp/projectkemo/output/data/sample_index.json"

    analyze_segment_alignment(sample_index_path)
