#!/usr/bin/env python3
"""
调试脚本：检查会话时间线的构建是否正确
验证双人数据是否按时间步正确对齐
"""

import json
import sys
from pathlib import Path
from collections import defaultdict


def analyze_timeline(sample_index_path: str):
    """分析样本索引，检查时间线对齐"""

    with open(sample_index_path, 'r') as f:
        data = json.load(f)

    # 合并所有样本
    all_samples = data.get('multimodal', []) + data.get('physio_only', [])

    print(f"总样本数: {len(all_samples)}")
    print(f"  多模态: {len(data.get('multimodal', []))}")
    print(f"  单模态: {len(data.get('physio_only', []))}")

    # 按会话分组
    sessions = defaultdict(lambda: defaultdict(list))

    for sample in all_samples:
        pid = sample['participant_id']
        seg_id = sample['segment_id']
        has_audio = sample.get('has_audio', False)

        # 推断会话ID（p01,p02 -> Session1; p03,p04 -> Session2）
        pid_num = int(pid[1:])
        session_id = f"Session{(pid_num + 1) // 2}"
        speaker_idx = 0 if pid_num % 2 == 1 else 1

        sessions[session_id][seg_id].append({
            'participant_id': pid,
            'speaker_idx': speaker_idx,
            'has_audio': has_audio,
            'segment_id': seg_id
        })

    print(f"\n检测到 {len(sessions)} 个会话")

    # 分析每个会话
    for session_id in sorted(sessions.keys())[:3]:  # 只看前3个会话
        print(f"\n{'=' * 60}")
        print(f"会话: {session_id}")
        print(f"{'=' * 60}")

        seg_dict = sessions[session_id]
        sorted_segs = sorted(seg_dict.keys())

        print(f"时间段范围: {sorted_segs[0]} - {sorted_segs[-1]} (共 {len(sorted_segs)} 个)")

        # 统计每个时间段的样本数
        seg_counts = []
        for seg_id in sorted_segs[:20]:  # 只看前20个时间段
            samples = seg_dict[seg_id]
            seg_counts.append(len(samples))

            # 详细信息
            speakers = set(s['speaker_idx'] for s in samples)
            audio_count = sum(1 for s in samples if s['has_audio'])

            status = "✓" if len(speakers) == 2 else "✗"
            print(f"  Seg {seg_id:4d}: {len(samples)} 样本, "
                  f"说话人={sorted(speakers)}, 多模态={audio_count} {status}")

        # 统计
        print(f"\n统计:")
        print(f"  每时间段平均样本数: {sum(seg_counts) / len(seg_counts):.2f}")
        print(f"  双人时间段数: {sum(1 for c in seg_counts if c >= 2)}/{len(seg_counts)}")

        # 检查交替发言模式
        print(f"\n检查交替发言模式（前30个时间段）:")
        audio_pattern = []
        for seg_id in sorted_segs[:30]:
            samples = seg_dict[seg_id]
            # 按说话人排序
            samples_sorted = sorted(samples, key=lambda x: x['speaker_idx'])
            pattern = ''.join(['A' if s['has_audio'] else 'S' for s in samples_sorted])
            audio_pattern.append(pattern)

        print("  " + " ".join(audio_pattern))
        print("  说明: A=有音频(说话), S=沉默(只有生理信号)")

        # 统计模式
        from collections import Counter
        pattern_counts = Counter(audio_pattern)
        print(f"\n  模式统计:")
        for pattern, count in pattern_counts.most_common(5):
            print(f"    {pattern}: {count} 次")


if __name__ == "__main__":
    sample_index_path = sys.argv[1] if len(sys.argv) > 1 else \
        "/root/autodl-tmp/projectkemo/output/data/sample_index.json"

    analyze_timeline(sample_index_path)
