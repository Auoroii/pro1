#!/usr/bin/env python3
"""
生成会话索引文件，用于Stage 2图神经网络训练 (修复版)
自动从 K-EmoCon 的 pXX_YYYY.pt 文件名推断 Session / Speaker
"""

import json
import logging
from pathlib import Path
from collections import defaultdict
from typing import Dict
import argparse


logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def parse_filename(filename: str) -> Dict:
    """
    解析特征文件名

    支持两种格式:
    1. K-EmoCon: p{pid}_{segment_id}.pt (例如 p01_0045.pt)
    2. 通用: {session_id}_{speaker}_{segment_id}.npz
    """
    stem = Path(filename).stem
    parts = stem.split('_')

    # K-EmoCon 格式 pXX_YYYY
    if len(parts) == 2 and parts[0].startswith('p') and parts[0][1:].isdigit():
        participant_str = parts[0]
        segment_str = parts[1]
        try:
            pid = int(participant_str[1:])
            segment_id = int(segment_str)

            # 推断 session 与 speaker
            session_num = (pid + 1) // 2
            session_id = f"Session{session_num:02d}"
            speaker = 'A' if pid % 2 != 0 else 'B'

            return {
                'session_id': session_id,
                'speaker': speaker,
                'segment_id': segment_id
            }
        except ValueError:
            pass

    # 通用格式 {session}_{speaker}_{segment}
    if len(parts) >= 3:
        return {
            'session_id': parts[0],
            'speaker': parts[1],
            'segment_id': int(parts[2])
        }

    raise ValueError(f"无法解析文件名格式: {filename}")


def generate_session_index(data_dir: str, output_path: str) -> Dict:
    session_index = defaultdict(lambda: {'speaker_A': [], 'speaker_B': []})
    data_path = Path(data_dir)

    feature_files = sorted(list(data_path.glob('**/*.pt')) +
                           list(data_path.glob('**/*.npz')))

    logger.info(f"扫描目录: {data_dir}")
    logger.info(f"找到 {len(feature_files)} 个特征文件")

    processed_count = 0
    error_count = 0

    for file_path in feature_files:
        try:
            info = parse_filename(file_path.name)
            session_id = info['session_id']
            speaker = info['speaker']
            segment_id = info['segment_id']

            speaker_key = f'speaker_{speaker}'
            rel_path = str(file_path.relative_to(data_path))

            session_index[session_id][speaker_key].append({
                'file_path': rel_path,
                'segment_id': segment_id,
                'speaker': speaker,
                'session_id': session_id
            })

            processed_count += 1

        except Exception as e:
            if error_count < 5:
                logger.warning(f"处理文件失败 {file_path.name}: {e}")
            elif error_count == 5:
                logger.warning("... 更多错误被抑制 ...")
            error_count += 1

    # 按 segment_id 排序
    for session_id in session_index:
        for speaker_key in ['speaker_A', 'speaker_B']:
            session_index[session_id][speaker_key].sort(key=lambda x: x['segment_id'])

    logger.info("\n=== 会话索引统计 ===")
    logger.info(f"成功处理: {processed_count} 个文件")
    logger.info(f"处理失败: {error_count} 个文件")
    logger.info(f"会话总数: {len(session_index)}")

    for session_id in sorted(session_index.keys()):
        speakers = session_index[session_id]
        a_count = len(speakers['speaker_A'])
        b_count = len(speakers['speaker_B'])
        logger.info(f"  {session_id}: A={a_count}, B={b_count} (Total: {a_count + b_count})")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(dict(session_index), f, indent=2, ensure_ascii=False)

    logger.info(f"\n会话索引已保存到: {output_path}")

    return dict(session_index)


def main():
    parser = argparse.ArgumentParser(description='生成会话索引文件')
    parser.add_argument('--data_dir', type=str, required=True,
                        help='特征文件目录')
    parser.add_argument('--output', type=str, default='session_index.json',
                        help='输出JSON文件路径')

    args = parser.parse_args()

    generate_session_index(args.data_dir, args.output)


if __name__ == '__main__':
    main()
