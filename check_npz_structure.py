#!/usr/bin/env python3
"""
检查 K-EmoCon .npz 文件的结构
用于调试标签加载问题
"""

import numpy as np
from pathlib import Path
import argparse


def check_npz_file(file_path: str):
    """检查单个npz文件的结构"""
    print(f"\n{'=' * 80}")
    print(f"文件: {file_path}")
    print(f"{'=' * 80}")

    try:
        data = np.load(file_path, allow_pickle=True)

        print(f"\n可用的键: {list(data.keys())}")
        print(f"\n详细信息:")

        for key in data.keys():
            value = data[key]
            print(f"\n  键: {key}")
            print(f"    类型: {type(value)}")

            if isinstance(value, np.ndarray):
                print(f"    形状: {value.shape}")
                print(f"    数据类型: {value.dtype}")

                # 如果是小数组，打印内容
                if value.size <= 10:
                    print(f"    内容: {value}")
                elif value.size <= 100:
                    print(f"    前10个值: {value.flat[:10]}")
                else:
                    print(f"    统计: min={value.min():.4f}, max={value.max():.4f}, mean={value.mean():.4f}")
            else:
                print(f"    值: {value}")

        # 检查标签
        print(f"\n{'=' * 80}")
        print("标签检查:")
        print(f"{'=' * 80}")

        arousal = None
        valence = None

        # 尝试多种可能的键
        if 'arousal' in data:
            arousal = data['arousal']
            print(f"  arousal: {arousal}")
        elif 'arousal_mean' in data:
            arousal = data['arousal_mean']
            print(f"  arousal_mean: {arousal}")

        if 'valence' in data:
            valence = data['valence']
            print(f"  valence: {valence}")
        elif 'valence_mean' in data:
            valence = data['valence_mean']
            print(f"  valence_mean: {valence}")

        if 'metadata' in data:
            metadata = data['metadata']
            print(f"  metadata类型: {type(metadata)}")
            if isinstance(metadata, np.ndarray):
                metadata = metadata.item()
            if isinstance(metadata, dict):
                print(f"  metadata内容: {metadata}")

        if arousal is None and valence is None:
            print("  ⚠️  未找到arousal和valence标签！")

    except Exception as e:
        print(f"错误: {e}")
        import traceback
        traceback.print_exc()


def main():
    parser = argparse.ArgumentParser(description='检查K-EmoCon npz文件结构')
    parser.add_argument('--file', type=str, help='单个npz文件路径')
    parser.add_argument('--dir', type=str, help='包含npz文件的目录')
    parser.add_argument('--num', type=int, default=5, help='检查前N个文件（当使用--dir时）')

    args = parser.parse_args()

    if args.file:
        # 检查单个文件
        check_npz_file(args.file)
    elif args.dir:
        # 检查目录中的前N个文件
        npz_files = sorted(Path(args.dir).glob('**/*.npz'))
        print(f"找到 {len(npz_files)} 个npz文件")
        print(f"检查前 {args.num} 个文件...")

        for npz_file in npz_files[:args.num]:
            check_npz_file(str(npz_file))
    else:
        print("请提供 --file 或 --dir 参数")
        parser.print_help()


if __name__ == '__main__':
    main()
