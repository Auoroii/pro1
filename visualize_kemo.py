import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch
import numpy as np
import torch
import yaml
from pathlib import Path
import glob
import os
import sys

# 确保可以导入当前目录的模块
sys.path.append(str(Path(__file__).parent))

from dataset import KemoDatasetConfig, KemoGraphDataset
from models import create_model

# ================= 🎨 风格配置 =================
# 0: LALV(蓝), 1: LAHV(绿), 2: HALV(红), 3: HAHV(橙)
EMOTION_COLORS = {
    0: '#4E79A7',
    1: '#59A14F',
    2: '#E15759',
    3: '#F28E2B'
}
CLASS_NAMES = ['LALV', 'LAHV', 'HALV', 'HAHV']


def set_pub_style():
    """设置出版级绘图风格"""
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arial', 'DejaVu Sans'],
        'figure.dpi': 300,
        'axes.unicode_minus': False
    })


def load_kemo_model(config_path, device):
    """加载 Kemo Stage 2 GNN 模型"""
    with open(config_path, 'r', encoding='utf-8') as f:
        base_config = yaml.safe_load(f)

    # 强制开启 GNN 模式以加载正确的架构
    base_config['enable_gnn'] = True
    # 确保 GNN 参数存在
    if 'gnn_params' not in base_config:
        base_config['gnn_params'] = {
            'hidden_dim': 64, 'num_layers': 2, 'num_heads': 4, 'dropout': 0.5
        }

    # 指向模型目录
    model_dir = Path(base_config['paths']['model_dir'])

    # 寻找最佳模型
    patterns = [
        model_dir / 'best_gnn_model.pth',
        model_dir / 'final_gnn_model.pth',
        model_dir / 'stage2_model.pth'
    ]

    checkpoint_path = None
    for p in patterns:
        if p.exists():
            checkpoint_path = p
            break

    if not checkpoint_path:
        # 如果找不到特定 GNN 模型，尝试寻找任何 .pth
        matches = sorted(list(model_dir.glob('*.pth')))
        if matches:
            checkpoint_path = matches[-1]
            print(f"⚠️ 未找到标准 GNN 模型，尝试加载最新检查点: {checkpoint_path.name}")
        else:
            raise FileNotFoundError(f"❌ 在 {model_dir} 中找不到模型检查点！请先运行 Stage 2 训练。")

    print(f"🔄 Loading model: {checkpoint_path.name}")

    # 创建模型
    model = create_model(base_config).to(device)

    # 加载权重
    state = torch.load(checkpoint_path, map_location=device)
    if 'model_state_dict' in state:
        # 处理可能的键不匹配（有时候保存的键可能有前缀）
        state_dict = state['model_state_dict']
    else:
        state_dict = state

    try:
        model.load_state_dict(state_dict, strict=False)
    except Exception as e:
        print(f"⚠️ 加载权重时出现部分不匹配 (通常是正常的，如果只是缺少 decoder): {e}")

    model.eval()
    return model, base_config


def extract_attention_weights(outputs):
    """
    从 GNN 输出中提取注意力权重
    适配 PyG GATv2Conv 的返回格式: (edge_index, alpha) 或 dict
    """
    if 'attention_weights' not in outputs or not outputs['attention_weights']:
        return []

    # 取最后一层 GNN 的权重
    last_layer_attn = outputs['attention_weights'][-1]

    # 支持两种格式：元组 (edge_index, alpha) 或字典 {'edge_index': ..., 'alpha': ...}
    if isinstance(last_layer_attn, dict):
        edge_index = last_layer_attn['edge_index'].cpu().numpy()
        alpha = last_layer_attn['alpha']
    else:
        # 元组格式
        edge_index, alpha = last_layer_attn
        edge_index = edge_index.cpu().numpy()

    # alpha 形状通常是 [num_edges, num_heads] 或 [num_edges, num_heads, 1]
    if alpha.dim() > 1:
        weights = alpha.mean(dim=1).squeeze().cpu().numpy()
    else:
        weights = alpha.cpu().numpy()

    edges = []
    for i, w in enumerate(weights):
        src = int(edge_index[0, i])
        dst = int(edge_index[1, i])
        edges.append({'src': src, 'dst': dst, 'weight': float(w)})

    return edges


def visualize_temporal_topology(
        participant_id: str,
        window_idx: int,
        node_preds: np.ndarray,
        node_confidences: np.ndarray,
        is_multimodal: np.ndarray,
        interactions: list,
        save_path: Path
):
    """
    绘制单链时序拓扑图 (Single Strand Temporal Topology)
    展示模型如何在时间步之间分配注意力
    """
    set_pub_style()
    num_nodes = len(node_preds)

    # 动态画布高度
    fig, ax = plt.subplots(figsize=(8, max(8, num_nodes * 0.4)))

    # 1. 节点布局：垂直排列，时间从上到下
    pos = {}
    for i in range(num_nodes):
        x = 0.5  # 居中
        y = -i  # 越往下时间越晚
        pos[i] = (x, y)

    # 2. 绘制时间轴背景
    ax.vlines(0.5, -num_nodes + 1, 0, color='gray', alpha=0.1, linewidth=20, zorder=0)
    for i in range(num_nodes):
        ax.text(0.35, -i, f"t={i}", ha='right', va='center', fontsize=8, color='gray', alpha=0.6)

    # 3. 绘制交互边 (注意力弧线)
    sorted_edges = sorted(interactions, key=lambda x: x['weight'])

    max_weight = max([abs(e['weight']) for e in sorted_edges]) if sorted_edges else 1.0

    for edge in sorted_edges:
        src, dst, weight = edge['src'], edge['dst'], edge['weight']

        if src == dst:
            continue

        if abs(weight) < 0.05:
            continue

        norm_weight = abs(weight) / max_weight

        dist = abs(src - dst)
        if dist == 1:
            color = '#4E79A7'
            style = '-'
            rad = 0.2
            alpha = min(0.8, norm_weight + 0.2)
        else:
            color = '#9467BD'
            style = '--'
            rad = 0.4 + (dist * 0.05)
            alpha = min(0.6, norm_weight * 2.0)

        linewidth = 0.5 + norm_weight * 2.5

        start = pos[src]
        end = pos[dst]

        arrow = FancyArrowPatch(
            posA=start, posB=end,
            connectionstyle=f"arc3,rad={rad}",
            color=color, alpha=alpha, linestyle=style,
            linewidth=linewidth,
            arrowstyle="->",
            mutation_scale=10,
            zorder=2
        )
        ax.add_patch(arrow)

    # 4. 绘制节点
    for i in range(num_nodes):
        x, y = pos[i]
        pred = node_preds[i]
        conf = node_confidences[i]
        is_mm = is_multimodal[i]

        marker = 'o' if is_mm else 's'
        face_color = EMOTION_COLORS[pred]
        edge_color = 'black' if is_mm else 'gray'
        size = 250 * (0.5 + conf)

        ax.scatter(x, y, s=size, c=face_color, edgecolors=edge_color,
                   linewidth=1.5, marker=marker, zorder=10)

    legend_elements = [
        plt.Line2D([0], [0], marker='o', color='w', markeredgecolor='black', markerfacecolor='gray', markersize=10,
                   label='Multimodal (Audio+Physio)'),
        plt.Line2D([0], [0], marker='s', color='w', markeredgecolor='gray', markerfacecolor='gray', markersize=10,
                   label='Physio Only'),
        plt.Line2D([0], [0], color='#4E79A7', lw=2, label='Local Attention (t±1)'),
        plt.Line2D([0], [0], color='#9467BD', lw=2, linestyle='--', label='Long-range Attention'),
    ]
    for idx, name in enumerate(CLASS_NAMES):
        legend_elements.append(mpatches.Patch(color=EMOTION_COLORS[idx], label=name))

    ax.legend(handles=legend_elements, loc='upper center', bbox_to_anchor=(0.5, -0.01),
              ncol=2, frameon=True, fontsize=9)

    ax.set_xlim(0.2, 0.8)
    ax.set_ylim(-num_nodes - 1, 1)
    ax.axis('off')

    plt.title(f"Temporal Attention: {participant_id}\nWindow {window_idx}", pad=20, fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✅ Saved graph: {save_path}")
    plt.close()


def visualize_dual_interaction_topology(
        session_label: str,
        window_idx: int,
        node_preds: np.ndarray,
        node_confidences: np.ndarray,
        is_multimodal: np.ndarray,
        speakers: np.ndarray,
        segment_ids: np.ndarray,
        speaker_id_to_name: list,
        interactions: list,
        save_path: Path
):
    """DNA 风格的双人交互拓扑可视化"""
    if len(node_preds) == 0:
        return

    set_pub_style()

    min_seg = int(segment_ids.min())
    max_seg = int(segment_ids.max())
    time_span = max(1, max_seg - min_seg + 1)

    fig, ax = plt.subplots(figsize=(12, max(10, time_span * 0.5)))

    unique_speakers = np.unique(speakers)
    unique_speakers.sort()

    if len(unique_speakers) <= 1:
        speaker_positions = {unique_speakers[0]: 0.5}
    elif len(unique_speakers) == 2:
        speaker_positions = {unique_speakers[0]: 0.35, unique_speakers[1]: 0.65}
    else:
        xs = np.linspace(0.2, 0.8, len(unique_speakers))
        speaker_positions = {spk: xs[i] for i, spk in enumerate(unique_speakers)}

    for t in range(time_span):
        y = -t
        ax.axhline(y, color='gray', alpha=0.05, linewidth=1, linestyle='--')
        if t % 2 == 0:
            ax.text(0.5, y, f"t={min_seg + t}", ha='center', va='center', color='gray', fontsize=8, alpha=0.4)

    pos = {}
    for idx in range(len(node_preds)):
        speaker_idx = speakers[idx]
        x = speaker_positions.get(speaker_idx, 0.5)
        y = -(segment_ids[idx] - min_seg)
        pos[idx] = (x, y)

    sorted_edges = sorted(interactions, key=lambda x: abs(x['weight']))
    max_weight = max([abs(e['weight']) for e in sorted_edges]) if sorted_edges else 1.0

    for edge in sorted_edges:
        src, dst, weight = edge['src'], edge['dst'], edge['weight']
        # 过滤掉权重绝对值小于 0.05 的边
        if src == dst or abs(weight) < 0.1:
            continue

        type_src = bool(is_multimodal[src])
        type_dst = bool(is_multimodal[dst])
        same_speaker = speakers[src] == speakers[dst]

        if type_src and type_dst:
            color = '#E15759'
            style = '-'
            zorder = 3
            base_alpha = 0.9
        elif not type_src and not type_dst:
            color = '#4E79A7'
            style = ':'
            zorder = 1
            base_alpha = 0.4
        else:
            color = '#9467BD'
            style = '-'
            zorder = 2
            base_alpha = 0.7

        norm_weight = abs(weight) / max_weight
        alpha = min(base_alpha, norm_weight * 2.0)
        linewidth = 0.5 + norm_weight * 3.0
        rad = 0.3 if same_speaker else 0.1

        arrow = FancyArrowPatch(
            posA=pos[src], posB=pos[dst],
            connectionstyle=f"arc3,rad={rad}",
            color=color, alpha=alpha,
            linestyle=style, linewidth=linewidth,
            arrowstyle="-", mutation_scale=10, zorder=zorder
        )
        ax.add_patch(arrow)

    for idx in range(len(node_preds)):
        x, y = pos[idx]
        pred = node_preds[idx]
        conf = node_confidences[idx]
        is_mm = bool(is_multimodal[idx])

        marker = 'o' if is_mm else 's'
        face_color = EMOTION_COLORS[pred]
        edge_color = 'black' if is_mm else 'gray'
        size = 300 * (0.6 + conf)

        ax.scatter(x, y, s=size, c=face_color, edgecolors=edge_color,
                   linewidth=1.5, marker=marker, zorder=10)

    for spk_idx, xpos in speaker_positions.items():
        label = speaker_id_to_name[spk_idx] if spk_idx < len(speaker_id_to_name) else f"Speaker {spk_idx}"
        ax.text(xpos, 1.0, label, ha='center', fontsize=16, fontweight='bold', color='#333')

    legend_elements = [
        plt.Line2D([0], [0], color='#E15759', lw=2, label='Talking ↔ Talking'),
        plt.Line2D([0], [0], color='#9467BD', lw=2, label='Talking ↔ Silent'),
        plt.Line2D([0], [0], color='#4E79A7', lw=2, linestyle=':', label='Silent ↔ Silent'),
        plt.Line2D([0], [0], marker='o', color='w', markeredgecolor='black', markerfacecolor='gray', markersize=10,
                   label='Multimodal (Circle)'),
        plt.Line2D([0], [0], marker='s', color='w', markeredgecolor='gray', markerfacecolor='gray', markersize=10,
                   label='Physio Only (Square)'),
    ]
    for idx, name in enumerate(CLASS_NAMES):
        legend_elements.append(mpatches.Patch(color=EMOTION_COLORS[idx], label=name))

    ax.legend(handles=legend_elements, loc='upper center', bbox_to_anchor=(0.5, -0.02),
              ncol=3, frameon=True, fontsize=10)

    ax.set_xlim(0.1, 0.9)
    ax.set_ylim(-time_span - 2, 2)
    ax.axis('off')

    plt.title(f"DNA Interaction Topology: {session_label}\nWindow {window_idx}", pad=30,
              fontsize=18, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✅ Saved graph: {save_path}")
    plt.close()


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    config_path = Path(__file__).parent / 'config.yaml'

    try:
        # 1. 加载模型
        model, base_config = load_kemo_model(config_path, device)

        # 2. 准备数据集配置
        paths = base_config.get('paths', {})
        data_params = base_config.get('data_params', {})
        audio_params = base_config.get('audio_params', {})

        dataset_config = KemoDatasetConfig(
            data_dir=paths.get('data_dir', ''),
            wav2vec_features_dir=paths.get('wav2vec_features_dir', ''),
            window_size=data_params.get('segment_duration', 5.0),
            hop_size=data_params.get('hop_duration', 5.0),
            wav2vec_dim=audio_params.get('wav2vec_dim', 768),
            graph_window_size=data_params.get('graph_window_size', 60),
            graph_window_overlap=data_params.get('graph_window_overlap', 30),
            use_augmentation=False
        )

        # 3. 加载测试集 (Graph 模式)
        print("📊 Loading KemoGraphDataset (Test Split)...")
        dataset = KemoGraphDataset(dataset_config, split='test')
        print(f"📊 Loaded {len(dataset)} windows.")

        # 4. 创建输出目录
        base_output_dir = Path(paths.get('output_dir', './output'))
        single_output_dir = base_output_dir / "viz_temporal_topology"
        dual_output_dir = base_output_dir / "viz_dual_topology"
        single_output_dir.mkdir(parents=True, exist_ok=True)
        dual_output_dir.mkdir(parents=True, exist_ok=True)

        # 5. 随机抽取样本进行可视化
        import random
        indices = list(range(len(dataset)))
        random.shuffle(indices)

        count = 0
        max_viz = 10  # 限制可视化数量

        for idx in indices:
            if count >= max_viz:
                break

            # 获取图数据
            data = dataset[idx]

            # 跳过空数据
            if data.num_nodes == 0:
                continue

            # 检查是否有双人数据属性
            if not hasattr(data, 'segment_ids') or not hasattr(data, 'speakers'):
                print(f"⚠️ Window {idx} missing segment_ids/speakers, skipping...")
                continue

            # 获取会话ID
            session_id = dataset.windows[idx][0]  # windows 是 (session_id, start, end)

            # 判断模态（在移动到GPU前）
            x_audio_sum = data.x_audio.abs().sum(dim=(1, 2))
            is_multimodal = (x_audio_sum > 1e-4).numpy()

            # 只可视化包含混合模态的窗口（更有意义）
            if not (np.any(is_multimodal) and np.any(~is_multimodal)):
                continue

            print(f"   🎨 Plotting {session_id} Window {idx} (Nodes: {data.num_nodes}, Speakers: {len(np.unique(data.speakers.numpy()))})...")

            data = data.to(device)

            # 推理
            with torch.no_grad():
                outputs = model(data, return_attention=True)

            logits = outputs['logits']
            probs = torch.softmax(logits, dim=1)
            confidences, preds = torch.max(probs, dim=1)

            # 提取注意力边
            interactions = extract_attention_weights(outputs)

            if len(interactions) == 0:
                print(f"   ⚠️ No attention weights extracted for window {idx}, skipping...")
                continue

            segment_ids = data.segment_ids.detach().cpu().numpy()
            speakers = data.speakers.detach().cpu().numpy()
            speaker_names = getattr(data, 'speaker_id_to_name', [])

            # 优先使用DNA双人可视化
            save_path = dual_output_dir / f"dna_{session_id}_win{idx}.png"

            visualize_dual_interaction_topology(
                session_id,
                idx,
                preds.cpu().numpy(),
                confidences.cpu().numpy(),
                is_multimodal,
                speakers,
                segment_ids,
                speaker_names,
                interactions,
                save_path
            )

            count += 1

        print(f"\n🎉 Visualization saved to: {base_output_dir}")

    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()