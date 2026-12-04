import os
# Configure deterministic CUDA operations
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import random
import csv
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from torch.nn import Linear, ModuleDict
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GATv2Conv, HeteroConv
from torch_geometric.utils import dropout_edge
import seaborn as sns
from sklearn.metrics import confusion_matrix
import numpy as np
from pathlib import Path


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Enable deterministic cuDNN operations
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # Disable TF32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    # Enforce deterministic algorithms
    torch.use_deterministic_algorithms(True)


def normalize_features(train_list, val_list, test_list):
    print(">>> Normalizing features (Z-score)...")
    stats = {}
    node_types = train_list[0].node_types

    for nt in node_types:
        all_x = torch.cat([data[nt].x for data in train_list], dim=0)
        mean = all_x.mean(dim=0)
        std = all_x.std(dim=0)
        std[std < 1e-5] = 1.0
        stats[nt] = {'mean': mean, 'std': std}

    for dataset in [train_list, val_list, test_list]:
        for data in dataset:
            for nt in node_types:
                x = data[nt].x.clone()
                if nt == 'col_hinge':
                    num_phys_features = x.size(1) - 2
                    x[:, :num_phys_features] = (x[:, :num_phys_features] - stats[nt]['mean'][:num_phys_features]) / \
                                               stats[nt]['std'][:num_phys_features]
                else:
                    x = (x - stats[nt]['mean']) / stats[nt]['std']
                data[nt].x = x

    return train_list, val_list, test_list, stats


class FrameDamagePredictor(torch.nn.Module):
    def __init__(self, in_channels_dict, hidden_channels=64, out_channels=5, num_layers=3, drop_edge_prob=0.2):
        super().__init__()
        self.drop_edge_prob = drop_edge_prob

        self.encoder = ModuleDict()
        for node_type, in_channels in in_channels_dict.items():
            self.encoder[node_type] = Linear(in_channels, hidden_channels)

        self.convs = torch.nn.ModuleList()
        self.norms = torch.nn.ModuleList()

        for _ in range(num_layers):
            conv = HeteroConv({
                ('col_hinge', 'connects_to', 'joint'): GATv2Conv(hidden_channels, hidden_channels, heads=2, concat=False, add_self_loops=False),
                ('joint', 'receives_from', 'col_hinge'): GATv2Conv(hidden_channels, hidden_channels, heads=2, concat=False, add_self_loops=False),
                ('joint', 'linked_to', 'joint'): GATv2Conv(hidden_channels, hidden_channels, heads=2, concat=False, add_self_loops=False),
                ('col_hinge', 'intra_column', 'col_hinge'): GATv2Conv(hidden_channels, hidden_channels, heads=2, concat=False, add_self_loops=False),
                ('col_hinge', 'reports_to', 'global'): GATv2Conv(hidden_channels, hidden_channels, heads=1, concat=False, add_self_loops=False),
                ('global', 'broadcasts_to', 'col_hinge'): GATv2Conv(hidden_channels, hidden_channels, heads=1, concat=False, add_self_loops=False),
            }, aggr='sum')
            self.convs.append(conv)
            self.norms.append(nn.LayerNorm(hidden_channels))

        self.decoder = Linear(hidden_channels, out_channels)

    def forward(self, x_dict, edge_index_dict):
        x_dict_out = {}
        for node_type, x in x_dict.items():
            x_dict_out[node_type] = F.relu(self.encoder[node_type](x))

        for conv, norm in zip(self.convs, self.norms):
            if self.drop_edge_prob > 0 and self.training:
                edge_index_dict_dropped = {}
                for edge_type, ei in edge_index_dict.items():
                    ei_dropped, _ = dropout_edge(ei, p=self.drop_edge_prob, training=True)
                    edge_index_dict_dropped[edge_type] = ei_dropped
                current_edge_index = edge_index_dict_dropped
            else:
                current_edge_index = edge_index_dict

            residual = x_dict_out
            x_dict_out = conv(x_dict_out, current_edge_index)
            x_dict_out = {key: norm(x) for key, x in x_dict_out.items()}
            x_dict_out = {key: F.elu(x) for key, x in x_dict_out.items()}
            x_dict_out = {key: F.dropout(x, p=0.2, training=self.training) for key, x in x_dict_out.items()}
            x_dict_out = {key: x + residual[key] for key, x in x_dict_out.items()}

        out_hinge = self.decoder(x_dict_out['col_hinge'])
        return out_hinge


def calculate_metrics(preds, targets, num_classes):
    correct = (preds == targets).sum().item()
    total = targets.size(0)
    acc = correct / (total + 1e-8)

    recalls, f1_list = [], []
    for c in range(num_classes):
        tp = ((preds == c) & (targets == c)).sum().item()
        fp = ((preds == c) & (targets != c)).sum().item()
        fn = ((preds != c) & (targets == c)).sum().item()

        precision = tp / (tp + fp + 1e-8)
        recall = tp / (tp + fn + 1e-8)
        f1 = 2 * (precision * recall) / (precision + recall + 1e-8)
        f1_list.append(f1)
        recalls.append(recall)

    macro_f1 = sum(f1_list) / num_classes
    balanced_acc = sum(recalls) / num_classes
    return acc, macro_f1, balanced_acc, f1_list


class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0, label_smoothing=0.0):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.label_smoothing = label_smoothing

    def forward(self, inputs, targets):
        num_classes = inputs.size(1)
        log_probs = F.log_softmax(inputs, dim=1)
        probs = torch.exp(log_probs)

        if self.label_smoothing > 0:
            smooth_val = self.label_smoothing / (num_classes - 1)
            targets_one_hot = torch.full_like(log_probs, smooth_val)
            targets_one_hot.scatter_(1, targets.unsqueeze(1), 1.0 - self.label_smoothing)
        else:
            targets_one_hot = F.one_hot(targets, num_classes).float()

        pt = (targets_one_hot * probs).sum(dim=1)
        focal_weight = (1 - pt) ** self.gamma
        ce_loss = - (targets_one_hot * log_probs).sum(dim=1)

        if self.alpha is not None:
            if self.alpha.device != inputs.device:
                self.alpha = self.alpha.to(inputs.device)
            loss = self.alpha[targets] * focal_weight * ce_loss
        else:
            loss = focal_weight * ce_loss

        return loss.mean()


plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


def plot_misclassified_structure(data, preds, graph_index, save_dir="error_analysis"):
    os.makedirs(save_dir, exist_ok=True)
    targets = data['col_hinge'].y.cpu().numpy()
    preds = preds.cpu().numpy()

    orig_id = getattr(data, 'original_id', f"TestList_{graph_index}")
    if isinstance(orig_id, torch.Tensor):
        orig_id = orig_id.item()

    is_hidden = data['col_hinge'].train_mask.cpu().numpy().astype(bool)
    visible_mask = ~is_hidden

    color_map = {0: '#1f77b4', 1: '#2ca02c', 2: '#ff7f0e', 3: '#d62728'}

    joint_x = data['joint'].x[:, 0].cpu().numpy()
    joint_y = data['joint'].x[:, 1].cpu().numpy()
    num_hinges = len(targets)

    j_x_of_hinge = np.zeros(num_hinges)
    j_y_of_hinge = np.zeros(num_hinges)

    hinge_x = np.zeros(num_hinges)
    hinge_y = np.zeros(num_hinges)

    edge_h_j = data.edge_index_dict[('col_hinge', 'connects_to', 'joint')].cpu().numpy()
    for h_idx, j_idx in zip(edge_h_j[0], edge_h_j[1]):
        j_x_of_hinge[h_idx] = joint_x[j_idx]
        j_y_of_hinge[h_idx] = joint_y[j_idx]

    edge_c_c = data.edge_index_dict[('col_hinge', 'intra_column', 'col_hinge')].cpu().numpy()
    for u, v in zip(edge_c_c[0], edge_c_c[1]):
        if u < v:
            hx_u, hy_u = j_x_of_hinge[u], j_y_of_hinge[u]
            hx_v, hy_v = j_x_of_hinge[v], j_y_of_hinge[v]

            hinge_x[u] = hx_u + 0.15 * (hx_v - hx_u)
            hinge_y[u] = hy_u + 0.15 * (hy_v - hy_u)

            hinge_x[v] = hx_v + 0.15 * (hx_u - hx_v)
            hinge_y[v] = hy_v + 0.15 * (hy_u - hy_v)

    final_combined_labels = np.where(visible_mask, targets, preds)

    def draw_frame(ax, labels, is_prediction_map=False):
        if ('joint', 'linked_to', 'joint') in data.edge_index_dict:
            edge_j_j = data.edge_index_dict[('joint', 'linked_to', 'joint')].cpu().numpy()
            for u, v in zip(edge_j_j[0], edge_j_j[1]):
                ax.plot([joint_x[u], joint_x[v]], [joint_y[u], joint_y[v]], color='#D3D3D3', lw=1.5, zorder=1)

        if ('col_hinge', 'intra_column', 'col_hinge') in data.edge_index_dict:
            for u, v in zip(edge_c_c[0], edge_c_c[1]):
                ax.plot([j_x_of_hinge[u], j_x_of_hinge[v]], [j_y_of_hinge[u], j_y_of_hinge[v]], color='#696969', lw=2.5,
                        zorder=2)

        for i in range(num_hinges):
            color = color_map[labels[i]]
            if is_prediction_map and visible_mask[i]:
                ax.scatter(hinge_x[i], hinge_y[i], c=color, s=100, edgecolors='black', linewidths=2.0, zorder=4)
            elif is_prediction_map and not visible_mask[i]:
                ax.scatter(hinge_x[i], hinge_y[i], c=color, s=60, edgecolors='gray', linewidths=0.5, alpha=0.9,
                           zorder=3)
            else:
                ax.scatter(hinge_x[i], hinge_y[i], c=color, s=60, edgecolors='black', linewidths=0.8, zorder=3)

        ax.set_aspect('auto')
        ax.axis('off')

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 9))
    draw_frame(ax1, targets, is_prediction_map=False)
    ax1.set_title("Ground-truth damage map", fontsize=15, pad=15)

    draw_frame(ax2, final_combined_labels, is_prediction_map=True)
    ax2.set_title("Combined damage map\n[Large black circles = observed, small gray circles = inferred]", fontsize=15, pad=15)

    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', label='Slight (DS1)', markerfacecolor=color_map[0], markersize=10),
        Line2D([0], [0], marker='o', color='w', label='Moderate (DS2)', markerfacecolor=color_map[1], markersize=10),
        Line2D([0], [0], marker='o', color='w', label='Severe (DS3)', markerfacecolor=color_map[2], markersize=10),
        Line2D([0], [0], marker='o', color='w', label='Collapse (DS4)', markerfacecolor=color_map[3], markersize=10)]
    ax2.legend(handles=legend_elements, loc='lower center', bbox_to_anchor=(-0.1, -0.15), ncol=4, fontsize=12)

    plt.suptitle(f"Misclassified structure - Original ID #{orig_id}\n(Test set index #{graph_index})",
                 fontsize=18, weight='bold', y=0.98, color='darkred')

    plt.tight_layout(rect=[0, 0.05, 1, 0.95])

    plt.savefig(os.path.join(save_dir, f'error_graph_origID_{orig_id}.png'), dpi=300)
    plt.close()


if __name__ == "__main__":
    DATA_PATH = Path(__file__).resolve().parent / "MS-1"
    BATCH_SIZE = 128
    HIDDEN_DIM = 128
    EPOCHS = 120
    LR = 0.001
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {DEVICE}")

    train_list = torch.load(os.path.join(DATA_PATH, "train_data.pt"), weights_only=False)
    val_list = torch.load(os.path.join(DATA_PATH, "val_data.pt"), weights_only=False)
    test_list = torch.load(os.path.join(DATA_PATH, "test_data.pt"), weights_only=False)

    train_list, val_list, test_list, feature_stats = normalize_features(train_list, val_list, test_list)

    val_loader = DataLoader(val_list, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_list, batch_size=BATCH_SIZE, shuffle=False)

    sample_data = train_list[0]
    in_channels_dict = {nt: sample_data[nt].x.size(1) for nt in sample_data.node_types}
    NUM_CLASSES = getattr(sample_data, 'num_classes', 4)
    CLASS_WEIGHTS = sample_data.class_weights.to(DEVICE)

    print(f"Number of classes: {NUM_CLASSES}")
    print(f"Col_hinge input dimension: {in_channels_dict['col_hinge']}")

    SEEDS = [17, 42, 123, 2025, 3407]
    seed_results = []

    for seed in SEEDS:
        set_seed(seed)
        print(f"\n{'=' * 18} Random seed: {seed} {'=' * 18}")

        train_generator = torch.Generator()
        train_generator.manual_seed(seed)
        train_loader = DataLoader(
            train_list, batch_size=BATCH_SIZE, shuffle=True, generator=train_generator
        )

        MODEL_SAVE_PATH = os.path.join(DATA_PATH, f"best_model_seed_{seed}.pth")

        model = FrameDamagePredictor(in_channels_dict, hidden_channels=HIDDEN_DIM, out_channels=NUM_CLASSES, num_layers=4,
                                     drop_edge_prob=0.2).to(DEVICE)
        optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=5e-4)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=10)
        criterion = FocalLoss(alpha=CLASS_WEIGHTS, gamma=2.0, label_smoothing=0.1)

        history = {'train_loss': [], 'val_loss': [], 'val_acc': [], 'val_f1': [], 'val_balanced_acc': []}
        best_val_f1 = 0.0

        print(f"=== Training (inference from observed to unobserved nodes) ===")

        for epoch in range(1, EPOCHS + 1):
            model.train()
            total_loss, count = 0, 0

            for batch in train_loader:
                batch = batch.to(DEVICE)
                optimizer.zero_grad()

                target_mask = batch['col_hinge'].train_mask.bool()
                targets = batch['col_hinge'].y

                out = model(batch.x_dict, batch.edge_index_dict)

                if target_mask.sum() > 0:
                    loss = criterion(out[target_mask], targets[target_mask])
                    loss.backward()
                    optimizer.step()
                    total_loss += loss.item()
                    count += 1

            avg_train_loss = total_loss / count if count > 0 else 0

            model.eval()
            val_loss, val_count = 0, 0
            all_preds, all_targets = [], []

            with torch.no_grad():
                for batch in val_loader:
                    batch = batch.to(DEVICE)
                    target_mask = batch['col_hinge'].train_mask.bool()
                    targets = batch['col_hinge'].y

                    out = model(batch.x_dict, batch.edge_index_dict)

                    if target_mask.sum() > 0:
                        val_loss += criterion(out[target_mask], targets[target_mask]).item()
                        all_preds.append(out[target_mask].argmax(dim=1))
                        all_targets.append(targets[target_mask])
                        val_count += 1

            avg_val_loss = val_loss / val_count if val_count > 0 else 0

            if len(all_preds) > 0:
                val_acc, val_f1, val_balanced, _ = calculate_metrics(torch.cat(all_preds), torch.cat(all_targets),
                                                                     NUM_CLASSES)
            else:
                val_acc, val_f1, val_balanced = 0, 0, 0

            history['train_loss'].append(avg_train_loss)
            history['val_loss'].append(avg_val_loss)
            history['val_acc'].append(val_acc)
            history['val_f1'].append(val_f1)
            history['val_balanced_acc'].append(val_balanced)

            print(f'Epoch {epoch:02d} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | '
                  f'Acc (unobserved): {val_acc:.4f} | F1 (unobserved): {val_f1:.4f} | BAcc (unobserved): {val_balanced:.4f}')

            scheduler.step(val_f1)

            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                torch.save(model.state_dict(), MODEL_SAVE_PATH)

        plt.figure(figsize=(12, 5))
        plt.subplot(1, 2, 1)
        plt.plot(history['train_loss'], label='Train Loss (Unknown Nodes)')
        plt.plot(history['val_loss'], label='Val Loss (Unknown Nodes)')
        plt.title('Inference Loss Curve')
        plt.legend()

        plt.subplot(1, 2, 2)
        plt.plot(history['val_acc'], label='Val Accuracy')
        plt.plot(history['val_f1'], label='Val Macro-F1')
        plt.plot(history['val_balanced_acc'], label='Val Balanced Acc')
        plt.title('Inference Performance (On Unknown Nodes)')
        plt.legend()
        plt.savefig(os.path.join(DATA_PATH, f'training_result_seed_{seed}.png'))


        print("\n=== Final test evaluation (inference only) ===")

        model.load_state_dict(torch.load(MODEL_SAVE_PATH, weights_only=True))
        model.eval()

        test_preds, test_targets = [], []
        fatal_error_graph_indices = set()
        current_graph_offset = 0

        with torch.no_grad():
            for batch in test_loader:
                batch = batch.to(DEVICE)
                target_mask = batch['col_hinge'].train_mask.bool()
                targets = batch['col_hinge'].y

                out = model(batch.x_dict, batch.edge_index_dict)
                batch_preds = out.argmax(dim=1)

                if target_mask.sum() > 0:
                    test_preds.append(batch_preds[target_mask])
                    test_targets.append(targets[target_mask])

                graph_ids_in_batch = batch['col_hinge'].batch
                fatal_nodes = ((targets == 3) & (batch_preds <= 1) & target_mask).nonzero(as_tuple=False).view(-1)

                for node_idx in fatal_nodes:
                    local_g_id = graph_ids_in_batch[node_idx].item()
                    global_g_id = current_graph_offset + local_g_id
                    fatal_error_graph_indices.add(global_g_id)

                num_graphs_in_batch = graph_ids_in_batch.max().item() + 1
                current_graph_offset += num_graphs_in_batch

        test_acc, test_macro_f1, test_balanced = float("nan"), float("nan"), float("nan")
        if len(test_preds) > 0:
            all_test_preds = torch.cat(test_preds)
            all_test_targets = torch.cat(test_targets)
            test_acc, test_macro_f1, test_balanced, class_f1s = calculate_metrics(
                all_test_preds, all_test_targets, NUM_CLASSES)

            print(f"Test accuracy (unobserved nodes): {test_acc:.4f}")
            print(f"Test Macro-F1 (unobserved nodes): {test_macro_f1:.4f}")
            print(f"Test Balanced Accuracy (unobserved nodes): {test_balanced:.4f}")
            print("-" * 30)

            cm = confusion_matrix(all_test_targets.cpu().numpy(), all_test_preds.cpu().numpy())
            plt.figure(figsize=(8, 6))
            damage_labels = ["Slight (DS1)", "Moderate (DS2)", "Severe (DS3)", "Collapse (DS4)"]
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=damage_labels, yticklabels=damage_labels,
                        annot_kws={"size": 12})
            plt.xlabel('Predicted damage state')
            plt.ylabel('True damage state (unobserved nodes)')
            plt.title('Confusion matrix for unobserved nodes')
            plt.tight_layout()
            plt.savefig(os.path.join(DATA_PATH, f'confusion_matrix_seed_{seed}.png'), dpi=300)

        if len(fatal_error_graph_indices) > 0:
            print(f"\n>>> Warning:  {len(fatal_error_graph_indices)}  structures contain severe underpredictions (DS4 predicted as DS1/DS2)!")
            for g_idx in fatal_error_graph_indices:
                single_data = test_list[g_idx].clone().to(DEVICE)
                with torch.no_grad():
                    single_out = model(single_data.x_dict, single_data.edge_index_dict)
                    single_preds = single_out.argmax(dim=1)
                plot_misclassified_structure(
                    single_data, single_preds, graph_index=g_idx,
                    save_dir=os.path.join(DATA_PATH, "error_analysis", f"seed_{seed}")
                )
            print(f">>> Error maps saved to error_analysis/seed_{seed} ")
        else:
            print("\n>>> No severe underpredictions (DS4 as DS1/DS2) were found in the test set.")

        seed_results.append({
            "seed": seed,
            "accuracy": float(test_acc),
            "macro_f1": float(test_macro_f1),
            "balanced_accuracy": float(test_balanced),
        })
        print(f"Seed {seed}  test results recorded.")


    print("\n========== Test results across five seeds ==========")
    metric_names = [
        ("accuracy", "Accuracy"),
        ("macro_f1", "Macro-F1"),
        ("balanced_accuracy", "Balanced Accuracy"),
    ]
    for key, label in metric_names:
        values = np.asarray([row[key] for row in seed_results], dtype=float)
        mean_value = np.nanmean(values)
        std_value = np.nanstd(values, ddof=1)
        print(f"{label}: {mean_value:.4f} ± {std_value:.4f}")

    results_csv = os.path.join(DATA_PATH, "five_seed_test_results.csv")
    with open(results_csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f, fieldnames=["seed", "accuracy", "macro_f1", "balanced_accuracy"]
        )
        writer.writeheader()
        writer.writerows(seed_results)
    print(f"Per-seed results saved to: {results_csv}")
