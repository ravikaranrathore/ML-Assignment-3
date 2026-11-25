import os
import sys
import json
import time
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.dataset import get_cifar10_dataloaders, SEED
from src.models import StandardMLP, ConvNet, count_parameters

RESULTS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "results"))
FIGURES_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "figures"))
CHECKPOINTS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "checkpoints"))
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)
os.makedirs(CHECKPOINTS_DIR, exist_ok=True)

torch.set_num_threads(4)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def train_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss, total_correct, total_samples = 0.0, 0, 0
    for imgs, lbls, _, _ in loader:
        imgs, lbls = imgs.to(device), lbls.to(device)
        optimizer.zero_grad()
        logits = model(imgs)
        loss = criterion(logits, lbls)
        loss.backward()
        optimizer.step()
        
        preds = logits.argmax(dim=1)
        total_loss += loss.item() * len(lbls)
        total_correct += (preds == lbls).sum().item()
        total_samples += len(lbls)
    return total_loss / total_samples, 100.0 * total_correct / total_samples

def evaluate(model, loader, criterion):
    model.eval()
    total_loss, total_correct, total_samples = 0.0, 0, 0
    all_probs = []
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for imgs, lbls, _, _ in loader:
            imgs, lbls = imgs.to(device), lbls.to(device)
            logits = model(imgs)
            loss = criterion(logits, lbls)
            probs = F.softmax(logits, dim=1)
            preds = logits.argmax(dim=1)
            
            total_loss += loss.item() * len(lbls)
            total_correct += (preds == lbls).sum().item()
            total_samples += len(lbls)
            
            all_probs.append(probs.cpu())
            all_preds.append(preds.cpu())
            all_targets.append(lbls.cpu())
            
    all_probs = torch.cat(all_probs, dim=0).numpy()
    all_preds = torch.cat(all_preds, dim=0).numpy()
    all_targets = torch.cat(all_targets, dim=0).numpy()
    
    acc = 100.0 * total_correct / total_samples
    avg_loss = total_loss / total_samples
    return avg_loss, acc, all_probs, all_preds, all_targets

def compute_ece(probs, targets, n_bins=10):
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = predictions == targets
    
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        bin_lower, bin_upper = bin_boundaries[i], bin_boundaries[i + 1]
        in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
        prop_in_bin = np.mean(in_bin)
        if prop_in_bin > 0:
            accuracy_in_bin = np.mean(accuracies[in_bin])
            avg_confidence_in_bin = np.mean(confidences[in_bin])
            ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
    return float(ece)

def train_and_eval_model(model_builder, condition_name, loader_fn, epochs=10, lr=1e-3, save_path=None):
    train_loader, val_loader, test_loader = loader_fn()
    model = model_builder().to(device)
    params = count_parameters(model)
    
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()
    
    best_val_acc = 0.0
    best_state = None
    hist = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    
    t0 = time.time()
    for ep in range(1, epochs + 1):
        tr_loss, tr_acc = train_epoch(model, train_loader, optimizer, criterion)
        va_loss, va_acc, _, _, _ = evaluate(model, val_loader, criterion)
        scheduler.step()
        
        hist["train_loss"].append(tr_loss)
        hist["train_acc"].append(tr_acc)
        hist["val_loss"].append(va_loss)
        hist["val_acc"].append(va_acc)
        
        if va_acc > best_val_acc:
            best_val_acc = va_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        print(f"  [{condition_name}] Epoch {ep:2d}/{epochs} | Train Acc: {tr_acc:.2f}%, Loss: {tr_loss:.4f} | Val Acc: {va_acc:.2f}%, Loss: {va_loss:.4f}", flush=True)
            
    # Test evaluation
    if save_path is not None and best_state is not None:
        torch.save(best_state, save_path)
    model.load_state_dict(best_state)
    te_loss, te_acc, probs, preds, targets = evaluate(model, test_loader, criterion)
    ece = compute_ece(probs, targets)
    confidences = np.max(probs, axis=1)
    entropy = -np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0)), axis=1)
    
    correct_mask = (preds == targets)
    correct_conf = float(np.mean(confidences[correct_mask])) if correct_mask.sum() > 0 else 0.0
    error_conf = float(np.mean(confidences[~correct_mask])) if (~correct_mask).sum() > 0 else 0.0
    
    print(f"[{condition_name}] Params: {params:,} | Best Val Acc: {best_val_acc:.2f}% | Test Acc: {te_acc:.2f}% | ECE: {ece:.4f} | Correct Conf: {correct_conf:.3f} | Error Conf: {error_conf:.3f}")
    
    return {
        "params": params,
        "best_val_acc": float(best_val_acc),
        "test_acc": float(te_acc),
        "test_loss": float(te_loss),
        "ece": float(ece),
        "mean_confidence": float(np.mean(confidences)),
        "correct_conf": correct_conf,
        "error_conf": error_conf,
        "mean_entropy": float(np.mean(entropy)),
        "history": hist,
        "probs": probs.tolist(),
        "targets": targets.tolist()
    }

def run_q2():
    print("\n" + "="*60)
    print("Q2: CNN vs. MLP Architectural Comparison & Spatial Inductive Biases")
    print("="*60)
    
    # 1. Parameter-matched models (~350k parameters)
    def build_mlp():
        # 3072 -> 110 -> 110 -> 10 => 351,690 params
        return StandardMLP(in_features=3072, hidden_dims=[110, 110], num_classes=10)
        
    def build_cnn():
        # ConvNet [32, 64, 128], fc=128 => 357,514 params
        return ConvNet(num_classes=10, channels=[32, 64, 128], fc_dim=128)
        
    results = {}
    
    # Condition 1: Clean CIFAR-10
    print("\n--- Running Condition 1: Clean CIFAR-10 ---", flush=True)
    c1_loader = lambda: get_cifar10_dataloaders(batch_size=256)
    results["MLP_Clean"] = train_and_eval_model(build_mlp, "MLP_Clean", c1_loader, epochs=10)
    results["CNN_Clean"] = train_and_eval_model(build_cnn, "CNN_Clean", c1_loader, epochs=10, save_path=os.path.join(CHECKPOINTS_DIR, "clean_cnn.pt"))
    
    # Condition 2: Spatially Disturbed (Fixed Pixel Permutation)
    print("\n--- Running Condition 2: Spatially Disturbed (Pixel Permutation) ---", flush=True)
    c2_loader = lambda: get_cifar10_dataloaders(batch_size=256, permute_spatial=True, permute_seed=SEED)
    results["MLP_Permuted"] = train_and_eval_model(build_mlp, "MLP_Permuted", c2_loader, epochs=10)
    results["CNN_Permuted"] = train_and_eval_model(build_cnn, "CNN_Permuted", c2_loader, epochs=10)
    
    # Condition 3: Center Occlusion (16x16 mask)
    print("\n--- Running Condition 3: Center Occlusion (16x16 mask) ---", flush=True)
    c3_loader = lambda: get_cifar10_dataloaders(batch_size=256, corruption={"type": "occlusion", "size": 16})
    results["MLP_Occluded"] = train_and_eval_model(build_mlp, "MLP_Occluded", c3_loader, epochs=10)
    results["CNN_Occluded"] = train_and_eval_model(build_cnn, "CNN_Occluded", c3_loader, epochs=10)
    
    # Plot Confidence & Error Analysis
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    
    # Plot 1: Summary Table / Bar Chart of Test Accuracies
    conditions = ["Clean", "Spatially Permuted", "Center Occlusion (16x16)"]
    mlp_accs = [results["MLP_Clean"]["test_acc"], results["MLP_Permuted"]["test_acc"], results["MLP_Occluded"]["test_acc"]]
    cnn_accs = [results["CNN_Clean"]["test_acc"], results["CNN_Permuted"]["test_acc"], results["CNN_Occluded"]["test_acc"]]
    
    x = np.arange(len(conditions))
    width = 0.35
    
    rects1 = axes[0].bar(x - width/2, mlp_accs, width, label=f'MLP (~{results["MLP_Clean"]["params"]:,}p)', color='#e74c3c', alpha=0.85)
    rects2 = axes[0].bar(x + width/2, cnn_accs, width, label=f'CNN (~{results["CNN_Clean"]["params"]:,}p)', color='#2980b9', alpha=0.85)
    
    axes[0].set_ylabel('Test Accuracy (%)', fontsize=11)
    axes[0].set_title('Test Accuracy across Experimental Conditions', fontsize=12, fontweight='bold')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(conditions, fontsize=10)
    axes[0].legend(fontsize=9)
    axes[0].grid(True, linestyle=":", alpha=0.6, axis='y')
    axes[0].set_ylim(0, 100)
    
    for r in rects1:
        h = r.get_height()
        axes[0].annotate(f'{h:.1f}%', xy=(r.get_x() + r.get_width() / 2, h), xytext=(0, 3),
                         textcoords="offset points", ha='center', va='bottom', fontsize=9, fontweight='bold')
    for r in rects2:
        h = r.get_height()
        axes[0].annotate(f'{h:.1f}%', xy=(r.get_x() + r.get_width() / 2, h), xytext=(0, 3),
                         textcoords="offset points", ha='center', va='bottom', fontsize=9, fontweight='bold')
                         
    # Plot 2: Confidence Distributions (Correct vs Incorrect) for Clean CNN vs MLP
    cnn_probs = np.array(results["CNN_Clean"]["probs"])
    cnn_targets = np.array(results["CNN_Clean"]["targets"])
    cnn_preds = np.argmax(cnn_probs, axis=1)
    cnn_conf = np.max(cnn_probs, axis=1)
    
    mlp_probs = np.array(results["MLP_Clean"]["probs"])
    mlp_targets = np.array(results["MLP_Clean"]["targets"])
    mlp_preds = np.argmax(mlp_probs, axis=1)
    mlp_conf = np.max(mlp_probs, axis=1)
    
    axes[1].hist(cnn_conf[cnn_preds == cnn_targets], bins=20, alpha=0.6, color='#27ae60', label='CNN Correct', density=True)
    axes[1].hist(cnn_conf[cnn_preds != cnn_targets], bins=20, alpha=0.6, color='#e74c3c', label='CNN Errors', density=True)
    axes[1].hist(mlp_conf[mlp_preds == mlp_targets], bins=20, alpha=0.3, color='#2980b9', linestyle='--', label='MLP Correct', density=True)
    axes[1].set_title('Confidence Distribution (Max Softmax Probability)', fontsize=12, fontweight='bold')
    axes[1].set_xlabel('Prediction Confidence', fontsize=11)
    axes[1].set_ylabel('Density', fontsize=11)
    axes[1].legend(fontsize=9)
    axes[1].grid(True, linestyle=":", alpha=0.6)
    
    plt.tight_layout()
    plot_path = os.path.join(FIGURES_DIR, "q2_conditions_and_confidence.png")
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f"[Q2] Saved Q2 analysis figure to {plot_path}")
    
    # Save results to JSON (excluding raw huge probs arrays for compact clean log)
    compact_results = {}
    for k, v in results.items():
        compact_results[k] = {ik: iv for ik, iv in v.items() if ik not in ["probs", "targets"]}
        
    out_file = os.path.join(RESULTS_DIR, "q2_results.json")
    with open(out_file, "w") as f:
        json.dump(compact_results, f, indent=2)
    print(f"[Q2] All Q2 results saved to {out_file}!")
    return compact_results

if __name__ == "__main__":
    run_q2()
