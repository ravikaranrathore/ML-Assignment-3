import os
import sys
import json
import time
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.dataset import get_cifar10_dataloaders, SEED
from src.models import StandardMLP, LocallyConnectedNet, ConvNet, count_parameters

RESULTS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "results"))
FIGURES_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "figures"))
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)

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
    with torch.no_grad():
        for imgs, lbls, _, _ in loader:
            imgs, lbls = imgs.to(device), lbls.to(device)
            logits = model(imgs)
            loss = criterion(logits, lbls)
            preds = logits.argmax(dim=1)
            total_loss += loss.item() * len(lbls)
            total_correct += (preds == lbls).sum().item()
            total_samples += len(lbls)
    return total_loss / total_samples, 100.0 * total_correct / total_samples

def run_q1_part_a(epochs=20, batch_size=256):
    print("\n" + "="*60)
    print("Q1 Part (a): MLP Failure Mode Disentanglement Comparison")
    print("="*60)
    
    # Standard dataloaders
    train_loader, val_loader, test_loader = get_cifar10_dataloaders(batch_size=batch_size)
    
    # Models:
    # 1. Standard Global MLP (Global receptive fields, no weight sharing)
    # 2. Locally-Connected Network (Local receptive fields, no weight sharing)
    # 3. Parameter-matched CNN (Local receptive fields, with weight sharing)
    models = {
        "Global_MLP": StandardMLP(in_features=3072, hidden_dims=[100, 100], num_classes=10),
        "Locally_Connected_Net": LocallyConnectedNet(num_classes=10),
        "Parameter_Matched_CNN": ConvNet(num_classes=10, channels=[16, 32, 64], fc_dim=64)
    }
    
    histories = {}
    test_results = {}
    
    criterion = nn.CrossEntropyLoss()
    
    for name, model in models.items():
        params = count_parameters(model)
        print(f"\n[Q1.a] Training {name} | Parameters: {params:,}")
        model = model.to(device)
        optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        
        hist = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "params": params}
        best_val_acc = 0.0
        best_state = None
        
        t0 = time.time()
        for ep in range(1, epochs + 1):
            tr_loss, tr_acc = train_epoch(model, train_loader, optimizer, criterion)
            va_loss, va_acc = evaluate(model, val_loader, criterion)
            scheduler.step()
            
            hist["train_loss"].append(tr_loss)
            hist["train_acc"].append(tr_acc)
            hist["val_loss"].append(va_loss)
            hist["val_acc"].append(va_acc)
            
            if va_acc > best_val_acc:
                best_val_acc = va_acc
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                
            if ep % 5 == 0 or ep == epochs:
                print(f"  Epoch {ep:2d}/{epochs} | Train Loss: {tr_loss:.4f}, Acc: {tr_acc:.2f}% | Val Loss: {va_loss:.4f}, Acc: {va_acc:.2f}%")
                
        print(f"  Training completed in {time.time()-t0:.1f}s | Best Val Acc: {best_val_acc:.2f}%")
        
        # Load best model based on validation performance only, then test on official test set
        model.load_state_dict(best_state)
        te_loss, te_acc = evaluate(model, test_loader, criterion)
        print(f"  --> Final Official Test Accuracy: {te_acc:.2f}% (Test Loss: {te_loss:.4f})")
        
        histories[name] = hist
        test_results[name] = {"test_acc": te_acc, "test_loss": te_loss, "best_val_acc": best_val_acc, "params": params}
        
    # Plot training and validation curves
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    colors = {"Global_MLP": "#e74c3c", "Locally_Connected_Net": "#e67e22", "Parameter_Matched_CNN": "#2ecc71"}
    
    for name, hist in histories.items():
        c = colors[name]
        lbl = f"{name.replace('_', ' ')} ({hist['params']:,}p)"
        axes[0].plot(range(1, epochs + 1), hist["train_loss"], label=f"{lbl} (Train)", color=c, linestyle="--", alpha=0.7)
        axes[0].plot(range(1, epochs + 1), hist["val_loss"], label=f"{lbl} (Val)", color=c, linewidth=2)
        
        axes[1].plot(range(1, epochs + 1), hist["train_acc"], label=f"{lbl} (Train)", color=c, linestyle="--", alpha=0.7)
        axes[1].plot(range(1, epochs + 1), hist["val_acc"], label=f"{lbl} (Val)", color=c, linewidth=2)
        
    axes[0].set_title("Cross-Entropy Loss vs. Epochs", fontsize=12, fontweight='bold')
    axes[0].set_xlabel("Epoch", fontsize=11)
    axes[0].set_ylabel("Loss", fontsize=11)
    axes[0].grid(True, linestyle=":", alpha=0.6)
    axes[0].legend(fontsize=8)
    
    axes[1].set_title("Classification Accuracy vs. Epochs", fontsize=12, fontweight='bold')
    axes[1].set_xlabel("Epoch", fontsize=11)
    axes[1].set_ylabel("Accuracy (%)", fontsize=11)
    axes[1].grid(True, linestyle=":", alpha=0.6)
    axes[1].legend(fontsize=8)
    
    plt.tight_layout()
    plot_path = os.path.join(FIGURES_DIR, "q1_comparison_curves.png")
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f"[Q1.a] Saved comparison curves to {plot_path}")
    
    return histories, test_results

def run_q1_part_b(epochs=25, batch_size=256, label_noise_ratio=0.5):
    print("\n" + "="*60)
    print("Q1 Part (b): Memorization vs. Generalization Dynamics")
    print("="*60)
    
    # 50% random label noise
    train_loader, val_loader, test_loader = get_cifar10_dataloaders(
        batch_size=batch_size,
        label_noise_ratio=label_noise_ratio
    )
    
    # High-capacity MLP: 3072 -> 512 -> 256 -> 10 (1.7M params)
    model = StandardMLP(in_features=3072, hidden_dims=[512, 256], num_classes=10, dropout=0.0).to(device)
    params = count_parameters(model)
    print(f"[Q1.b] High-capacity MLP parameters: {params:,} (Label Noise: {label_noise_ratio*100:.0f}%)")
    
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    
    history = {
        "train_loss": [],
        "overall_train_acc": [],
        "clean_train_acc": [],
        "noisy_train_acc": [],
        "val_acc": [],
        "val_loss": []
    }
    
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        clean_correct, clean_total = 0, 0
        noisy_correct, noisy_total = 0, 0
        all_correct, all_total = 0, 0
        
        for imgs, lbls, _, is_noisy in train_loader:
            imgs, lbls = imgs.to(device), lbls.to(device)
            optimizer.zero_grad()
            logits = model(imgs)
            loss = criterion(logits, lbls)
            loss.backward()
            optimizer.step()
            
            preds = logits.argmax(dim=1).cpu()
            lbls_cpu = lbls.cpu()
            is_noisy_cpu = is_noisy.cpu().bool()
            
            total_loss += loss.item() * len(lbls)
            all_correct += (preds == lbls_cpu).sum().item()
            all_total += len(lbls)
            
            # Clean subset
            clean_mask = ~is_noisy_cpu
            if clean_mask.sum() > 0:
                clean_correct += (preds[clean_mask] == lbls_cpu[clean_mask]).sum().item()
                clean_total += clean_mask.sum().item()
                
            # Noisy subset
            if is_noisy_cpu.sum() > 0:
                noisy_correct += (preds[is_noisy_cpu] == lbls_cpu[is_noisy_cpu]).sum().item()
                noisy_total += is_noisy_cpu.sum().item()
                
        tr_loss = total_loss / all_total
        tr_acc = 100.0 * all_correct / all_total
        cl_acc = 100.0 * clean_correct / max(1, clean_total)
        no_acc = 100.0 * noisy_correct / max(1, noisy_total)
        
        va_loss, va_acc = evaluate(model, val_loader, criterion)
        
        history["train_loss"].append(tr_loss)
        history["overall_train_acc"].append(tr_acc)
        history["clean_train_acc"].append(cl_acc)
        history["noisy_train_acc"].append(no_acc)
        history["val_acc"].append(va_acc)
        history["val_loss"].append(va_loss)
        
        if ep % 5 == 0 or ep == epochs:
            print(f"  Epoch {ep:2d}/{epochs} | Loss: {tr_loss:.4f} | Clean Train Acc: {cl_acc:.2f}% | Noisy Train Acc: {no_acc:.2f}% | Clean Val Acc: {va_acc:.2f}%")
            
    print(f"  Training finished in {time.time()-t0:.1f}s")
    
    # Official test set evaluation
    te_loss, te_acc = evaluate(model, test_loader, criterion)
    print(f"  --> Final Test Accuracy under 50% training label noise: {te_acc:.2f}%")
    history["final_test_acc"] = te_acc
    history["final_test_loss"] = te_loss
    
    # Plot Memorization Trajectory
    plt.figure(figsize=(9, 5.5))
    epochs_range = range(1, epochs + 1)
    
    plt.plot(epochs_range, history["clean_train_acc"], label="Clean Training Examples (Real Patterns)", color="#27ae60", linewidth=2.5)
    plt.plot(epochs_range, history["val_acc"], label="Clean Validation Set (Generalization)", color="#2980b9", linewidth=2.5, linestyle="-")
    plt.plot(epochs_range, history["noisy_train_acc"], label="Corrupted Training Examples (Memorization)", color="#e74c3c", linewidth=2.5, linestyle="--")
    plt.plot(epochs_range, history["overall_train_acc"], label="Overall Training Accuracy", color="#8e44ad", linewidth=1.5, linestyle=":")
    plt.axhline(y=10.0, color='gray', linestyle='-.', alpha=0.7, label='Random Chance Baseline (10%)')
    
    # Annotation of early structure learning vs late memorization
    plt.axvspan(1, 6, color='#27ae60', alpha=0.1, label="Phase I: Fast Pattern Learning")
    plt.axvspan(6, epochs, color='#e74c3c', alpha=0.1, label="Phase II: Noise Memorization")
    
    plt.title("Q1(b): Memorization vs. Generalization Trajectory (50% Label Noise)", fontsize=12, fontweight='bold')
    plt.xlabel("Training Epochs", fontsize=11)
    plt.ylabel("Accuracy (%)", fontsize=11)
    plt.ylim(0, 105)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(fontsize=9, loc="center right")
    
    plt.tight_layout()
    plot_path = os.path.join(FIGURES_DIR, "q1_memorization_dynamics.png")
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f"[Q1.b] Saved memorization trajectory plot to {plot_path}")
    
    return history

def run_all_q1():
    h_a, res_a = run_q1_part_a(epochs=20)
    h_b = run_q1_part_b(epochs=25)
    
    full_q1_results = {
        "part_a": {
            "test_results": res_a,
            "histories": h_a
        },
        "part_b": {
            "trajectory": h_b
        }
    }
    
    out_file = os.path.join(RESULTS_DIR, "q1_results.json")
    with open(out_file, "w") as f:
        json.dump(full_q1_results, f, indent=2)
    print(f"\n[Q1] All Q1 experiments completed and serialized to {out_file}!")

if __name__ == "__main__":
    run_all_q1()
