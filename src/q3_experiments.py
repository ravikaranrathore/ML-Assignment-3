import os
import sys
import json
import time
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.dataset import get_cifar10_dataloaders, load_split_data, SEED, CIFAR_MEAN, CIFAR_STD
from src.models import ConvAutoencoder, ConvNet, count_parameters

RESULTS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "results"))
FIGURES_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "figures"))
CHECKPOINTS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "checkpoints"))
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)
os.makedirs(CHECKPOINTS_DIR, exist_ok=True)

torch.set_num_threads(4)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def train_ae_epoch(model, loader, optimizer, criterion, is_denoising=False, noise_sigma=0.2):
    model.train()
    total_loss, total_samples = 0.0, 0
    for _, _, raw_imgs, _ in loader:
        # raw_imgs: normalized in [0, 1]
        raw_imgs = raw_imgs.to(device)
        if is_denoising:
            noise = torch.randn_like(raw_imgs) * noise_sigma
            inp_imgs = torch.clamp(raw_imgs + noise, 0.0, 1.0)
        else:
            inp_imgs = raw_imgs
            
        optimizer.zero_grad()
        recon = model(inp_imgs)
        loss = criterion(recon, raw_imgs)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item() * len(raw_imgs)
        total_samples += len(raw_imgs)
    return total_loss / total_samples

def evaluate_ae(model, loader, criterion, is_denoising=False, noise_sigma=0.2):
    model.eval()
    total_loss, total_samples = 0.0, 0
    with torch.no_grad():
        for _, _, raw_imgs, _ in loader:
            raw_imgs = raw_imgs.to(device)
            if is_denoising:
                noise = torch.randn_like(raw_imgs) * noise_sigma
                inp_imgs = torch.clamp(raw_imgs + noise, 0.0, 1.0)
            else:
                inp_imgs = raw_imgs
                
            recon = model(inp_imgs)
            loss = criterion(recon, raw_imgs)
            total_loss += loss.item() * len(raw_imgs)
            total_samples += len(raw_imgs)
    return total_loss / total_samples

def train_autoencoder(latent_dim, is_denoising=False, noise_sigma=0.2, epochs=15, batch_size=256, lr=1e-3):
    name = f"DAE_{latent_dim}" if is_denoising else f"AE_{latent_dim}"
    print(f"\n[Q3] Training {name} (latent_dim={latent_dim}, denoising={is_denoising})...")
    
    train_loader, val_loader, test_loader = get_cifar10_dataloaders(batch_size=batch_size)
    model = ConvAutoencoder(latent_dim).to(device)
    params = count_parameters(model)
    print(f"  Parameters: {params:,}")
    
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.MSELoss()
    
    best_val_loss = float('inf')
    best_state = None
    history = {"train_loss": [], "val_loss": []}
    
    t0 = time.time()
    for ep in range(1, epochs + 1):
        tr_loss = train_ae_epoch(model, train_loader, optimizer, criterion, is_denoising, noise_sigma)
        va_loss = evaluate_ae(model, val_loader, criterion, is_denoising, noise_sigma)
        scheduler.step()
        
        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)
        
        if va_loss < best_val_loss:
            best_val_loss = va_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            
        if ep % 5 == 0 or ep == epochs:
            print(f"  Epoch {ep:2d}/{epochs} | Train MSE: {tr_loss:.5f} | Val MSE: {va_loss:.5f}")
            
    print(f"  Training finished in {time.time()-t0:.1f}s | Best Val MSE: {best_val_loss:.5f}")
    
    model.load_state_dict(best_state)
    te_loss = evaluate_ae(model, test_loader, criterion, is_denoising, noise_sigma)
    print(f"  --> Final Test MSE: {te_loss:.5f}")
    
    # Save checkpoint
    ckpt_path = os.path.join(CHECKPOINTS_DIR, f"{name}.pt")
    torch.save(best_state, ckpt_path)
    
    return model, {
        "name": name,
        "latent_dim": latent_dim,
        "is_denoising": is_denoising,
        "params": params,
        "best_val_mse": float(best_val_loss),
        "test_mse": float(te_loss),
        "history": history
    }

def extract_features(model, loader):
    model.eval()
    all_features, all_labels = [], []
    with torch.no_grad():
        for _, lbls, raw_imgs, _ in loader:
            raw_imgs = raw_imgs.to(device)
            z = model.encode(raw_imgs)
            all_features.append(z.cpu().numpy())
            all_labels.append(lbls.numpy())
    return np.concatenate(all_features, axis=0), np.concatenate(all_labels, axis=0)

def evaluate_linear_probe(train_z, train_y, val_z, val_y, test_z, test_y):
    # Hyperparameter search over C
    best_c = 1.0
    best_val_acc = 0.0
    for c in [0.01, 0.1, 1.0, 10.0]:
        clf = LogisticRegression(C=c, max_iter=200, random_state=SEED)
        clf.fit(train_z[:10000], train_y[:10000]) # Fast fit on 10k subset for probe tuning
        val_pred = clf.predict(val_z)
        val_acc = accuracy_score(val_y, val_pred)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_c = c
            
    # Fit full train
    final_clf = LogisticRegression(C=best_c, max_iter=300, random_state=SEED)
    final_clf.fit(train_z, train_y)
    test_acc = accuracy_score(test_y, final_clf.predict(test_z))
    return float(test_acc * 100.0), float(best_val_acc * 100.0), best_c

def run_q3():
    print("\n" + "="*60)
    print("Q3: Convolutional Autoencoders, Denoising & Latent Representation Probing")
    print("="*60)
    
    # Part (a): Train 3 Clean Autoencoders differing only in bottleneck capacity
    bottlenecks = [32, 128, 512]
    clean_models = {}
    clean_results = {}
    
    for b in bottlenecks:
        model, res = train_autoencoder(b, is_denoising=False, epochs=10)
        clean_models[b] = model
        clean_results[b] = res
        
    # Validation Model Selection
    best_clean_b = min(clean_results.keys(), key=lambda k: clean_results[k]["best_val_mse"])
    print(f"\n[Q3.a Selection] Best Clean Autoencoder by Validation MSE: AE_{best_clean_b} (Val MSE: {clean_results[best_clean_b]['best_val_mse']:.5f})")
    
    # Part (b): Train Denoising Autoencoder (DAE) with Gaussian Noise (sigma=0.2)
    noise_sigma = 0.2
    dae_model, dae_res = train_autoencoder(128, is_denoising=True, noise_sigma=noise_sigma, epochs=10)
    
    # Classifier Evaluation Protocol
    # Load or train standard CNN classifier on clean CIFAR-10
    print("\n[Q3.b] Evaluating Classifier Robustness: Clean vs Corrupted vs Reconstructed Images...")
    train_loader, val_loader, test_loader = get_cifar10_dataloaders(batch_size=256)
    
    cnn_classifier = ConvNet(num_classes=10, channels=[32, 64, 128], fc_dim=128).to(device)
    # Check if Q2 clean CNN checkpoint exists, else train quickly
    cnn_ckpt = os.path.join(CHECKPOINTS_DIR, "clean_cnn.pt")
    if os.path.exists(cnn_ckpt):
        cnn_classifier.load_state_dict(torch.load(cnn_ckpt, map_location=device))
    else:
        print("  Training clean CNN classifier for downstream testing (15 epochs)...")
        opt = optim.AdamW(cnn_classifier.parameters(), lr=1e-3, weight_decay=1e-4)
        crit = nn.CrossEntropyLoss()
        for ep in range(15):
            for imgs, lbls, _, _ in train_loader:
                imgs, lbls = imgs.to(device), lbls.to(device)
                opt.zero_grad()
                crit(cnn_classifier(imgs), lbls).backward()
                opt.step()
        torch.save(cnn_classifier.state_dict(), cnn_ckpt)
        
    cnn_classifier.eval()
    
    # Evaluate Classifier on:
    # 1. Clean Test Images
    # 2. Corrupted Test Images (Gaussian noise sigma=0.2)
    # 3. Clean AE-128 Reconstructions
    # 4. Denoising DAE-128 Reconstructions
    c_mean = torch.tensor(CIFAR_MEAN, device=device)
    c_std = torch.tensor(CIFAR_STD, device=device)
    
    def eval_classifier_pipeline(mode="clean"):
        total_correct, total_samples = 0, 0
        with torch.no_grad():
            for _, lbls, raw_imgs, _ in test_loader:
                raw_imgs, lbls = raw_imgs.to(device), lbls.to(device)
                if mode == "clean":
                    inp = (raw_imgs - c_mean) / c_std
                elif mode == "corrupted":
                    noisy_raw = torch.clamp(raw_imgs + torch.randn_like(raw_imgs) * noise_sigma, 0.0, 1.0)
                    inp = (noisy_raw - c_mean) / c_std
                elif mode == "recon_clean_ae":
                    noisy_raw = torch.clamp(raw_imgs + torch.randn_like(raw_imgs) * noise_sigma, 0.0, 1.0)
                    recon_raw = clean_models[128](noisy_raw)
                    inp = (recon_raw - c_mean) / c_std
                elif mode == "recon_dae":
                    noisy_raw = torch.clamp(raw_imgs + torch.randn_like(raw_imgs) * noise_sigma, 0.0, 1.0)
                    recon_raw = dae_model(noisy_raw)
                    inp = (recon_raw - c_mean) / c_std
                    
                logits = cnn_classifier(inp)
                preds = logits.argmax(dim=1)
                total_correct += (preds == lbls).sum().item()
                total_samples += len(lbls)
        return float(100.0 * total_correct / total_samples)

    acc_clean = eval_classifier_pipeline("clean")
    acc_corrupted = eval_classifier_pipeline("corrupted")
    acc_recon_clean_ae = eval_classifier_pipeline("recon_clean_ae")
    acc_recon_dae = eval_classifier_pipeline("recon_dae")
    
    print(f"  Downstream Classification Results on Test Set:")
    print(f"    1. Clean Test Images:                 {acc_clean:.2f}%")
    print(f"    2. Corrupted (Noise sigma={noise_sigma}):        {acc_corrupted:.2f}%")
    print(f"    3. Reconstructions (Clean AE-128):     {acc_recon_clean_ae:.2f}%")
    print(f"    4. Reconstructions (Denoising DAE-128): {acc_recon_dae:.2f}%")
    
    # Part (c): Latent Space Class Information vs Reconstruction Quality
    print("\n[Q3.c] Probing Latent Representations for Class Information...")
    probe_results = {}
    
    all_models = {
        "AE_32": clean_models[32],
        "AE_128": clean_models[128],
        "AE_512": clean_models[512],
        "DAE_128": dae_model
    }
    
    for name, m in all_models.items():
        print(f"  Extracting embeddings for {name}...")
        tr_z, tr_y = extract_features(m, train_loader)
        va_z, va_y = extract_features(m, val_loader)
        te_z, te_y = extract_features(m, test_loader)
        
        te_acc, va_acc, best_c = evaluate_linear_probe(tr_z, tr_y, va_z, va_y, te_z, te_y)
        mse = dae_res["test_mse"] if name == "DAE_128" else clean_results[int(name.split('_')[1])]["test_mse"]
        
        print(f"    {name} | Latent Dim: {tr_z.shape[1]} | Test Probe Acc: {te_acc:.2f}% | Test MSE: {mse:.5f}")
        probe_results[name] = {
            "latent_dim": tr_z.shape[1],
            "probe_test_acc": te_acc,
            "probe_val_acc": va_acc,
            "test_mse": mse,
            "best_c": best_c
        }
        
    # Save visualizations
    # 1. Sample reconstructions (Clean, Corrupted, Clean AE Recon, DAE Recon)
    print("\n[Q3] Generating sample reconstruction figure...")
    sample_loader = get_cifar10_dataloaders(batch_size=8)[2] # test loader
    _, _, sample_raw, _ = next(iter(sample_loader))
    sample_raw = sample_raw.to(device)
    sample_noisy = torch.clamp(sample_raw + torch.randn_like(sample_raw) * noise_sigma, 0.0, 1.0)
    
    clean_models[128].eval()
    dae_model.eval()
    with torch.no_grad():
        recon_clean_ae = clean_models[128](sample_noisy).cpu().permute(0, 2, 3, 1).numpy()
        recon_dae = dae_model(sample_noisy).cpu().permute(0, 2, 3, 1).numpy()
        
    orig_imgs = sample_raw.cpu().permute(0, 2, 3, 1).numpy()
    noisy_imgs = sample_noisy.cpu().permute(0, 2, 3, 1).numpy()
    
    fig, axes = plt.subplots(4, 8, figsize=(14, 7))
    rows = [
        ("Original Clean", orig_imgs),
        (f"Corrupted (Noise $\\sigma$={noise_sigma})", noisy_imgs),
        ("Clean AE-128 Recon", recon_clean_ae),
        ("Denoising AE-128 Recon", recon_dae)
    ]
    for r_idx, (title, img_batch) in enumerate(rows):
        axes[r_idx, 0].set_ylabel(title, fontsize=10, fontweight='bold')
        for c_idx in range(8):
            axes[r_idx, c_idx].imshow(np.clip(img_batch[c_idx], 0.0, 1.0))
            axes[r_idx, c_idx].set_xticks([])
            axes[r_idx, c_idx].set_yticks([])
            
    plt.suptitle("CIFAR-10 Denoising Autoencoder Visual Reconstructions", fontsize=14, fontweight='bold')
    plt.tight_layout()
    recon_fig_path = os.path.join(FIGURES_DIR, "q3_denoising_visual_reconstructions.png")
    plt.savefig(recon_fig_path, dpi=300)
    plt.close()
    
    # 2. Latent vs Reconstruction Agreement Plot
    fig, ax1 = plt.subplots(figsize=(8, 5))
    names = ["AE_32", "AE_128", "AE_512", "DAE_128"]
    mses = [probe_results[n]["test_mse"] for n in names]
    accs = [probe_results[n]["probe_test_acc"] for n in names]
    
    color = '#e74c3c'
    ax1.set_xlabel('Autoencoder Model', fontsize=11)
    ax1.set_ylabel('Test Reconstruction MSE (Lower is Better)', color=color, fontsize=11)
    ax1.bar(np.arange(len(names)) - 0.2, mses, width=0.4, color=color, alpha=0.8, label="Test MSE")
    ax1.tick_params(axis='y', labelcolor=color)
    ax1.set_xticks(range(len(names)))
    ax1.set_xticklabels(names, fontsize=10)
    
    ax2 = ax1.twinx()
    color = '#2980b9'
    ax2.set_ylabel('Linear Probe Test Accuracy (%) (Higher is Better)', color=color, fontsize=11)
    ax2.bar(np.arange(len(names)) + 0.2, accs, width=0.4, color=color, alpha=0.8, label="Probe Acc (%)")
    ax2.tick_params(axis='y', labelcolor=color)
    ax2.set_ylim(0, 70)
    
    plt.title("Q3(c): Reconstruction Quality vs. Latent Class Information", fontsize=12, fontweight='bold')
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    probe_fig_path = os.path.join(FIGURES_DIR, "q3_reconstruction_vs_class_info.png")
    plt.savefig(probe_fig_path, dpi=300)
    plt.close()
    
    # Save complete Q3 results
    q3_final_data = {
        "clean_autoencoders": clean_results,
        "selected_clean_model": {
            "latent_dim": best_clean_b,
            "test_mse": clean_results[best_clean_b]["test_mse"],
            "val_mse": clean_results[best_clean_b]["best_val_mse"]
        },
        "denoising_autoencoder": dae_res,
        "downstream_classification": {
            "clean_images": acc_clean,
            "corrupted_images": acc_corrupted,
            "recon_clean_ae": acc_recon_clean_ae,
            "recon_dae": acc_recon_dae
        },
        "latent_probes": probe_results
    }
    out_file = os.path.join(RESULTS_DIR, "q3_results.json")
    with open(out_file, "w") as f:
        json.dump(q3_final_data, f, indent=2)
    print(f"\n[Q3] All Q3 experiments completed and saved to {out_file}!")
    return q3_final_data

if __name__ == "__main__":
    run_q3()
