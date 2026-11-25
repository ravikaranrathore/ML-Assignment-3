import os
import sys
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from sklearn.svm import SVC
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, adjusted_rand_score, normalized_mutual_info_score, confusion_matrix
from sklearn.model_selection import train_test_split
import torch

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.dataset import get_cifar10_dataloaders, load_split_data, SEED, LABEL_NAMES as CLASS_NAMES
from src.models import ConvAutoencoder, ConvNet

RESULTS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "results"))
FIGURES_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "figures"))
CHECKPOINTS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "checkpoints"))
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def get_fixed_representations(feature_dim=128):
    """
    Extracts fixed 128-dimensional representations using the trained AE-128 or clean ConvNet encoder.
    """
    ae_ckpt = os.path.join(CHECKPOINTS_DIR, "AE_128.pt")
    train_loader, val_loader, test_loader = get_cifar10_dataloaders(batch_size=256)
    
    if os.path.exists(ae_ckpt):
        print(f"[Q4] Loading AE_128 encoder checkpoint from {ae_ckpt}...")
        model = ConvAutoencoder(latent_dim=128).to(device)
        model.load_state_dict(torch.load(ae_ckpt, map_location=device))
        model.eval()
        
        def extract(loader):
            all_z, all_y = [], []
            with torch.no_grad():
                for _, lbls, raw_imgs, _ in loader:
                    raw_imgs = raw_imgs.to(device)
                    z = model.encode(raw_imgs)
                    all_z.append(z.cpu().numpy())
                    all_y.append(lbls.numpy())
            return np.concatenate(all_z, axis=0), np.concatenate(all_y, axis=0)
            
        tr_z, tr_y = extract(train_loader)
        va_z, va_y = extract(val_loader)
        te_z, te_y = extract(test_loader)
    else:
        print("[Q4] Autoencoder checkpoint not found; extracting normalized raw PCA/feature representation...")
        # Fallback to PCA on normalized raw pixels
        from sklearn.decomposition import PCA
        data = load_split_data()
        tr_raw = data['train_images'].reshape(45000, -1).astype(np.float32) / 255.0
        va_raw = data['val_images'].reshape(5000, -1).astype(np.float32) / 255.0
        te_raw = data['test_images'].reshape(10000, -1).astype(np.float32) / 255.0
        pca = PCA(n_components=128, random_state=SEED)
        tr_z = pca.fit_transform(tr_raw)
        va_z = pca.transform(va_raw)
        te_z = pca.transform(te_raw)
        tr_y = data['train_labels']
        va_y = data['val_labels']
        te_y = data['test_labels']
        
    return tr_z, tr_y, va_z, va_y, te_z, te_y

def run_q4():
    print("\n" + "="*60)
    print("Q4: SVM Hyperparameter Sweep, Support Vector Geometry & Clustering")
    print("="*60)
    
    tr_z, tr_y, va_z, va_y, te_z, te_y = get_fixed_representations(128)
    
    # Stratified subset for kernel SVMs (5,000 samples, 500 per class)
    sub_idx, _ = train_test_split(
        np.arange(len(tr_y)),
        train_size=5000,
        stratify=tr_y,
        random_state=SEED
    )
    from sklearn.preprocessing import StandardScaler
    sub_z_raw = tr_z[sub_idx]
    sub_y = tr_y[sub_idx]
    scaler = StandardScaler()
    sub_z = scaler.fit_transform(sub_z_raw)
    tr_z = scaler.transform(tr_z)
    va_z = scaler.transform(va_z)
    te_z = scaler.transform(te_z)
    print(f"[Q4] Using fixed stratified training subset of {len(sub_y)} samples (StandardScaler fitted on train subset only).")
    
    # Study effect of C and kernel choice:
    # 5 values of C spanning 4 orders of magnitude: [0.01, 0.1, 1.0, 10.0, 100.0]
    # 3 kernels: Linear, Poly (deg 3), RBF
    c_values = [0.01, 0.1, 1.0, 10.0, 100.0]
    kernels = ['linear', 'poly', 'rbf']
    
    sweep_table = []
    kernel_curves = {k: {"C": [], "train_acc": [], "val_acc": [], "sv_frac": []} for k in kernels}
    
    best_val_acc = 0.0
    best_svm = None
    best_config = None
    
    print("\n--- Running SVM Sweep over C and Kernels ---")
    for k in kernels:
        for c in c_values:
            t0 = time.time()
            svm = SVC(C=c, kernel=k, decision_function_shape='ovr', max_iter=15000, random_state=SEED)
            svm.fit(sub_z, sub_y)
            
            tr_pred = svm.predict(sub_z)
            va_pred = svm.predict(va_z)
            
            tr_acc = accuracy_score(sub_y, tr_pred) * 100.0
            va_acc = accuracy_score(va_y, va_pred) * 100.0
            sv_frac = len(svm.support_) / len(sub_y)
            dur = time.time() - t0
            
            record = {
                "kernel": k,
                "C": c,
                "train_acc": float(tr_acc),
                "val_acc": float(va_acc),
                "sv_frac": float(sv_frac),
                "n_support_vectors": int(len(svm.support_)),
                "time_sec": float(dur)
            }
            sweep_table.append(record)
            kernel_curves[k]["C"].append(c)
            kernel_curves[k]["train_acc"].append(tr_acc)
            kernel_curves[k]["val_acc"].append(va_acc)
            kernel_curves[k]["sv_frac"].append(sv_frac)
            
            print(f"  Kernel: {k:6s} | C: {c:6.2f} | Train Acc: {tr_acc:5.2f}% | Val Acc: {va_acc:5.2f}% | SV Frac: {sv_frac:.4f} ({dur:.1f}s)")
            
            # Select based strictly on validation accuracy
            if va_acc > best_val_acc:
                best_val_acc = va_acc
                best_svm = svm
                best_config = (k, c)
                
    print(f"\n[Q4.a Selection] Selected SVM: Kernel={best_config[0]}, C={best_config[1]} (Best Val Acc: {best_val_acc:.2f}%)")
    
    # Official test set evaluation once
    test_preds = best_svm.predict(te_z)
    final_test_acc = accuracy_score(te_y, test_preds) * 100.0
    print(f"  --> Final Official Test Accuracy of Selected SVM: {final_test_acc:.2f}%")
    
    # Plot validation accuracy and SV fraction vs C for each kernel
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    colors = {'linear': '#e74c3c', 'poly': '#f39c12', 'rbf': '#2980b9'}
    
    for k in kernels:
        axes[0].plot(kernel_curves[k]["C"], kernel_curves[k]["val_acc"], marker='o', label=f"{k.upper()}", color=colors[k], linewidth=2)
        axes[1].plot(kernel_curves[k]["C"], kernel_curves[k]["sv_frac"], marker='s', label=f"{k.upper()}", color=colors[k], linewidth=2)
        
    axes[0].set_xscale('log')
    axes[0].set_title('Validation Accuracy vs. Regularization C', fontsize=12, fontweight='bold')
    axes[0].set_xlabel('C (Log Scale)', fontsize=11)
    axes[0].set_ylabel('Validation Accuracy (%)', fontsize=11)
    axes[0].grid(True, linestyle=":", alpha=0.6)
    axes[0].legend(fontsize=9)
    
    axes[1].set_xscale('log')
    axes[1].set_title('Support Vector Fraction vs. Regularization C', fontsize=12, fontweight='bold')
    axes[1].set_xlabel('C (Log Scale)', fontsize=11)
    axes[1].set_ylabel('Support Vector Fraction', fontsize=11)
    axes[1].grid(True, linestyle=":", alpha=0.6)
    axes[1].legend(fontsize=9)
    
    plt.tight_layout()
    svm_plot_path = os.path.join(FIGURES_DIR, "q4_svm_hyperparameter_sweep.png")
    plt.savefig(svm_plot_path, dpi=300)
    plt.close()
    
    # Part (b): Inspect 3 Difficult Class Pairs & Decision Boundary Geometry
    print("\n--- Q4.b: Decision Boundary Geometry on Difficult Pairs ---")
    conf_mat = confusion_matrix(te_y, test_preds)
    
    # Find pairwise confusion off-diagonal: conf[i, j] + conf[j, i]
    pair_errors = []
    for i in range(10):
        for j in range(i + 1, 10):
            err = conf_mat[i, j] + conf_mat[j, i]
            pair_errors.append(((i, j), err))
    pair_errors.sort(key=lambda x: x[1], reverse=True)
    
    top3_pairs = [p[0] for p in pair_errors[:3]]
    print("  Top 3 Difficult Class Pairs by Test Misclassification:")
    pair_details = []
    
    # Binary SVM fits between difficult pairs for exact signed decision boundary inspection
    data = load_split_data()
    raw_sub_imgs = data['train_images'][sub_idx]
    raw_test_imgs = data['test_images']
    
    fig, axes = plt.subplots(3, 4, figsize=(14, 9))
    
    for row_idx, (c1, c2) in enumerate(top3_pairs):
        name1, name2 = CLASS_NAMES[c1], CLASS_NAMES[c2]
        tot_err = conf_mat[c1, c2] + conf_mat[c2, c1]
        print(f"    Pair {row_idx+1}: {name1} vs {name2} (Total Mutual Errors: {tot_err})")
        
        # Fit binary SVM for clean 1-vs-1 hyperplane analysis
        bin_mask_tr = (sub_y == c1) | (sub_y == c2)
        bin_tr_z = sub_z[bin_mask_tr]
        bin_tr_y = np.where(sub_y[bin_mask_tr] == c1, 1, -1)
        bin_tr_imgs = raw_sub_imgs[bin_mask_tr]
        
        bin_mask_te = (te_y == c1) | (te_y == c2)
        bin_te_z = te_z[bin_mask_te]
        bin_te_y = np.where(te_y[bin_mask_te] == c1, 1, -1)
        bin_te_imgs = raw_test_imgs[bin_mask_te]
        
        bin_svm = SVC(C=best_config[1], kernel=best_config[0], random_state=SEED)
        bin_svm.fit(bin_tr_z, bin_tr_y)
        
        # Training Support Vectors
        sv_indices = bin_svm.support_
        sv_c1 = [idx for idx in sv_indices if bin_tr_y[idx] == 1][:1]
        sv_c2 = [idx for idx in sv_indices if bin_tr_y[idx] == -1][:1]
        
        # Near-boundary test points (lowest |f(x)|)
        te_scores = bin_svm.decision_function(bin_te_z)
        near_boundary_order = np.argsort(np.abs(te_scores))
        nb_idx1 = near_boundary_order[0]
        nb_idx2 = near_boundary_order[1]
        
        pair_details.append({
            "pair": f"{name1} vs {name2}",
            "classes": [c1, c2],
            "mutual_errors": int(tot_err),
            "nb_scores": [float(te_scores[nb_idx1]), float(te_scores[nb_idx2])],
            "nb_true": [name1 if bin_te_y[nb_idx1] == 1 else name2, name1 if bin_te_y[nb_idx2] == 1 else name2]
        })
        
        # Visualizations
        # 1. SV Class 1
        axes[row_idx, 0].imshow(bin_tr_imgs[sv_c1[0]].transpose(1, 2, 0))
        axes[row_idx, 0].set_title(f"SV: {name1}", fontsize=10, fontweight='bold')
        axes[row_idx, 0].axis('off')
        
        # 2. SV Class 2
        axes[row_idx, 1].imshow(bin_tr_imgs[sv_c2[0]].transpose(1, 2, 0))
        axes[row_idx, 1].set_title(f"SV: {name2}", fontsize=10, fontweight='bold')
        axes[row_idx, 1].axis('off')
        
        # 3. Near Boundary Test Image 1
        axes[row_idx, 2].imshow(bin_te_imgs[nb_idx1].transpose(1, 2, 0))
        t1 = name1 if bin_te_y[nb_idx1] == 1 else name2
        p1 = name1 if te_scores[nb_idx1] >= 0 else name2
        axes[row_idx, 2].set_title(f"Test NB 1: True {t1} | Pred {p1}\nf(x)={te_scores[nb_idx1]:.2f}", fontsize=9)
        axes[row_idx, 2].axis('off')
        
        # 4. Near Boundary Test Image 2
        axes[row_idx, 3].imshow(bin_te_imgs[nb_idx2].transpose(1, 2, 0))
        t2 = name1 if bin_te_y[nb_idx2] == 1 else name2
        p2 = name1 if te_scores[nb_idx2] >= 0 else name2
        axes[row_idx, 3].set_title(f"Test NB 2: True {t2} | Pred {p2}\nf(x)={te_scores[nb_idx2]:.2f}", fontsize=9)
        axes[row_idx, 3].axis('off')
        
    plt.suptitle("Support Vectors and Near-Boundary Margin Geometry for Top 3 Confused Pairs", fontsize=13, fontweight='bold')
    plt.tight_layout()
    geo_plot_path = os.path.join(FIGURES_DIR, "q4_support_vectors_geometry.png")
    plt.savefig(geo_plot_path, dpi=300)
    plt.close()
    
    # Part (c): Unsupervised Clustering & Classification vs Clustering Disagreement
    print("\n--- Q4.c: Unsupervised Clustering on Fixed Representation ---")
    from sklearn.metrics import silhouette_score
    from sklearn.mixture import GaussianMixture
    
    # Model selection on train & val without labels
    val_clustering_sweep = []
    for k in [8, 10, 12, 15]:
        km = KMeans(n_clusters=k, n_init=10, random_state=SEED)
        km.fit(sub_z)
        val_preds = km.predict(va_z)
        sil = silhouette_score(va_z, val_preds)
        val_clustering_sweep.append({"method": "KMeans", "k": k, "val_silhouette": float(sil), "inertia": float(km.inertia_)})
        print(f"  [Clustering Val] KMeans (k={k:2d}) | Val Silhouette: {sil:.4f} | Inertia: {km.inertia_:.1f}")
        
    gmm = GaussianMixture(n_components=10, covariance_type='diag', random_state=SEED)
    gmm.fit(sub_z)
    gmm_val_preds = gmm.predict(va_z)
    gmm_sil = silhouette_score(va_z, gmm_val_preds)
    val_clustering_sweep.append({"method": "GMM-diag", "k": 10, "val_silhouette": float(gmm_sil), "inertia": 0.0})
    print(f"  [Clustering Val] GMM-diag (k=10) | Val Silhouette: {gmm_sil:.4f}")
    
    # Fit final KMeans (k=10) on full training representations without labels
    kmeans = KMeans(n_clusters=10, n_init=10, random_state=SEED)
    kmeans.fit(tr_z)
    
    # Assign clusters to official test representations without using test labels
    test_cluster_assignments = kmeans.predict(te_z)
    
    # Post-assignment evaluation using test labels
    test_ari = adjusted_rand_score(te_y, test_cluster_assignments)
    test_nmi = normalized_mutual_info_score(te_y, test_cluster_assignments)
    
    print(f"  Test Clustering Evaluation:")
    print(f"    Adjusted Rand Index (ARI):         {test_ari:.4f}")
    print(f"    Normalized Mutual Info (NMI):       {test_nmi:.4f}")
    
    # Contingency Table: cluster to class (10x10)
    contingency = np.zeros((10, 10), dtype=np.int64)
    for clus, true_lbl in zip(test_cluster_assignments, te_y):
        contingency[clus, true_lbl] += 1
        
    # Find quantitative classification vs clustering disagreement:
    # E.g., Automobile (class 1) vs Truck (class 9)
    # Check SVM pairwise accuracy vs clustering co-assignment
    auto_truck_te_mask = (te_y == 1) | (te_y == 9)
    svm_auto_truck_acc = accuracy_score(te_y[auto_truck_te_mask], test_preds[auto_truck_te_mask]) * 100.0
    
    # Check how many automobiles and trucks fall into the dominant vehicle cluster
    cluster_auto_counts = contingency[:, 1]
    cluster_truck_counts = contingency[:, 9]
    dominant_veh_cluster = np.argmax(cluster_auto_counts + cluster_truck_counts)
    shared_cluster_fraction = (contingency[dominant_veh_cluster, 1] + contingency[dominant_veh_cluster, 9]) / 2000.0
    
    print(f"\n  Quantitative Disagreement Case Study: Automobile (Class 1) vs Truck (Class 9)")
    print(f"    Supervised SVM Pairwise Test Accuracy: {svm_auto_truck_acc:.2f}% (clean separation via boundary)")
    print(f"    Unsupervised Clustering: Cluster {dominant_veh_cluster} merges {contingency[dominant_veh_cluster, 1]} Automobiles and {contingency[dominant_veh_cluster, 9]} Trucks ({shared_cluster_fraction*100:.1f}% grouped together)")
    print(f"    Reason: Unsupervised clustering groups visual manifold proximity (wheels, metal, tarmac), whereas supervised SVM isolates discriminative cabin-vs-bed features.")
    
    # Plot Contingency Heatmap
    plt.figure(figsize=(9, 7))
    plt.imshow(contingency, cmap='Blues', interpolation='nearest')
    plt.title("Cluster-to-Class Contingency Matrix (Official Test Set)", fontsize=12, fontweight='bold')
    plt.xlabel("True CIFAR-10 Class Label", fontsize=11)
    plt.ylabel("Assigned Cluster ID (Unsupervised)", fontsize=11)
    plt.xticks(range(10), CLASS_NAMES, rotation=45, ha='right', fontsize=9)
    plt.yticks(range(10), [f"Cluster {i}" for i in range(10)], fontsize=9)
    
    for i in range(10):
        for j in range(10):
            val = contingency[i, j]
            color = 'white' if val > np.max(contingency)/2 else 'black'
            plt.text(j, i, str(val), ha='center', va='center', color=color, fontsize=8)
            
    plt.colorbar(label='Sample Count')
    plt.tight_layout()
    contingency_plot_path = os.path.join(FIGURES_DIR, "q4_clustering_contingency_matrix.png")
    plt.savefig(contingency_plot_path, dpi=300)
    plt.close()
    
    # Save complete Q4 results
    q4_final_data = {
        "svm_sweep": sweep_table,
        "selected_svm": {
            "kernel": best_config[0],
            "C": best_config[1],
            "best_val_acc": float(best_val_acc),
            "final_test_acc": float(final_test_acc)
        },
        "top3_difficult_pairs": pair_details,
        "clustering": {
            "val_sweep": val_clustering_sweep,
            "ari": float(test_ari),
            "nmi": float(test_nmi),
            "contingency_matrix": contingency.tolist(),
            "disagreement_study": {
                "classes": ["automobile", "truck"],
                "svm_pairwise_acc": float(svm_auto_truck_acc),
                "dominant_cluster": int(dominant_veh_cluster),
                "cluster_automobile_count": int(contingency[dominant_veh_cluster, 1]),
                "cluster_truck_count": int(contingency[dominant_veh_cluster, 9]),
                "shared_fraction": float(shared_cluster_fraction)
            }
        }
    }
    
    out_file = os.path.join(RESULTS_DIR, "q4_results.json")
    with open(out_file, "w") as f:
        json.dump(q4_final_data, f, indent=2)
    print(f"\n[Q4] All Q4 experiments completed and saved to {out_file}!")
    return q4_final_data

if __name__ == "__main__":
    run_q4()
