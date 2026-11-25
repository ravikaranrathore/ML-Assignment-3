# Machine Learning Assignment 3: MLPs, CNNs, Autoencoders, SVMs, and Clustering on CIFAR-10

**Author:** Ravikaran Singh  
**Roll Number:** `M26CSE012`  
**Deterministic Split Seed:** `26012` (all numeric characters of complete roll number in order)  
**Dataset:** CIFAR-10 (45,000 stratified train / 5,000 stratified validation / 10,000 official test)

---

## Repository Structure

```text
├── README.md                      # Documentation & exact reproduction guide
├── requirements.txt               # Pip dependencies
├── environment.yml                # Conda environment definition
├── reproduce.py                   # Master end-to-end reproduction script
├── data/
│   └── split_indices_26012.npz    # Saved deterministic stratified split indices (seed=26012)
├── src/
│   ├── fast_download.py           # Parallel CIFAR-10 downloader
│   ├── dataset.py                 # Dataset preparation, normalization, permutation & occlusion
│   ├── models.py                  # StandardMLP, LocallyConnectedNet, ConvNet, ConvAutoencoder
│   ├── q1_experiments.py          # Q1: MLP failure modes & memorization trajectory
│   ├── q2_experiments.py          # Q2: CNN vs MLP (clean, permuted, occluded) & calibration
│   ├── q3_experiments.py          # Q3: Autoencoders (32/128/512), DAE, & linear probes
│   └── q4_experiments.py          # Q4 (Bonus): SVM C/kernel sweep, SV geometry, & K-Means
├── results/
│   ├── q1_results.json            # Full Q1 metrics & trajectories
│   ├── q2_results.json            # Full Q2 metrics, ECE, confidence, entropy
│   ├── q3_results.json            # Full Q3 reconstruction MSE, denoising, & probe metrics
│   └── q4_results.json            # Full Q4 SVM sweep, top-3 pairs, ARI/NMI, contingency matrix
├── figures/                       # Publication-ready 300 DPI figures
└── report/
    ├── main.tex                   # CVPR two-column LaTeX source
    ├── references.bib             # BibTeX citations
    ├── build_cvpr_pdf.py          # Standalone ReportLab CVPR two-column PDF builder
    └── Ravikaran_Singh_M26CSE012_Assignment3_CVPR_Report.pdf
```

---

## Environment Setup

### Option 1: Using Conda
```bash
conda env create -f environment.yml
conda activate cifar10_assignment
```

### Option 2: Using Pip
```bash
python -m venv venv
# Windows: venv\Scripts\activate  |  Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
```

---

## Exact Reproduction Commands

All experiments are deterministic (`seed = 26012`) and use only the 45,000/5,000 stratified split for training and validation selection, evaluating once on the official 10,000 test set.

1. **Prepare Dataset & Stratified Split (`seed=26012`):**
   ```bash
   python -u src/dataset.py
   ```
2. **Run Q1 (MLP Failure Modes & Memorization Dynamics):**
   ```bash
   python -u src/q1_experiments.py
   ```
3. **Run Q2 (CNN vs MLP: Clean, Permuted, Occluded & Confidence Analysis):**
   ```bash
   python -u src/q2_experiments.py
   ```
4. **Run Q3 (Convolutional Autoencoders, Denoising & Latent Probing):**
   ```bash
   python -u src/q3_experiments.py
   ```
5. **Run Q4 Bonus (SVM Sweep, Support Vector Geometry & Unsupervised Clustering):**
   ```bash
   python -u src/q4_experiments.py
   ```
6. **Or run the complete pipeline end-to-end:**
   ```bash
   python -u reproduce.py
   ```
7. **Rebuild the CVPR Two-Column PDF Report:**
   ```bash
   python -u report/build_cvpr_pdf.py
   ```
