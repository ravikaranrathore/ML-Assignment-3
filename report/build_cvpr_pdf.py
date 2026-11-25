import os
import json
from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.platypus import (
    BaseDocTemplate, PageTemplate, Frame, Paragraph, Spacer, Table, TableStyle,
    Image, NextPageTemplate, FrameBreak, PageBreak
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
FIGURES_DIR = os.path.join(ROOT, "figures")
RESULTS_DIR = os.path.join(ROOT, "results")
OUT_PDF = os.path.join(ROOT, "report", "Ravikaran_Singh_M26CSE012_Assignment3_CVPR_Report.pdf")

COMMIT_HASH = "7f33848004e1af4f676a81e84ae0b3ea8a2e4e74"
REPO_URL = "https://github.com/ravikaranrathore/ML-Assignment-3"

def add_page_number(canvas, doc):
    canvas.saveState()
    canvas.setFont("Times-Roman", 9)
    canvas.drawCentredString(letter[0] / 2.0, 0.42 * inch, f"{doc.page}")
    canvas.restoreState()

def build_pdf():
    with open(os.path.join(RESULTS_DIR, "q4_results.json")) as f:
        q4_data = json.load(f)

    doc = BaseDocTemplate(
        OUT_PDF,
        pagesize=letter,
        leftMargin=0.65 * inch,
        rightMargin=0.65 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.65 * inch,
    )

    page_w, page_h = letter
    margin_x = 0.65 * inch
    margin_y = 0.65 * inch
    gutter = 0.24 * inch
    usable_w = page_w - 2 * margin_x
    col_w = (usable_w - gutter) / 2.0
    usable_h = page_h - 2 * margin_y

    # Page 1: Top banner frame for title/author + 2 columns below
    banner_h = 1.48 * inch
    cols_p1_h = usable_h - banner_h - 0.08 * inch

    p1_frames = [
        Frame(margin_x, margin_y + cols_p1_h + 0.08 * inch, usable_w, banner_h, id="p1_banner", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0),
        Frame(margin_x, margin_y, col_w, cols_p1_h, id="p1_col1", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0),
        Frame(margin_x + col_w + gutter, margin_y, col_w, cols_p1_h, id="p1_col2", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0),
    ]

    p2_frames = [
        Frame(margin_x, margin_y, col_w, usable_h, id="p2_col1", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0),
        Frame(margin_x + col_w + gutter, margin_y, col_w, usable_h, id="p2_col2", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0),
    ]

    doc.addPageTemplates([
        PageTemplate(id="FirstPage", frames=p1_frames, onPage=add_page_number),
        PageTemplate(id="TwoCol", frames=p2_frames, onPage=add_page_number),
    ])

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "CVPRTitle", fontName="Times-Bold", fontSize=14.5, leading=17.5,
        alignment=TA_CENTER, spaceAfter=6
    )
    author_style = ParagraphStyle(
        "CVPRAuthor", fontName="Times-Roman", fontSize=9.5, leading=12.5,
        alignment=TA_CENTER, spaceAfter=4
    )
    abs_head_style = ParagraphStyle(
        "AbsHead", fontName="Times-Bold", fontSize=10.5, leading=13,
        alignment=TA_CENTER, spaceBefore=2, spaceAfter=4
    )
    sec_style = ParagraphStyle(
        "SecHead", fontName="Times-Bold", fontSize=11, leading=13.5,
        alignment=TA_LEFT, spaceBefore=8, spaceAfter=4
    )
    subsec_style = ParagraphStyle(
        "SubSecHead", fontName="Times-Bold", fontSize=9.8, leading=12,
        alignment=TA_LEFT, spaceBefore=6, spaceAfter=3
    )
    body_style = ParagraphStyle(
        "CVPRBody", fontName="Times-Roman", fontSize=9.2, leading=11.4,
        alignment=TA_JUSTIFY, spaceAfter=4
    )
    abs_style = ParagraphStyle(
        "CVPRAbs", fontName="Times-Italic", fontSize=8.8, leading=10.8,
        alignment=TA_JUSTIFY, spaceAfter=6
    )
    cap_style = ParagraphStyle(
        "CVPRCap", fontName="Times-Roman", fontSize=8.0, leading=9.8,
        alignment=TA_JUSTIFY, spaceBefore=2, spaceAfter=6
    )
    ref_style = ParagraphStyle(
        "CVPRRef", fontName="Times-Roman", fontSize=8.0, leading=9.8,
        alignment=TA_LEFT, leftIndent=12, firstLineIndent=-12, spaceAfter=2
    )

    def make_table(data, col_widths, highlight_rows=None):
        t = Table(data, colWidths=col_widths)
        ts = [
            ("FONTNAME", (0, 0), (-1, 0), "Times-Bold"),
            ("FONTNAME", (0, 1), (-1, -1), "Times-Roman"),
            ("FONTSIZE", (0, 0), (-1, -1), 7.6),
            ("LEADING", (0, 0), (-1, -1), 9.2),
            ("LINEABOVE", (0, 0), (-1, 0), 1.0, colors.black),
            ("LINEBELOW", (0, 0), (-1, 0), 0.7, colors.black),
            ("LINEBELOW", (0, -1), (-1, -1), 1.0, colors.black),
            ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
            ("ALIGN", (0, 0), (0, -1), "LEFT"),
            ("TOPPADDING", (0, 0), (-1, -1), 2.5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
            ("LEFTPADDING", (0, 0), (-1, -1), 3),
            ("RIGHTPADDING", (0, 0), (-1, -1), 3),
        ]
        if highlight_rows:
            for r in highlight_rows:
                ts.append(("FONTNAME", (0, r), (-1, r), "Times-Bold"))
                ts.append(("BACKGROUND", (0, r), (-1, r), colors.HexColor("#eef5fc")))
        t.setStyle(TableStyle(ts))
        return t

    def add_fig(filename, caption, aspect=0.45):
        path = os.path.join(FIGURES_DIR, filename)
        img = Image(path, width=col_w, height=col_w * aspect)
        return [img, Paragraph(caption, cap_style)]

    story = []

    # --- Page 1 Banner ---
    story.append(Paragraph(
        "Inductive Biases, Memorization Dynamics, Autoencoders, SVM Geometry, and Clustering on CIFAR-10",
        title_style
    ))
    story.append(Paragraph(
        f"<b>Ravikaran Singh</b> &nbsp;|&nbsp; Roll Number: <font name='Courier'>M26CSE012</font><br/>"
        f"Department of Computer Science and Engineering, Indian Institute of Technology Jodhpur<br/>"
        f"<b>Repository:</b> <font name='Courier' size='8'>{REPO_URL}</font><br/>"
        f"<b>Commit Hash:</b> <font name='Courier' size='8'>{COMMIT_HASH}</font>",
        author_style
    ))
    story.append(NextPageTemplate("TwoCol"))
    story.append(FrameBreak())

    # --- Abstract ---
    story.append(Paragraph("Abstract", abs_head_style))
    story.append(Paragraph(
        "We present a controlled empirical investigation of representation learning, inductive biases, memorization, margin geometry, and unsupervised clustering on CIFAR-10. "
        "Using a deterministic stratified 45,000/5,000 train-validation split seeded by roll number <font name='Courier'>M26CSE012</font> (<font name='Courier'>seed=26012</font>), all model selections are performed strictly on validation data before single-pass evaluation on the official 10,000-image test set. "
        "First, we disentangle Multi-Layer Perceptron (MLP) failure modes by comparing a Global MLP (55.25% test accuracy) against a Locally-Connected Network without weight sharing (59.02%) and a Convolutional Neural Network (72.24%), and track a 1.71M-parameter MLP under 50% label noise to show that generalizable structure is learned (peaking at 45.18% validation accuracy at epoch 5) prior to memorization. "
        "Second, under parameter-matched optimization (~350k parameters), a CNN (77.01%) outperforms an MLP (54.24%) on clean images, collapses to 49.95% under fixed spatial pixel permutation while the MLP remains invariant (54.16%), and retains 67.30% accuracy under 16x16 center occlusion. "
        "Third, we evaluate convolutional autoencoders across bottlenecks d in {32, 128, 512}, selecting d=512 by validation MSE (0.00469), show that denoising (d=128) recovers classifier accuracy on Gaussian noise (sigma=0.2) from 12.47% to 36.03%, and demonstrate via linear probes that denoising improves semantic separability (43.55% vs. 43.16%) despite higher reconstruction MSE. "
        "Finally (Bonus), on fixed 128-d representations (N_sub=5,000), an RBF SVM (C=1.0) achieves 46.38% test accuracy; we inspect support vectors and near-boundary margins on top confused pairs, and quantify a supervised vs. unsupervised disagreement where K-Means (k=10, ARI 0.0490, NMI 0.1011) merges automobiles and trucks.",
        abs_style
    ))

    # --- Section 1 ---
    story.append(Paragraph("1. Dataset and Experimental Setup", sec_style))
    story.append(Paragraph(
        "All experiments use CIFAR-10 (32x32 RGB images, 10 classes). From the 50,000 training images, we construct one stratified split of 45,000 training images (4,500/class) and 5,000 validation images (500/class) using <font name='Courier'>seed=26012</font>, formed from the numeric digits of roll number <font name='Courier'>M26CSE012</font> in order. Split indices are saved in <font name='Courier'>data/split_indices_26012.npz</font>. No pretrained weights, external data, or test-set tuning are used. Neural models use AdamW (lr=1e-3, weight decay 1e-4), Cosine Annealing, batch size 256, and per-channel normalization.",
        body_style
    ))

    # --- Section 2: Q1 ---
    story.append(Paragraph("2. Q1: MLP Failure Modes and Memorization", sec_style))
    story.append(Paragraph("2.1 Disentangling Spatial Locality vs. Weight Sharing", subsec_style))
    story.append(Paragraph(
        "Flattening a 3x32x32 image into R^3072 discards 2D topology. To separate <i>lack of spatial locality</i> (R1) from <i>lack of translation weight sharing</i> (R2) under a comparable 20-epoch AdamW budget, we compare: "
        "(1) <b>Global MLP</b> (3072-100-100-10, 318,810 params): dense global connectivity; "
        "(2) <b>Locally-Connected Network (LCN)</b> (248,298 params): a 4x4 grid of 8x8 local patches with 48 unshared filters/location + 128-d FC layer, enforcing 2D locality (R1) without weight sharing (R2); and "
        "(3) <b>Parameter-Matched CNN</b> (90,186 params): 3-block Conv-BN-ReLU-MaxPool [16,32,64] + FC 64, enforcing both locality and weight sharing.",
        body_style
    ))
    q1_tbl = [
        ["Model", "Params", "Val (%)", "Test (%)"],
        ["Global MLP (3072-100-100-10)", "318,810", "54.16", "55.25"],
        ["Locally-Connected Net (no share)", "248,298", "59.40", "59.02"],
        ["Parameter-Matched CNN (shared)", "90,186", "73.76", "72.24"],
    ]
    story.append(make_table(q1_tbl, [col_w*0.50, col_w*0.18, col_w*0.16, col_w*0.16], highlight_rows=[3]))
    story.append(Paragraph("<b>Table 1.</b> Q1(a) Model specifications, parameter counts, and accuracies.", cap_style))
    story.extend(add_fig("q1_comparison_curves.png", "<b>Figure 1.</b> Q1(a) Train and validation loss/accuracy curves across 20 epochs.", aspect=0.42))
    story.append(Paragraph(
        "Enforcing local receptive fields alone (LCN) raises test accuracy from 55.25% to 59.02% (+3.77%) with 22% fewer parameters than the Global MLP, isolating lack of spatial locality (R1) as a direct cause of MLP underperformance. Adding translation weight sharing (CNN) yields a further +13.22% jump to 72.24% with just 90,186 parameters, preventing the severe spatial overfitting seen in LCN (93.07% train vs. 58.88% val at epoch 20).",
        body_style
    ))

    story.append(Paragraph("2.2 Memorization vs. Generalization Trajectory", subsec_style))
    story.append(Paragraph(
        "We train an overparameterized MLP (3072-512-256-10, 1,708,810 params, dropout 0.0) for 25 epochs with 50% of training labels corrupted uniformly at random, tracking clean-subset train accuracy, noisy-subset train accuracy, and clean validation accuracy across epochs (Figure 2).",
        body_style
    ))
    story.extend(add_fig("q1_memorization_dynamics.png", "<b>Figure 2.</b> Q1(b) Memorization vs. generalization trajectory under 50% random label noise.", aspect=0.60))
    story.append(Paragraph(
        "In Phase I (epochs 1-5), clean train accuracy surges from 36.26% to 51.36% and clean validation accuracy peaks at <b>45.18%</b>, while noisy train accuracy stays near chance (12.90%). In Phase II (epochs 6-25), the network memorizes random labels: noisy train accuracy climbs to 75.07% (epoch 25) while clean validation accuracy degrades monotonically to 31.60% (final test accuracy: 32.26%). Useful structure is unmistakably learned before memorization begins.",
        body_style
    ))

    # --- Section 3: Q2 ---
    story.append(Paragraph("3. Q2: CNN vs. MLP Spatial Inductive Biases", sec_style))
    story.append(Paragraph("3.1 Fair Comparison, Spatial Permutation, and Occlusion", subsec_style))
    story.append(Paragraph(
        "<b>Fairness Criterion (ex-ante):</b> Both models are matched at ~350k parameters—MLP (3072-110-110-10, 351,790 params) vs. CNN ([32,64,128] + FC 128, 357,514 params, within 1.6%)—and trained identically for 10 epochs (AdamW, lr=1e-3, cosine schedule, batch 256). "
        "On clean images, CNN achieves <b>77.01%</b> test accuracy vs. MLP <b>54.24%</b> (+22.77%), which we attribute to 2D local receptive fields and translation-equivariant weight sharing.",
        body_style
    ))
    story.append(Paragraph(
        "<b>Spatial Disturbance:</b> We apply a fixed random spatial permutation pi in S_1024 (<font name='Courier'>seed=26012</font>) identically across train, val, and test images. <i>Prior Expectation:</i> Because an MLP can absorb any fixed input permutation in its first weight matrix (W' = W P^T), MLP accuracy should remain invariant; conversely, CNN should collapse because 3x3 filters lose local adjacency. <i>Observed:</i> MLP remains invariant at <b>54.16%</b> (-0.08%), whereas CNN collapses by -27.06% to <b>49.95%</b> (below the MLP!) with severe miscalibration (ECE=0.1833).",
        body_style
    ))
    story.append(Paragraph(
        "<b>Third Condition (16x16 Center Occlusion) & Confidence:</b> To distinguish global holistic shape reliance from local peripheral texture reliance, we zero out the central 16x16 region in train, val, and test images. CNN retains <b>67.30%</b> test accuracy (-9.71%) vs. MLP <b>50.17%</b> (-4.07%). Table 2 and Figure 3 summarize accuracy, ECE, confidence, and entropy. CNN is substantially more confident on correct predictions (0.904 clean, 0.838 occluded) than errors (0.688, 0.629), though less calibrated (ECE 0.0838-0.0970) than MLP (0.0122-0.0153). Together, these three experiments show CNN dominance relies on local 2D adjacency (broken by permutation) while distributed local peripheral features confer strong occlusion robustness.",
        body_style
    ))

    q2_tbl = [
        ["Model / Condition", "Params", "Test (%)", "ECE", "Conf(C)", "Conf(E)", "Ent."],
        ["MLP Clean", "351,790", "54.24", "0.0122", "0.636", "0.455", "1.242"],
        ["CNN Clean", "357,514", "77.01", "0.0838", "0.904", "0.688", "0.406"],
        ["MLP Permuted", "351,790", "54.16", "0.0086", "0.632", "0.451", "1.251"],
        ["CNN Permuted", "357,514", "49.95", "0.1833", "0.766", "0.600", "0.882"],
        ["MLP Occluded", "351,790", "50.17", "0.0153", "0.584", "0.421", "1.380"],
        ["CNN Occluded", "357,514", "67.30", "0.0970", "0.838", "0.629", "0.643"],
    ]
    story.append(make_table(q2_tbl, [col_w*0.26, col_w*0.14, col_w*0.12, col_w*0.12, col_w*0.12, col_w*0.12, col_w*0.12], highlight_rows=[2, 6]))
    story.append(Paragraph("<b>Table 2.</b> Q2 Test accuracy, Expected Calibration Error (ECE), mean confidence on correct (C) vs. error (E) predictions, and predictive entropy.", cap_style))
    story.extend(add_fig("q2_conditions_and_confidence.png", "<b>Figure 3.</b> Q2 Test accuracies across conditions and softmax confidence distributions.", aspect=0.40))

    # --- Section 4: Q3 ---
    story.append(Paragraph("4. Q3: Autoencoders, Denoising, and Probes", sec_style))
    story.append(Paragraph("4.1 Bottleneck Capacity and Denoising Recovery", subsec_style))
    story.append(Paragraph(
        "We train three convolutional autoencoders (3-layer stride-2 encoder, linear bottleneck d in {32, 128, 512}, 3-layer ConvTranspose decoder with Sigmoid) for 10 epochs using MSE loss on [0,1] pixels (Table 3). Under validation MSE alone, <b>AE_512</b> is selected (val MSE 0.00469, test MSE <b>0.00468</b>).",
        body_style
    ))
    story.append(Paragraph(
        "For denoising, we corrupt inputs with additive Gaussian noise (sigma=0.2, clipped to [0,1]) and train <b>DAE_128</b> unsupervised (noisy inputs, clean targets, no labels). Using the fixed clean CNN from Q2 (77.01% clean test accuracy), test classification drops to <b>12.47%</b> on raw corrupted images, recovers to <b>36.13%</b> on clean AE_128 reconstructions, and reaches <b>36.03%</b> on DAE_128 reconstructions. Reconstruction recovers +23.6% signal by filtering noise (Figure 4), but does not fully restore 77.01% accuracy because MSE reconstructions smooth out high-frequency edges needed by the clean CNN.",
        body_style
    ))
    q3_tbl = [
        ["Model", "Params", "Val MSE", "Test MSE", "Probe Test (%)"],
        ["AE_32", "392,515", "0.01235", "0.01233", "34.50"],
        ["AE_128", "785,827", "0.00608", "0.00607", "43.16"],
        ["AE_512", "2,359,075", "0.00469", "0.00468", "50.77"],
        ["DAE_128 (sigma=0.2)", "785,827", "0.00746", "0.00746", "43.55"],
    ]
    story.append(make_table(q3_tbl, [col_w*0.30, col_w*0.18, col_w*0.17, col_w*0.17, col_w*0.18], highlight_rows=[3]))
    story.append(Paragraph("<b>Table 3.</b> Q3 Autoencoder parameters, validation/test MSE, and frozen linear probe test accuracy.", cap_style))
    story.extend(add_fig("q3_denoising_visual_reconstructions.png", "<b>Figure 4.</b> Q3(b) Visual reconstructions: clean, noisy (sigma=0.2), AE_128, and DAE_128.", aspect=0.50))

    story.append(Paragraph("4.2 Latent Class Information vs. Reconstruction Quality", subsec_style))
    story.append(Paragraph(
        "Freezing each encoder and training multinomial Logistic Regression probes (C tuned on validation) shows that across clean autoencoders (d=32 to 512), lower MSE agrees with higher probe accuracy (34.50% -> 43.16% -> 50.77%, Figure 5). However, <b>DAE_128</b> has worse clean-target MSE than AE_128 (0.00746 vs. 0.00607) yet achieves higher class probe accuracy (43.55% vs. 43.16%), showing denoising encourages noise-invariant semantic features over pixel-exact memorization.",
        body_style
    ))
    story.extend(add_fig("q3_reconstruction_vs_class_info.png", "<b>Figure 5.</b> Q3(c) Test reconstruction MSE vs. frozen linear probe accuracy.", aspect=0.60))

    # --- Section 5: Q4 ---
    story.append(Paragraph("5. Q4 (Bonus): SVM Geometry and Clustering", sec_style))
    story.append(Paragraph("5.1 SVM Kernel and Regularization Sweep", subsec_style))
    story.append(Paragraph(
        "We fix the frozen 128-d representation from <b>AE_128</b> (Q3) and sample a stratified training subset of N_sub=5,000 images (500/class, <font name='Courier'>seed=26012</font>), standardized via <font name='Courier'>StandardScaler</font> fitted on the training subset only. We sweep C in {0.01, 0.1, 1, 10, 100} across linear, poly (deg 3), and rbf kernels (Table 4, Figure 6). Small C=0.01 underfits (RBF: 36.58% train / 33.08% val, 100% SVs), whereas large C=10-100 overfits on nonlinear kernels (RBF C=100: 100.00% train vs. 45.18% val). Selected strictly on validation, <b>RBF (C=1.0)</b> achieves 46.00% val and <b>46.38%</b> official test accuracy.",
        body_style
    ))

    q4_tbl = [["Kernel", "C", "Train (%)", "Val (%)", "SV Frac"]]
    hl_rows = []
    for idx, r in enumerate(q4_data["svm_sweep"], start=1):
        q4_tbl.append([r["kernel"], f"{r['C']:.2f}", f"{r['train_acc']:.2f}", f"{r['val_acc']:.2f}", f"{r['sv_frac']:.4f}"])
        if r["kernel"] == "rbf" and r["C"] == 1.0:
            hl_rows.append(idx)
    story.append(make_table(q4_tbl, [col_w*0.20, col_w*0.16, col_w*0.21, col_w*0.21, col_w*0.22], highlight_rows=hl_rows))
    story.append(Paragraph("<b>Table 4.</b> Q4(a) Complete SVM training/validation accuracy and support vector fraction sweep (N_sub=5,000).", cap_style))
    story.extend(add_fig("q4_svm_hyperparameter_sweep.png", "<b>Figure 6.</b> Q4(a) Validation accuracy and support vector fraction vs. C.", aspect=0.40))

    story.append(Paragraph("5.2 Difficult Class Pairs and Support Vector Geometry", subsec_style))
    story.append(Paragraph(
        "From the test confusion matrix of RBF (C=1.0), the top 3 confused pairs are: (1) <b>cat vs. dog</b> (377 mutual errors), (2) <b>automobile vs. truck</b> (365 mutual errors), and (3) <b>bird vs. deer</b> (308 mutual errors). Figure 7 shows training support vectors and near-boundary test images with decision scores f(x) near 0 (-0.00049/+0.00123 for cat-dog; -0.00017/+0.00119 for auto-truck; -0.00001/-0.00007 for bird-deer). Because AE_128 captures low-frequency color/pose geometry, visually overlapping quadrupeds or vehicles collapse near the margin.",
        body_style
    ))
    story.extend(add_fig("q4_support_vectors_geometry.png", "<b>Figure 7.</b> Q4(b) Support vectors and near-boundary test images with signed scores f(x).", aspect=0.62))

    story.append(Paragraph("5.3 Unsupervised Clustering vs. Supervised SVM", subsec_style))
    story.append(Paragraph(
        "Comparing K-Means (k in {8,10,12,15}) and diagonal GMM (k=10) on validation representations without labels, K-Means outperforms GMM (val silhouette 0.0250 vs. -0.0389). Fitting K-Means (k=10) on the 45,000 training representations and assigning the 10,000 test representations yields <b>ARI = 0.0490</b> and <b>NMI = 0.1011</b> (Figure 8). A stark quantitative disagreement emerges for <b>automobile vs. truck</b>: the supervised RBF SVM separates them with 55.25% pairwise test accuracy, whereas unsupervised K-Means merges 136 automobiles and 322 trucks into Cluster 9 (22.9% of both classes co-assigned) due to shared metallic/road manifold proximity.",
        body_style
    ))
    story.extend(add_fig("q4_clustering_contingency_matrix.png", "<b>Figure 8.</b> Q4(c) Unsupervised K-Means (k=10) test cluster-to-class contingency matrix.", aspect=0.72))

    # --- Section 6: Reuse & Reproduction ---
    story.append(Paragraph("6. Model Reuse and Reproduction", sec_style))
    story.append(Paragraph(
        "<b>Reuse:</b> The clean CNN from Q2 (<font name='Courier'>clean_cnn.pt</font>, 77.01% test) is reused frozen in Q3(b) for denoising evaluation. The frozen encoder of <b>AE_128</b> from Q3(a) is reused in Q4 for all SVM and clustering experiments. "
        "<b>Reproduction:</b> Run <font name='Courier'>python -u reproduce.py</font> from the repository root (or run <font name='Courier'>src/dataset.py</font>, <font name='Courier'>src/q1_experiments.py</font>, <font name='Courier'>src/q2_experiments.py</font>, <font name='Courier'>src/q3_experiments.py</font>, and <font name='Courier'>src/q4_experiments.py</font> sequentially).",
        body_style
    ))

    # --- References ---
    story.append(Paragraph("References", sec_style))
    refs = [
        "[1] A. Krizhevsky and G. Hinton. Learning multiple layers of features from tiny images. <i>Tech. Report TR-2009</i>, Univ. of Toronto, 2009.",
        "[2] C. Zhang, S. Bengio, M. Hardt, B. Recht, and O. Vinyals. Understanding deep learning requires rethinking generalization. In <i>ICLR</i>, 2017.",
        "[3] D. Arpit et al. A closer look at memorization in deep networks. In <i>ICML</i>, pp. 233-242, 2017.",
        "[4] P. Vincent, H. Larochelle, Y. Bengio, and P.-A. Manzagol. Extracting and composing robust features with denoising autoencoders. In <i>ICML</i>, pp. 1096-1103, 2008.",
        "[5] C. Cortes and V. Vapnik. Support-vector networks. <i>Machine Learning</i>, 20(3):273-297, 1995.",
        "[6] C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger. On calibration of modern neural networks. In <i>ICML</i>, pp. 1321-1330, 2017."
    ]
    for r in refs:
        story.append(Paragraph(r, ref_style))

    doc.build(story)
    print(f"[PDF] Successfully built CVPR two-column report at {OUT_PDF}")

if __name__ == "__main__":
    build_pdf()
