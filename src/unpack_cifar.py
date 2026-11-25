import os
import tarfile
import pickle
import numpy as np
from PIL import Image

DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data"))
ARCHIVE_PATH = os.path.join(DATA_DIR, "cifar_pjreddie.tgz")
OUT_DIR = os.path.join(DATA_DIR, "cifar-10-batches-py")

LABEL_NAMES = [
    'airplane', 'automobile', 'bird', 'cat', 'deer',
    'dog', 'frog', 'horse', 'ship', 'truck'
]
LABEL_TO_IDX = {name: idx for idx, name in enumerate(LABEL_NAMES)}

def build_batches():
    os.makedirs(OUT_DIR, exist_ok=True)
    meta_path = os.path.join(OUT_DIR, "batches.meta")
    
    # Write batches.meta
    with open(meta_path, "wb") as f:
        pickle.dump({
            b'num_cases_per_batch': 10000,
            b'label_names': [name.encode('utf-8') for name in LABEL_NAMES],
            b'num_vis': 3072
        }, f)
        
    print(f"[Unpack] Opening {ARCHIVE_PATH}...")
    with tarfile.open(ARCHIVE_PATH, "r:*") as tar:
        # Train images
        train_members = {}
        test_members = {}
        for m in tar.getmembers():
            if not m.isfile():
                continue
            fname = os.path.basename(m.name)
            if not fname.endswith('.png'):
                continue
            idx_str, label_str = fname[:-4].split('_')
            idx = int(idx_str)
            if 'train' in m.name:
                train_members[idx] = (m, label_str)
            elif 'test' in m.name:
                test_members[idx] = (m, label_str)
                
        print(f"[Unpack] Found {len(train_members)} train images, {len(test_members)} test images.")
        
        # Build 5 train batches (10000 each)
        for batch_num in range(1, 6):
            batch_file = os.path.join(OUT_DIR, f"data_batch_{batch_num}")
            if os.path.exists(batch_file):
                print(f"[Unpack] {batch_file} already exists.")
                continue
            start_idx = (batch_num - 1) * 10000
            end_idx = batch_num * 10000
            
            data_arr = np.zeros((10000, 3072), dtype=np.uint8)
            labels = []
            filenames = []
            
            for i, idx in enumerate(range(start_idx, end_idx)):
                m, label_name = train_members[idx]
                f = tar.extractfile(m)
                img = Image.open(f).convert('RGB')
                arr = np.array(img, dtype=np.uint8) # (32, 32, 3)
                # CIFAR format is planar: R (1024), G (1024), B (1024)
                planar = np.transpose(arr, (2, 0, 1)).reshape(-1)
                data_arr[i] = planar
                labels.append(LABEL_TO_IDX[label_name])
                filenames.append(f"{idx}_{label_name}.png".encode('utf-8'))
                
            with open(batch_file, "wb") as bf:
                pickle.dump({
                    b'batch_label': f"training batch {batch_num} of 5".encode('utf-8'),
                    b'labels': labels,
                    b'data': data_arr,
                    b'filenames': filenames
                }, bf)
            print(f"[Unpack] Created {batch_file}")
            
        # Build test batch
        test_file = os.path.join(OUT_DIR, "test_batch")
        if not os.path.exists(test_file):
            data_arr = np.zeros((10000, 3072), dtype=np.uint8)
            labels = []
            filenames = []
            for i, idx in enumerate(range(10000)):
                m, label_name = test_members[idx]
                f = tar.extractfile(m)
                img = Image.open(f).convert('RGB')
                arr = np.array(img, dtype=np.uint8)
                planar = np.transpose(arr, (2, 0, 1)).reshape(-1)
                data_arr[i] = planar
                labels.append(LABEL_TO_IDX[label_name])
                filenames.append(f"{idx}_{label_name}.png".encode('utf-8'))
                
            with open(test_file, "wb") as bf:
                pickle.dump({
                    b'batch_label': b"testing batch 1 of 1",
                    b'labels': labels,
                    b'data': data_arr,
                    b'filenames': filenames
                }, bf)
            print(f"[Unpack] Created {test_file}")

    print("[Unpack] CIFAR-10 canonical batch files generated successfully!")

if __name__ == "__main__":
    build_batches()
