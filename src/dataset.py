import os
import glob
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from sklearn.model_selection import train_test_split

SEED = 26012
DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data"))
CIFAR_DIR = os.path.join(DATA_DIR, "cifar")
SPLIT_PATH = os.path.join(DATA_DIR, "cifar10_split_26012.npz")

LABEL_NAMES = [
    'airplane', 'automobile', 'bird', 'cat', 'deer',
    'dog', 'frog', 'horse', 'ship', 'truck'
]
LABEL_TO_IDX = {name: idx for idx, name in enumerate(LABEL_NAMES)}

# CIFAR-10 channel statistics
CIFAR_MEAN = np.array([0.4914, 0.4822, 0.4465], dtype=np.float32).reshape(3, 1, 1)
CIFAR_STD = np.array([0.2470, 0.2435, 0.2616], dtype=np.float32).reshape(3, 1, 1)

class CIFAR10NpzDataset(Dataset):
    def __init__(self, images, labels, normalize=True, flatten=False, permute_indices=None, corruption=None, is_noisy=None):
        """
        images: (N, 3, 32, 32) uint8 numpy array
        labels: (N,) int64 numpy array
        normalize: bool (standard CIFAR-10 mean/std normalization)
        flatten: bool (flattens (3, 32, 32) to (3072,))
        permute_indices: 1D array of permutation indices for spatial disruption
        corruption: dict specifying corruption type (e.g. {'type': 'occlusion', 'size': 16})
        is_noisy: boolean array indicating whether the training label was corrupted (for Q1 memorization tracking)
        """
        # Convert to float32 in range [0, 1]
        self.images = images.astype(np.float32) / 255.0
        self.labels = labels.astype(np.int64)
        self.is_noisy = is_noisy if is_noisy is not None else np.zeros(len(labels), dtype=bool)
        
        # Apply corruption if requested
        if corruption is not None:
            c_type = corruption.get('type')
            if c_type == 'occlusion':
                # Center square occlusion of size KxK
                size = corruption.get('size', 16)
                start = (32 - size) // 2
                end = start + size
                self.images[:, :, start:end, start:end] = 0.0
            elif c_type == 'gaussian_noise':
                sigma = corruption.get('sigma', 0.2)
                noise = np.random.RandomState(SEED).normal(0, sigma, self.images.shape).astype(np.float32)
                self.images = np.clip(self.images + noise, 0.0, 1.0)
            elif c_type == 'salt_and_pepper':
                amount = corruption.get('amount', 0.1)
                rng = np.random.RandomState(SEED)
                mask = rng.rand(*self.images.shape)
                self.images[mask < (amount / 2)] = 0.0
                self.images[(mask >= (amount / 2)) & (mask < amount)] = 1.0
                
        # Apply spatial pixel permutation if specified
        if permute_indices is not None:
            # Flatten spatial dims and permute
            N, C, H, W = self.images.shape
            flat_spatial = self.images.reshape(N, C, H * W)
            permuted = flat_spatial[:, :, permute_indices]
            self.images = permuted.reshape(N, C, H, W)
            
        # Store clean [0, 1] images for autoencoder reconstruction targets
        self.raw_images = self.images.copy()
        
        # Normalization
        if normalize:
            self.images = (self.images - CIFAR_MEAN) / CIFAR_STD
            
        if flatten:
            self.images = self.images.reshape(self.images.shape[0], -1)
            
        self.images = torch.from_numpy(self.images)
        self.raw_images = torch.from_numpy(self.raw_images)
        self.labels = torch.from_numpy(self.labels)
        self.is_noisy = torch.from_numpy(self.is_noisy)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.images[idx], self.labels[idx], self.raw_images[idx], self.is_noisy[idx]

def load_split_data():
    if not os.path.exists(SPLIT_PATH):
        raise FileNotFoundError(f"Split file not found at {SPLIT_PATH}. Run dataset.py first.")
    data = np.load(SPLIT_PATH)
    return {
        'train_images': data['train_images'],
        'train_labels': data['train_labels'],
        'val_images': data['val_images'],
        'val_labels': data['val_labels'],
        'test_images': data['test_images'],
        'test_labels': data['test_labels'],
        'train_idx': data['train_idx'],
        'val_idx': data['val_idx']
    }

def get_cifar10_dataloaders(
    batch_size=128,
    normalize=True,
    flatten=False,
    permute_spatial=False,
    permute_seed=SEED,
    corruption=None,
    label_noise_ratio=0.0
):
    data = load_split_data()
    train_imgs = data['train_images'].copy()
    train_lbls = data['train_labels'].copy()
    val_imgs = data['val_images'].copy()
    val_lbls = data['val_labels'].copy()
    test_imgs = data['test_images'].copy()
    test_lbls = data['test_labels'].copy()
    
    # Label noise for Q1 memorization
    is_noisy = np.zeros(len(train_lbls), dtype=bool)
    if label_noise_ratio > 0.0:
        rng = np.random.RandomState(SEED)
        num_noisy = int(len(train_lbls) * label_noise_ratio)
        noisy_idx = rng.choice(len(train_lbls), size=num_noisy, replace=False)
        random_labels = rng.randint(0, 10, size=num_noisy)
        train_lbls[noisy_idx] = random_labels
        is_noisy[noisy_idx] = True
        
    permute_indices = None
    if permute_spatial:
        rng = np.random.RandomState(permute_seed)
        permute_indices = rng.permutation(32 * 32)
        
    train_dataset = CIFAR10NpzDataset(
        train_imgs, train_lbls,
        normalize=normalize, flatten=flatten,
        permute_indices=permute_indices,
        corruption=corruption,
        is_noisy=is_noisy
    )
    val_dataset = CIFAR10NpzDataset(
        val_imgs, val_lbls,
        normalize=normalize, flatten=flatten,
        permute_indices=permute_indices,
        corruption=corruption,
        is_noisy=None
    )
    test_dataset = CIFAR10NpzDataset(
        test_imgs, test_lbls,
        normalize=normalize, flatten=flatten,
        permute_indices=permute_indices,
        corruption=corruption,
        is_noisy=None
    )
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, drop_last=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, drop_last=False)
    
    return train_loader, val_loader, test_loader
