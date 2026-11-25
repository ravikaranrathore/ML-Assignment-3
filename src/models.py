import torch
import torch.nn as nn
import torch.nn.functional as F

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

# ==========================================
# Q1 & Q2 Models: MLPs and Locally-Connected
# ==========================================

class StandardMLP(nn.Module):
    def __init__(self, in_features=3072, hidden_dims=[256, 128], num_classes=10, dropout=0.1):
        super().__init__()
        layers = []
        prev_dim = in_features
        for h in hidden_dims:
            layers.append(nn.Linear(prev_dim, h))
            layers.append(nn.BatchNorm1d(h))
            layers.append(nn.ReLU(inplace=True))
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev_dim = h
        layers.append(nn.Linear(prev_dim, num_classes))
        self.net = nn.Sequential(*layers)
        
    def forward(self, x):
        if x.dim() > 2:
            x = x.view(x.size(0), -1)
        return self.net(x)

class LocallyConnected2d(nn.Module):
    """
    Locally connected layer: local receptive fields without weight sharing.
    Input: (B, C_in, H, W) -> unfolds to local patches -> applies position-specific linear weights.
    """
    def __init__(self, in_channels, out_channels, output_size, kernel_size, stride=1):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.output_size = output_size # (H_out, W_out)
        self.kernel_size = kernel_size
        self.stride = stride
        
        patch_dim = in_channels * kernel_size * kernel_size
        num_positions = output_size[0] * output_size[1]
        # Weight shape: (num_positions, out_channels, patch_dim)
        self.weight = nn.Parameter(torch.randn(num_positions, out_channels, patch_dim) * (2.0 / patch_dim)**0.5)
        self.bias = nn.Parameter(torch.zeros(num_positions, out_channels))
        
    def forward(self, x):
        # x: (B, C, H, W)
        B = x.size(0)
        # unfold: (B, C * K * K, L) where L = H_out * W_out
        patches = F.unfold(x, kernel_size=self.kernel_size, stride=self.stride)
        patches = patches.permute(2, 0, 1) # (L, B, patch_dim)
        
        # Multiply position weights: (L, B, out_channels)
        out = torch.baddbmm(self.bias.unsqueeze(1), patches, self.weight.transpose(1, 2))
        out = out.permute(1, 2, 0) # (B, out_channels, L)
        out = out.view(B, self.out_channels, self.output_size[0], self.output_size[1])
        return out

class LocallyConnectedNet(nn.Module):
    """
    Locally Connected Network: enforces local receptive fields without weight sharing.
    Parameter-matched comparison against standard MLP.
    """
    def __init__(self, num_classes=10):
        super().__init__()
        # Input: 3x32x32.
        # Patch 8x8, stride 8 -> 4x4 grid (16 positions).
        # Patch dim = 3 * 64 = 192.
        # 16 positions * out_channels 64 * 192 = 196,608 params.
        self.lc = LocallyConnected2d(in_channels=3, out_channels=48, output_size=(4, 4), kernel_size=8, stride=8)
        self.bn = nn.BatchNorm2d(48)
        self.relu = nn.ReLU(inplace=True)
        # Flatten: 48 * 4 * 4 = 768.
        # Dense: 768 -> 128 (98,304 params) -> 10 (1,290 params).
        self.fc1 = nn.Linear(48 * 4 * 4, 128)
        self.bn_fc = nn.BatchNorm1d(128)
        self.fc2 = nn.Linear(128, num_classes)
        
    def forward(self, x):
        out = self.relu(self.bn(self.lc(x)))
        out = out.view(out.size(0), -1)
        out = self.relu(self.bn_fc(self.fc1(out)))
        out = self.fc2(out)
        return out

# ==========================================
# Q2 CNN Architecture
# ==========================================

class ConvNet(nn.Module):
    """
    Modular CNN for CIFAR-10 with standard conv-bn-relu-maxpool blocks.
    Can be parameter-matched to MLP.
    """
    def __init__(self, num_classes=10, channels=[32, 64, 128], fc_dim=128):
        super().__init__()
        self.features = nn.Sequential(
            # Block 1: 32x32 -> 16x16
            nn.Conv2d(3, channels[0], kernel_size=3, padding=1),
            nn.BatchNorm2d(channels[0]),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            
            # Block 2: 16x16 -> 8x8
            nn.Conv2d(channels[0], channels[1], kernel_size=3, padding=1),
            nn.BatchNorm2d(channels[1]),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            
            # Block 3: 8x8 -> 4x4
            nn.Conv2d(channels[1], channels[2], kernel_size=3, padding=1),
            nn.BatchNorm2d(channels[2]),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )
        self.classifier = nn.Sequential(
            nn.Linear(channels[2] * 4 * 4, fc_dim),
            nn.BatchNorm1d(fc_dim),
            nn.ReLU(inplace=True),
            nn.Linear(fc_dim, num_classes)
        )
        
    def forward(self, x):
        feat = self.features(x)
        feat_flat = feat.view(feat.size(0), -1)
        out = self.classifier(feat_flat)
        return out

    def get_features(self, x):
        feat = self.features(x)
        return feat.view(feat.size(0), -1)

# ==========================================
# Q3 Convolutional Autoencoders
# ==========================================

class ConvEncoder(nn.Module):
    def __init__(self, latent_dim):
        super().__init__()
        # 3x32x32 -> 32x16x16 -> 64x8x8 -> 128x4x4
        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1), # 16x16
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), # 8x8
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), # 4x4
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        self.fc = nn.Linear(128 * 4 * 4, latent_dim)
        
    def forward(self, x):
        h = self.conv(x)
        h_flat = h.view(h.size(0), -1)
        z = self.fc(h_flat)
        return z

class ConvDecoder(nn.Module):
    def __init__(self, latent_dim):
        super().__init__()
        self.fc = nn.Linear(latent_dim, 128 * 4 * 4)
        # 128x4x4 -> 64x8x8 -> 32x16x16 -> 3x32x32
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1), # 8x8
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1), # 16x16
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 3, 4, stride=2, padding=1), # 32x32
            nn.Sigmoid() # Reconstruct normalized pixel values in [0, 1]
        )
        
    def forward(self, z):
        h = F.relu(self.fc(z)).view(z.size(0), 128, 4, 4)
        x_rec = self.deconv(h)
        return x_rec

class ConvAutoencoder(nn.Module):
    def __init__(self, latent_dim):
        super().__init__()
        self.latent_dim = latent_dim
        self.encoder = ConvEncoder(latent_dim)
        self.decoder = ConvDecoder(latent_dim)
        
    def forward(self, x):
        z = self.encoder(x)
        x_rec = self.decoder(z)
        return x_rec
        
    def encode(self, x):
        return self.encoder(x)
