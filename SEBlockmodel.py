# SEBlockmodel.py
import torch
import torch.nn as nn
from torch.nn import functional as F

class SEBlock(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, (1,3), padding=(0,1))
        self.bn1   = nn.BatchNorm2d(out_channels)
        self.act   = nn.LeakyReLU(0.3)
        self.conv2 = nn.Conv2d(out_channels, out_channels, (1,3), padding=(0,1))
        self.bn2   = nn.BatchNorm2d(out_channels)
        self.se    = SEBlock(out_channels)
        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        identity = self.shortcut(x)
        x = self.act(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        x = self.se(x)
        x = x + identity
        x = self.act(x)
        return x

class seblockmodel(nn.Module):
    def __init__(self, n_classes=5):
        super().__init__()
        self.cnn1 = nn.Conv2d(1, 128, (1,3))
        self.bn1  = nn.BatchNorm2d(128)
        self.se1  = SEBlock(128)

        self.cnn2 = nn.Conv2d(128, 256, (1,3))
        self.bn2  = nn.BatchNorm2d(256)
        self.se2  = SEBlock(256)

        self.dropout = nn.Dropout(0.3)
        self.gru     = nn.GRU(256, 128, 1, batch_first=True)

        self.res1 = ResidualBlock(128, 128)
        self.res2 = ResidualBlock(128, 128)

        self.flatten = nn.Flatten()
        # 关键改动：LazyLinear，自动推断 in_features
        self.linear  = nn.LazyLinear(128)
        self.out     = nn.Linear(128, n_classes)

    def forward(self, x):
        # 期望 x: (B,1,H,W)
        x = F.relu(self.bn1(self.cnn1(x)))
        x = self.se1(x)
        x = F.relu(self.bn2(self.cnn2(x)))
        x = self.se2(x)
        x = self.dropout(x)

        # (B, C=256, H, W) -> (B, H*W, 256) for GRU
        x = x.permute(0,2,3,1).contiguous().view(x.size(0), -1, 256)
        x, _ = self.gru(x)

        # 回到 (B, C=128, H=1, W=T)
        x = x.unsqueeze(1).transpose(1,3).transpose(2,3)
        x = self.res1(x)
        x = self.res2(x)

        x = self.flatten(x)
        x = F.relu(self.linear(x))
        return self.out(x)

if __name__ == "__main__":
    inp = torch.randn(2,1,10,100)
    m = seblockmodel(n_classes=5).eval()
    with torch.no_grad():
        o = m(inp)
    print("Output:", o.shape)
