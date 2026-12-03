import torch
import torch.nn as nn
import torch.fft as fft
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights


class StudentModel(nn.Module):
    def __init__(self):
        super().__init__()
        backbone = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1)
        self.spatial = nn.Sequential(
            backbone.features,
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten()
        )
        self.freq_cnn = nn.Sequential(
            nn.BatchNorm2d(3),
            nn.Conv2d(3, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(inplace=True),
            nn.MaxPool2d(4),
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
        )
        self.classifier = nn.Sequential(
            nn.Linear(576 + 512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(256, 1)
        )

    def _fft_features(self, x):
        x_f = fft.fftn(x, dim=(-2, -1))
        x_f = fft.fftshift(x_f)
        return torch.log(torch.abs(x_f) + 1e-6)

    def forward(self, x):
        feat_s = self.spatial(x)
        feat_f = self.freq_cnn(self._fft_features(x))
        return self.classifier(torch.cat([feat_s, feat_f], dim=1))
