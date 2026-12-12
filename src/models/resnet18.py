
import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights


# Squeeze-and-Excitation Attention
class SEBlock(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        batch, channels, _, _ = x.shape
        weights = self.pool(x).view(batch, channels)
        weights = self.fc(weights).view(batch, channels, 1, 1)
        return x * weights


# CBAM Channel Attention
class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        hidden = max(channels // reduction, 1)
        self.shared_mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg = torch.mean(x, dim=(2, 3), keepdim=True)
        maximum = torch.amax(x, dim=(2, 3), keepdim=True)
        attention = self.shared_mlp(avg) + self.shared_mlp(maximum)
        return x * self.sigmoid(attention)


# CBAM Spatial Attention
class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(
            2, 1,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            bias=False
        )

    def forward(self, x):
        avg = torch.mean(x, dim=1, keepdim=True)
        maximum = torch.amax(x, dim=1, keepdim=True)
        attention = torch.cat([avg, maximum], dim=1)
        return x * torch.sigmoid(self.conv(attention))


# Combined CBAM Block
class CBAMBlock(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.channel = ChannelAttention(channels, reduction)
        self.spatial = SpatialAttention()

    def forward(self, x):
        x = self.channel(x)
        x = self.spatial(x)
        return x


# ResNet18 Attention Basic Block
class AttentionBasicBlock(nn.Module):
    def __init__(self, original_block, attention_type=None):
        super().__init__()
        self.conv1 = original_block.conv1
        self.bn1 = original_block.bn1
        self.conv2 = original_block.conv2
        self.bn2 = original_block.bn2
        self.relu = original_block.relu
        self.downsample = original_block.downsample
        self.stride = original_block.stride

        channels = self.conv2.out_channels

        if attention_type == "se":
            self.attention = SEBlock(channels)
        elif attention_type == "cbam":
            self.attention = CBAMBlock(channels)
        else:
            self.attention = nn.Identity()

    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.attention(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)
        return out


# AttentiQ Model Builder
def build_model(model_type="M0", pretrained=True, num_classes=2):
    model_type = model_type.upper()

    if model_type not in ["M0", "C1", "M1"]:
        raise ValueError("Model must be M0, C1, or M1")

    weights = ResNet18_Weights.DEFAULT if pretrained else None
    model = resnet18(weights=weights)

    attention_type = {
        "M0": None,
        "C1": "se",
        "M1": "cbam"
    }[model_type]

    if attention_type is not None:
        for layer_name in ["layer1", "layer2", "layer3", "layer4"]:
            layer = getattr(model, layer_name)
            for index, block in enumerate(layer):
                layer[index] = AttentionBasicBlock(block, attention_type)

    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model
