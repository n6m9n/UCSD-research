"""ResNet50 with the original LPnet head (paper-faithful branch).

Matches `resnet_classifier.py` from the reference repo:
  * torchvision resnet50(weights=None), chopped at [:-2] (drop avgpool + fc),
  * AvgPool2d(kernel_size=6, stride=1)  -> 1x1 when the feature map is 6x6
    (i.e. a 192px input; see config.img_size),
  * fc1: Linear(2048, 1000)  ->  fc2: Linear(1000, num_classes), no activation between.

Progressive expertise grows fc2 only, copying the already-learned class rows
("classifier head copied"); the backbone and fc1 carry over unchanged.
"""
import torch
import torch.nn as nn
from torchvision import models


class PaperResNet(nn.Module):
    """ResNet50 backbone + the reference 2-FC head."""

    def __init__(self, num_classes: int, pretrained: bool = False):
        super().__init__()
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        backbone = models.resnet50(weights=weights)
        self.features = nn.Sequential(*list(backbone.children())[:-2])
        self.avgpool = nn.AvgPool2d(kernel_size=6, stride=1, padding=0)
        self.fc1 = nn.Linear(2048, 1000)
        self.fc2 = nn.Linear(1000, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)      # reference uses squeeze(); flatten(1) is the
        x = self.fc1(x)              # batch-safe equivalent (squeeze drops B when B=1)
        x = self.fc2(x)
        return x


def build_resnet50(num_classes: int, pretrained: bool = False) -> nn.Module:
    """Build the paper-faithful model."""
    return PaperResNet(num_classes, pretrained=pretrained)


def expand_classifier(model: nn.Module, new_num_classes: int) -> nn.Module:
    """Grow fc2 to `new_num_classes`, copying the existing class rows.

    Each stage pretrains the next: backbone + fc1 + the already-learned fc2 rows carry
    over; only the rows for newly added classes are randomly initialized.
    """
    old = model.fc2
    old_n, in_f = old.out_features, old.in_features
    if new_num_classes <= old_n:
        return model
    new = nn.Linear(in_f, new_num_classes)
    with torch.no_grad():
        new.weight[:old_n].copy_(old.weight)
        new.bias[:old_n].copy_(old.bias)
    model.fc2 = new
    return model
