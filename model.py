"""ResNet50 builder + classifier-head expansion for progressive expertise training."""
import torch
import torch.nn as nn
from torchvision import models


def build_resnet50(num_classes: int, pretrained: bool = False) -> nn.Module:
    """torchvision ResNet50 with the final FC sized to `num_classes`."""
    weights = models.ResNet50_Weights.DEFAULT if pretrained else None
    model = models.resnet50(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def expand_classifier(model: nn.Module, new_num_classes: int) -> nn.Module:
    """Grow the FC head to `new_num_classes`, keeping backbone + already-learned rows.

    The paper treats each stage as pretraining for the next: when classes are added
    we keep the backbone and the existing class weights, and only randomly initialize
    the rows for the newly added classes.
    """
    old = model.fc
    old_n, in_f = old.out_features, old.in_features
    if new_num_classes <= old_n:
        return model
    new = nn.Linear(in_f, new_num_classes)
    with torch.no_grad():
        new.weight[:old_n].copy_(old.weight)
        new.bias[:old_n].copy_(old.bias)
    model.fc = new
    return model
