import torch
import torch.nn as nn
from torchvision import models

# ── FC head config — change here only ─────────────────────
FC_HIDDEN    = 256       # neurons in hidden layer
FC_DROPOUT1  = 0.4      # dropout before hidden layer
FC_DROPOUT2  = 0.0      # dropout after hidden layer (0 = disabled)
# ──────────────────────────────────────────────────────────


def build_resnet50(num_classes: int, pretrained: bool = False) -> nn.Module:
    """
    Builds ResNet50 with our custom FC head.
    pretrained=True  → loads ImageNet weights (for training)
    pretrained=False → random weights (for inference, weights loaded separately)
    """
    if pretrained:
        model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
    else:
        model = models.resnet50(weights=None)

    in_features = model.fc.in_features
    model.fc    = _build_head(in_features, num_classes)
    return model


def build_mobilenet(num_classes: int, pretrained: bool = False) -> nn.Module:
    if pretrained:
        model = models.mobilenet_v3_small(
            weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1)
    else:
        model = models.mobilenet_v3_small(weights=None)

    in_features      = model.classifier[0].in_features
    model.classifier = nn.Sequential(
        nn.Linear(in_features, 256),
        nn.Hardswish(),
        nn.Dropout(p=0.3),
        nn.Linear(256, num_classes),
    )
    return model


def _build_head(in_features: int, num_classes: int) -> nn.Sequential:
    layers = [nn.Dropout(p=FC_DROPOUT1),
              nn.Linear(in_features, FC_HIDDEN),
              nn.ReLU()]
    if FC_DROPOUT2 > 0:
        layers.append(nn.Dropout(p=FC_DROPOUT2))
    layers.append(nn.Linear(FC_HIDDEN, num_classes))
    return nn.Sequential(*layers)


def load_checkpoint(model_path: str, device: torch.device):
    """
    Loads model.pth and returns (model, class_names, backbone).
    Auto-detects backbone and FC head size from checkpoint —
    no manual matching needed.
    """
    ckpt        = torch.load(model_path, map_location=device,
                             weights_only=False)
    class_names = ckpt["class_names"]
    num_classes = ckpt["num_classes"]
    backbone    = ckpt.get("backbone", "resnet50")

    # ── Detect FC head size from saved weights ─────────────
    # Works regardless of what FC_HIDDEN is set to above
    state = ckpt["model_state_dict"]
    if backbone == "mobilenet":
        model = build_mobilenet(num_classes, pretrained=False)
    else:
        # Read actual hidden size from checkpoint
        hidden = state["fc.1.weight"].shape[0]
        model  = models.resnet50(weights=None)
        in_f   = model.fc.in_features

        # Detect dropout layers from checkpoint keys
        keys   = [k for k in state if k.startswith("fc.")]
        n_keys = max(int(k.split(".")[1]) for k in keys) + 1

        if n_keys == 4:   # Dropout, Linear, ReLU, Linear
            model.fc = nn.Sequential(
                nn.Dropout(p=0.4),
                nn.Linear(in_f, hidden),
                nn.ReLU(),
                nn.Linear(hidden, num_classes),
            )
        elif n_keys == 6: # Dropout, Linear, ReLU, Dropout, Linear (+1 for bias)
            model.fc = nn.Sequential(
                nn.Dropout(p=0.5),
                nn.Linear(in_f, hidden),
                nn.ReLU(),
                nn.Dropout(p=0.3),
                nn.Linear(hidden, num_classes),
            )
        else:
            # Fallback — try to match whatever is in checkpoint
            model.fc = nn.Sequential(
                nn.Dropout(p=0.4),
                nn.Linear(in_f, hidden),
                nn.ReLU(),
                nn.Linear(hidden, num_classes),
            )

    model.load_state_dict(state)
    model.to(device).eval()
    print(f"[INFO] Loaded {backbone} | head hidden={hidden if backbone != 'mobilenet' else 256} "
          f"| classes={class_names}")
    return model, class_names, backbone
