"""
Arsitektur model - disalin dari notebook training:
Faster R-CNN ResNet50-FPN V2 + CBAM di akhir setiap layer group backbone (layer1-4).

Struktur ini HARUS identik dengan saat training, supaya nama & bentuk parameter
cocok dengan isi best_model.pth.
"""
import torch
import torch.nn as nn
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor


class ChannelAttention(nn.Module):

    def __init__(self, channels, reduction=16):
        super().__init__()

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.mlp = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1, bias=False)
        )

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.mlp(self.avg_pool(x))
        max_out = self.mlp(self.max_pool(x))
        return self.sigmoid(avg_out + max_out)


class SpatialAttention(nn.Module):

    def __init__(self, kernel_size=7):
        super().__init__()

        padding = kernel_size // 2

        self.conv = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)

        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv(x)

        return self.sigmoid(x)


class CBAM(nn.Module):

    def __init__(self, channels, reduction=16, kernel_size=7):
        super().__init__()

        self.ca = ChannelAttention(channels, reduction)
        self.sa = SpatialAttention(kernel_size)

    def forward(self, x):
        x = self.ca(x) * x
        x = self.sa(x) * x
        return x


class LayerWithCBAM(nn.Module):

    def __init__(self, original_layer, channels, reduction=16, kernel_size=7):
        super().__init__()
        self.original_layer = original_layer
        self.cbam = CBAM(channels, reduction, kernel_size)

    def forward(self, x):
        x = self.original_layer(x)
        x = self.cbam(x)
        return x


# Konfigurasi model (sama dengan CONFIG["model"] pada notebook training)
MODEL_CONFIG = {
    "min_size": 600,
    "max_size": 1000,
    "box_score_thresh": 0.05,
    "box_nms_thresh": 0.50,
    "box_detections_per_img": 100,
    "cbam": {
        "enabled": True,
        "stages": {
            "layer1": 256,
            "layer2": 512,
            "layer3": 1024,
            "layer4": 2048,
        },
        "reduction": 16,
        "kernel_size": 7,
    },
}


def build_model(num_classes=2, config=None):
    """
    Bangun arsitektur yang sama dengan training, TANPA mengunduh bobot
    pretrained (bobot sebenarnya diambil dari best_model.pth).
    """
    config = config or MODEL_CONFIG

    model = fasterrcnn_resnet50_fpn_v2(weights=None, weights_backbone=None)

    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

    cbam_config = config["cbam"]
    if cbam_config["enabled"]:
        body = model.backbone.body

        for stage_name, channels in cbam_config["stages"].items():
            setattr(
                body,
                stage_name,
                LayerWithCBAM(
                    getattr(body, stage_name),
                    channels,
                    cbam_config["reduction"],
                    cbam_config["kernel_size"],
                ),
            )

    model.transform.min_size = (config["min_size"],)
    model.transform.max_size = config["max_size"]

    model.roi_heads.score_thresh = config["box_score_thresh"]
    model.roi_heads.nms_thresh = config["box_nms_thresh"]
    model.roi_heads.detections_per_img = config["box_detections_per_img"]

    return model
