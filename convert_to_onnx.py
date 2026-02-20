"""One-time script to convert CRNN and YOLO models to ONNX format."""

import os
import torch
import torch.nn as nn
from ultralytics import YOLO


class CRNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.3),
            nn.Conv2d(128, 256, kernel_size=3, padding=1), nn.BatchNorm2d(256), nn.ReLU(),
            nn.Conv2d(256, 256, kernel_size=3, padding=1), nn.BatchNorm2d(256), nn.ReLU(), nn.MaxPool2d((2, 1), (2, 1)),
            nn.Conv2d(256, 512, kernel_size=3, padding=1), nn.BatchNorm2d(512), nn.ReLU(),
            nn.Conv2d(512, 512, kernel_size=3, padding=1), nn.BatchNorm2d(512), nn.ReLU(), nn.MaxPool2d((2, 1), (2, 1)),
            nn.Dropout2d(0.3),
            nn.Conv2d(512, 512, kernel_size=(2, 1)), nn.BatchNorm2d(512), nn.ReLU(),
        )
        self.rnn = nn.LSTM(512, 256, num_layers=2, bidirectional=True, dropout=0.3)
        self.dropout = nn.Dropout(0.5)
        self.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.cnn(x)
        x = x.squeeze(2)
        x = x.permute(2, 0, 1)
        x, _ = self.rnn(x)
        x = self.dropout(x)
        x = self.fc(x)
        return x


def load_crnn(path, num_classes):
    model = CRNN(num_classes)
    checkpoint = torch.load(path, map_location="cpu")
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    cleaned = {k.removeprefix("module."): v for k, v in state_dict.items()}
    model.load_state_dict(cleaned)
    model.eval()
    return model


def export_crnn(model, name, input_shape):
    dummy = torch.randn(1, 1, *input_shape)
    onnx_path = f"{name}.onnx"
    torch.onnx.export(model, dummy, onnx_path, opset_version=11,
                      input_names=["input"], output_names=["output"],
                      dynamic_axes={"input": {0: "batch"}, "output": {0: "seq", 1: "batch"}})
    return onnx_path


def export_yolo(weights_path, name):
    model = YOLO(weights_path)
    model.export(format="onnx")
    src = weights_path.rsplit(".", 1)[0] + ".onnx"
    dst = f"{name}.onnx"
    if src != dst:
        os.rename(src, dst)
    return dst


def file_size_mb(path):
    return os.path.getsize(path) / (1024 * 1024)


def main():
    base = os.path.dirname(os.path.abspath(__file__))
    os.chdir(base)

    conversions = [
        ("Register CRNN", "best_crnn_model(git).pth", 11, (32, 256), "register_crnn"),
        ("Subject CRNN", "best_subject_model_final.pth", 37, (32, 128), "subject_crnn"),
    ]

    yolo_models = [
        ("Primary YOLO", "improved_weights.pt", "improved_weights"),
        ("Fallback YOLO", "weights.pt", "weights"),
    ]

    print(f"{'Model':<20} {'PyTorch':>10} {'ONNX FP32':>10}")
    print("-" * 42)

    for label, pth_path, num_classes, input_shape, onnx_name in conversions:
        model = load_crnn(pth_path, num_classes)
        onnx_path = export_crnn(model, onnx_name, input_shape)
        print(f"{label:<20} {file_size_mb(pth_path):>9.1f}M {file_size_mb(onnx_path):>9.1f}M")

    for label, pt_path, onnx_name in yolo_models:
        onnx_path = export_yolo(pt_path, onnx_name)
        print(f"{label:<20} {file_size_mb(pt_path):>9.1f}M {file_size_mb(onnx_path):>9.1f}M")


if __name__ == "__main__":
    main()
