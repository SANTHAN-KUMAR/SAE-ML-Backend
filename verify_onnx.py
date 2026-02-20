"""Verify ONNX models produce identical outputs to PyTorch originals."""

import os
import numpy as np
import torch
import torch.nn as nn
import onnxruntime as ort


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


def load_pytorch(path, num_classes):
    model = CRNN(num_classes)
    checkpoint = torch.load(path, map_location="cpu")
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    cleaned = {k.removeprefix("module."): v for k, v in state_dict.items()}
    model.load_state_dict(cleaned)
    model.eval()
    return model


def verify_model(name, pth_path, onnx_path, num_classes, input_shape):
    pt_model = load_pytorch(pth_path, num_classes)
    ort_session = ort.InferenceSession(onnx_path)

    dummy = np.random.randn(1, 1, *input_shape).astype(np.float32)

    with torch.no_grad():
        pt_out = pt_model(torch.from_numpy(dummy)).numpy()

    ort_out = ort_session.run(None, {"input": dummy})[0]

    max_diff = np.max(np.abs(pt_out - ort_out))
    match = np.allclose(pt_out, ort_out, atol=1e-4)

    pth_mb = os.path.getsize(pth_path) / (1024 * 1024)
    onnx_mb = os.path.getsize(onnx_path) / (1024 * 1024)

    status = "PASS ✓" if match else "FAIL ✗"
    print(f"{name:<20} {status}  max_diff={max_diff:.2e}  PyTorch={pth_mb:.1f}MB  ONNX={onnx_mb:.1f}MB")
    return match


def main():
    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    models = [
        ("Register CRNN", "best_crnn_model(git).pth", "register_crnn.onnx", 11, (32, 256)),
        ("Subject CRNN", "best_subject_model_final.pth", "subject_crnn.onnx", 37, (32, 128)),
    ]

    all_pass = True
    for name, pth, onnx, nc, shape in models:
        if not os.path.exists(onnx):
            print(f"{name}: ONNX file not found ({onnx}). Run convert_to_onnx.py first.")
            all_pass = False
            continue
        if not verify_model(name, pth, onnx, nc, shape):
            all_pass = False

    print("\n" + ("All verifications passed." if all_pass else "Some verifications FAILED."))


if __name__ == "__main__":
    main()
