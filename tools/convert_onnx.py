import os
import torch
import torch.nn as nn
from model import StudentModel

MODEL_PT = "kd_output/student_kd.pt"
MODEL_ONNX = "student_kd.onnx"


def compute_fft_features(x):
    x_f = torch.fft.fftn(x, dim=(-2, -1))
    x_f = torch.fft.fftshift(x_f)
    return torch.log(torch.abs(x_f) + 1e-6)


class StudentModelONNX(nn.Module):
    def __init__(self, base: StudentModel):
        super().__init__()
        self.backbone_features = base.spatial[0]
        self.avgpool = base.spatial[1]
        self.freq_cnn = base.freq_cnn
        self.classifier = base.classifier

    def forward(self, x, x_freq):
        spatial_map = self.backbone_features(x)
        feat_s = self.avgpool(spatial_map)
        feat_s = torch.flatten(feat_s, 1)
        feat_f = self.freq_cnn(x_freq)
        logit = self.classifier(torch.cat([feat_s, feat_f], dim=1))
        return logit, spatial_map


def convert():
    if not os.path.exists(MODEL_PT):
        raise FileNotFoundError(f"Source file not found: {MODEL_PT}")

    base = StudentModel()
    state_dict = torch.load(MODEL_PT, map_location="cpu")
    base.load_state_dict(state_dict)
    base.eval()

    model = StudentModelONNX(base)
    model.eval()

    dummy_x = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        dummy_freq = compute_fft_features(dummy_x)

    with torch.no_grad():
        torch.onnx.export(
            model,
            (dummy_x, dummy_freq),
            MODEL_ONNX,
            input_names=["input", "input_freq"],
            output_names=["logit", "spatial_map"],
            dynamic_axes={
                "input": {0: "batch"},
                "input_freq": {0: "batch"},
                "logit": {0: "batch"},
                "spatial_map": {0: "batch"},
            },
            opset_version=18,
            dynamo=False,
        )

    print(f"Saved ONNX model to {MODEL_ONNX}")


if __name__ == "__main__":
    convert()
