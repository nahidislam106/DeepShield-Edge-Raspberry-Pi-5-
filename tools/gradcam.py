import gc
import torch
import torch.nn as nn
import cv2
import numpy as np
from typing import Optional


class GradCAMPP:
    def __init__(self, model: nn.Module):
        self.model = model
        self.target_layer = model.spatial[0][-1]
        self.activations: Optional[torch.Tensor] = None
        self.gradients: Optional[torch.Tensor] = None
        self._handles = []
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, inp, out):
            self.activations = out.detach()

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        self._handles.append(self.target_layer.register_forward_hook(forward_hook))
        self._handles.append(self.target_layer.register_full_backward_hook(backward_hook))

    def _set_batchnorm_eval(self):
        for m in self.model.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()

    def compute(self, tensor: torch.Tensor) -> np.ndarray:
        self.model.eval()
        self._set_batchnorm_eval()
        self.activations = None
        self.gradients = None

        tensor = tensor.unsqueeze(0)
        tensor.requires_grad_(True)

        output = self.model(tensor)
        logit = output.squeeze()
        logit.backward()

        if self.activations is None or self.gradients is None:
            raise RuntimeError("GradCAM++ hooks did not capture activations or gradients.")

        acts = self.activations[0]
        grads = self.gradients[0]

        grads_sq = grads ** 2
        grads_cu = grads ** 3
        numerator = grads_sq
        denominator = 2 * grads_sq + acts * grads_cu.sum(dim=(0, 1), keepdim=True) + 1e-9
        alpha = numerator / denominator

        pos_grads = nn.functional.relu(grads)
        weights = (alpha * pos_grads).mean(dim=(1, 2), keepdim=True)

        cam = (weights * acts).sum(dim=0)
        cam = nn.functional.relu(cam)

        cam = cam.cpu().numpy().astype(np.float32)
        cam = cv2.resize(cam, (224, 224), interpolation=cv2.INTER_LINEAR)

        cam_min, cam_max = cam.min(), cam.max()
        if cam_max - cam_min > 0:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)

        img_np = tensor.squeeze(0).detach().cpu().numpy().transpose(1, 2, 0)
        img_np = np.clip(img_np * 255, 0, 255).astype(np.uint8)

        heatmap = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

        overlay = (0.45 * heatmap + 0.55 * img_np).astype(np.uint8)

        del tensor, output, logit, acts, grads
        gc.collect()

        return overlay

    def remove_hooks(self):
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
