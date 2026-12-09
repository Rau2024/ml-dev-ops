"""
export_resnet.py
Exports ResNet50 to:
  - ONNX  → models/resnet50_onnx/{1,2}/model.onnx
  - TorchScript → models/resnet50_notonnx/1/model.pt

Tensor names match the Triton config.pbtxt files:
  resnet50_onnx    : input="input",    output="output"
  resnet50_notonnx : input="input__0", output="output__0"  (implicit for TorchScript)
"""
import os
import torch
import torchvision.models as models

# ── paths ────────────────────────────────────────────────────────────────────
ONNX_ROOT = os.path.join("models", "resnet50_onnx")
PT_DIR    = os.path.join("models", "resnet50_notonnx", "1")
PT_PATH   = os.path.join(PT_DIR,   "model.pt")

os.makedirs(PT_DIR,   exist_ok=True)

dummy = torch.randn(1, 3, 224, 224)

def export_onnx(model, version):
    onnx_dir = os.path.join(ONNX_ROOT, str(version))
    onnx_path = os.path.join(onnx_dir, "model.onnx")
    os.makedirs(onnx_dir, exist_ok=True)

    print(f"Exporting ONNX version {version} → {onnx_path}")
    torch.onnx.export(
        model,
        dummy,
        onnx_path,
        export_params=True,
        opset_version=18,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={
            "input":  {0: "batch_size"},
            "output": {0: "batch_size"},
        },
    )
    import onnx
    onnx_model = onnx.load(onnx_path)
    if onnx_model.ir_version > 9:
        print(f"Downgrading model IR version from {onnx_model.ir_version} to 9 for compatibility...")
        onnx_model.ir_version = 9
        onnx.save(onnx_model, onnx_path)
    print(f"  saved {os.path.getsize(onnx_path) / 1e6:.1f} MB")


print("Loading ResNet50 ImageNet V1 weights ...")
model_v1 = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
model_v1.eval()
export_onnx(model_v1, 1)

print("Loading ResNet50 ImageNet V2 weights ...")
model_v2 = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
model_v2.eval()
export_onnx(model_v2, 2)

# ── export TorchScript ───────────────────────────────────────────────────────
print(f"Exporting TorchScript → {PT_PATH}")
with torch.no_grad():
    scripted = torch.jit.trace(model_v1, dummy)
    scripted.save(PT_PATH)
print(f"  saved {os.path.getsize(PT_PATH) / 1e6:.1f} MB")

print("\nDone! Both ResNet50 ONNX versions and the TorchScript model were exported.")
