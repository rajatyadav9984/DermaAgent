"""
DermaAgent - Model Checkpoint Inspector
Reads binary PyTorch (.pth / .pt) checkpoints in the model/ folder and prints
their architecture metadata, classes, and layer tensor shapes in readable text.
"""

from pathlib import Path
import torch

MODEL_DIR = Path(__file__).resolve().parent


def inspect_checkpoints():
    files = sorted(list(MODEL_DIR.glob("*.pth")) + list(MODEL_DIR.glob("*.pt")))
    if not files:
        print("No .pth or .pt files found in model/")
        return

    for ckpt_path in files:
        size_mb = ckpt_path.stat().st_size / (1024 * 1024)
        print("=" * 60)
        print(f"File: {ckpt_path.name} ({size_mb:.2f} MB)")
        try:
            data = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            if isinstance(data, dict):
                if "classes" in data:
                    print(f"Classes: {data['classes']}")
                if "val_acc" in data:
                    print(f"Val Accuracy: {data['val_acc']}")
                if "val_f1" in data:
                    print(f"Val Macro-F1: {data['val_f1']}")
                state = data.get("model_state_dict", data)
                if isinstance(state, dict):
                    tensor_items = [(k, v) for k, v in state.items() if hasattr(v, "numel")]
                    total_params = sum(v.numel() for _, v in tensor_items)
                    print(f"Tensors: {len(tensor_items)} | Total Parameters: {total_params:,}")
                    for name, tensor in tensor_items[:5]:
                        print(f"  - {name}: {tuple(tensor.shape)}")
                    if len(tensor_items) > 5:
                        last_name, last_tensor = tensor_items[-1]
                        print(f"  ... ({len(tensor_items) - 5} more layers; output: {last_name} {tuple(last_tensor.shape)})")
            else:
                print(f"Object type: {type(data).__name__}")
        except Exception as err:
            print(f"Could not inspect: {err}")


if __name__ == "__main__":
    inspect_checkpoints()
