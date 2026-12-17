#!/usr/bin/env python3
"""FlashInfer generator argument conversion; executable builds use flashinfer_runtime.py."""
def argument(value):
    """Spec values: "torch.<dtype>" strings become torch dtypes."""
    if isinstance(value, str) and value.startswith("torch."):
        import torch
        return getattr(torch, value.removeprefix("torch."))
    return value


if __name__ == "__main__":
    raise SystemExit("FlashInfer AOT packaging has been removed. Start the server with its compile sidecar; see kernels/BUILD.md.")
