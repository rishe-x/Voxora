"""
Model Exporter and Quantization Engine for Voxora.
Supports:
- ONNX export with dynamic batch sizes
- TorchScript export
- INT8 dynamic quantization for CPU edge/production latency reduction
"""

import os
from typing import Optional, Tuple

import torch
import torch.nn as nn


def export_to_onnx(
    model: nn.Module,
    output_path: str,
    input_shape: Tuple[int, ...] = (1, 64000),
    opset_version: int = 17,
) -> Optional[str]:
    """
    Exports PyTorch audio model to ONNX with dynamic batch dimension.
    """
    model.eval()
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    dummy_input = torch.randn(*input_shape, device=next(model.parameters()).device)

    dynamic_axes = {
        "audio_waveform": {0: "batch_size"},
        "logits": {0: "batch_size"},
    }

    try:
        # Try export with dynamo=False to avoid onnxscript dependency
        torch.onnx.export(
            model,
            dummy_input,
            output_path,
            export_params=True,
            opset_version=opset_version,
            do_constant_folding=True,
            input_names=["audio_waveform"],
            output_names=["logits"],
            dynamic_axes=dynamic_axes,
            dynamo=False,
        )
        print(f"[*] Successfully exported ONNX model to: {output_path}")
        return output_path
    except (ImportError, ModuleNotFoundError) as e:
        print(f"[!] ONNX export requires 'onnx' and 'onnxscript': {e}")
        return None
    except Exception as e:
        print(f"[!] ONNX export failed: {e}")
        return None


def export_to_torchscript(
    model: nn.Module,
    output_path: str,
    input_shape: Tuple[int, ...] = (1, 64000),
) -> str:
    """
    Exports model to TorchScript via tracing.
    """
    model.eval()
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    device = next(model.parameters()).device
    dummy_input = torch.randn(*input_shape, device=device)

    traced_model = torch.jit.trace(model, dummy_input)
    traced_model.save(output_path)
    print(f"[*] Successfully exported TorchScript model to: {output_path}")
    return output_path


def quantize_onnx(input_model_path: str, output_model_path: str) -> Optional[str]:
    """
    Performs dynamic INT8 quantization on linear/matrix multiplication operations,
    reducing checkpoint size by ~3.5x and accelerating inference latency on CPUs.
    """
    try:
        from onnxruntime.quantization import quantize_dynamic, QuantType

        quantize_dynamic(
            model_input=input_model_path,
            model_output=output_model_path,
            weight_type=QuantType.QInt8,
        )
        print(f"[*] Successfully generated INT8 quantized model at: {output_model_path}")
        return output_model_path
    except ImportError:
        print("[!] onnxruntime not installed. Skipping quantization.")
        return None
    except Exception as e:
        print(f"[!] ONNX quantization failed: {e}")
        return None
