"""Select the native Qwen runtime and keep its grounding coordinates consistent."""

from ambench_learn.policies.vlm_tools.server import QwenModel


class Qwen3Model(QwenModel):
    def __init__(self, checkpoint, device):
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        self.torch = torch
        self.device = device
        dtype = torch.float32 if device == "cpu" else torch.bfloat16
        self.processor = AutoProcessor.from_pretrained(checkpoint)
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            checkpoint, torch_dtype=dtype,
        ).to(device).eval()

def load_model(checkpoint, device):
    from transformers import AutoConfig

    family = AutoConfig.from_pretrained(checkpoint).model_type
    model_class = Qwen3Model if family == "qwen3_vl" else QwenModel
    return model_class(checkpoint, device)
