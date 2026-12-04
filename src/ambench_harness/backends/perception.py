"""Grounding DINO and SAM2 inference adapters."""

from functools import cached_property

from PIL import Image

from ..tools.contracts import Detection


class GroundingDino:
    def __init__(self, options, device):
        self.options = options
        self.device = device

    @cached_property
    def runtime(self):
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        source = self.options.get("model", "IDEA-Research/grounding-dino-tiny")
        revision = self.options.get("revision")
        model = AutoModelForZeroShotObjectDetection.from_pretrained(source, revision=revision)
        return model.to(self.device).eval(), AutoProcessor.from_pretrained(source, revision=revision)

    def detect(self, view, camera, target):
        import torch

        model, processor = self.runtime
        image = Image.fromarray(view.rgb)
        inputs = processor(images=image, text=target.rstrip(".") + ".", return_tensors="pt").to(model.device)
        threshold = self.options.get("threshold", 0.25)
        with torch.inference_mode():
            output = processor.post_process_grounded_object_detection(
                model(**inputs), inputs.input_ids, threshold=threshold, text_threshold=threshold,
                target_sizes=[image.size[::-1]],
            )[0]
        order = output["scores"].argsort(descending=True)[:8]
        return [Detection(box.tolist(), float(score)) for box, score in
                zip(output["boxes"][order], output["scores"][order])]


class Sam:
    def __init__(self, options, device):
        self.options = options
        self.device = device

    @cached_property
    def runtime(self):
        from transformers import Sam2Model as Model, Sam2Processor as Processor

        source = self.options.get("model", "facebook/sam2.1-hiera-tiny")
        revision = self.options.get("revision")
        model = Model.from_pretrained(source, revision=revision)
        return model.to(self.device).eval(), Processor.from_pretrained(source, revision=revision)

    def segment_box(self, view, box):
        import torch

        model, processor = self.runtime
        inputs = processor(images=Image.fromarray(view.rgb), input_boxes=[[list(box)]], return_tensors="pt")
        with torch.inference_mode():
            output = model(**inputs.to(model.device), multimask_output=False)
        masks = processor.post_process_masks(output.pred_masks.cpu(), inputs["original_sizes"].cpu())
        return masks[0].reshape(-1, *view.rgb.shape[:2])[0].numpy().astype(bool)

def register(registry, name, options, default_device, seed):
    device = options.get("device", default_device)
    if name == "sam2":
        registry.register_segmenter(name, Sam(options, device).segment_box)
    else:
        registry.register_grounding_backend(name, "Grounding DINO language-conditioned boxes.",
                                            GroundingDino(options, device).detect)
