"""Single positive RGB click, local SAM checkpoint, model-ranked output only.

No image metadata, robot, hidden state, target mask, class, task, or seed.
The same protocol can be used with a user click or an image model response.
"""
import base64
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np

from . import tabletop_wire as wire

SIZE = 384
LIMIT = 512
PROTOCOL = "rgb-single-positive-sam-max-score"
FIELDS = {"pixel","rgb_sha256","scores","selected","mask","mask_sha256","pixels","inference_s"}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def validate(rgb,pixel):
    require(rgb.dtype==np.uint8 and rgb.shape==(SIZE,SIZE,3),"Expected an RGB wrist image")
    require(type(pixel) is list and len(pixel)==2 and all(type(x) is int and 0<=x<SIZE for x in pixel),
            "Expected one integer pixel")


def _best(scores):
    require(type(scores) is list and len(scores)==3
            and all(type(s) in (float,int) and math.isfinite(s) for s in scores),
            "Expected three model confidence estimates")
    return int(np.argmax(scores))


def output(rgb,pixel,masks,scores,seconds):
    validate(rgb,pixel)
    require(masks.shape==(3,SIZE,SIZE) and masks.dtype==np.bool_, "Invalid binary proposals")
    selected=_best(scores)
    mask=np.ascontiguousarray(masks[selected])
    return dict(pixel=pixel, rgb_sha256=sha256(rgb.tobytes()).hexdigest(), scores=scores, selected=selected,
                mask=base64.b64encode(np.packbits(mask).tobytes()).decode(),
                mask_sha256=sha256(mask.tobytes()).hexdigest(), pixels=int(mask.sum()),inference_s=seconds)


def region(rgb,pixel,answer):
    """Bind the chosen mask to this exact image and prompt without consulting any judge."""
    if pixel is None:
        require(answer is None,"Unexpected mask without a positive point")
        return np.zeros((SIZE,SIZE),bool)
    validate(rgb,pixel)
    require(isinstance(answer,dict) and set(answer)==FIELDS and answer["pixel"]==pixel
            and answer["rgb_sha256"]==sha256(rgb.tobytes()).hexdigest()
            and type(answer["selected"]) is int and answer["selected"]==_best(answer["scores"])
            and type(answer["inference_s"]) in (float,int) and 0<answer["inference_s"]<math.inf,
            "Changed segmentation or camera")
    validate(rgb,answer["pixel"])
    encoded=answer["mask"]
    require(isinstance(encoded,str) and len(encoded)==SIZE*SIZE//6,"Malformed mask size")
    packed=base64.b64decode(encoded,validate=True)
    require(len(packed)==SIZE*SIZE//8,"Malformed binary region")
    result=np.unpackbits(np.frombuffer(packed,dtype=np.uint8)).reshape(SIZE,SIZE).astype(bool)
    require(type(answer["pixels"]) is int and int(result.sum())==answer["pixels"]
            and sha256(result.tobytes()).hexdigest()==answer["mask_sha256"],"Mask digest mismatch")
    return result


def serve(stream,out,predict):
    count=0
    while header:=stream.read(4):
        n=int.from_bytes(header,"big")
        count+=1
        require(len(header)==4 and 0<n<=wire.MAX_BYTES and count<=LIMIT,"Bad request size or limit")
        packet=stream.read(n)
        require(len(packet)==n,"Truncated request")
        meta,arrays=wire._unpack(packet)
        require(set(meta)=={"pixel"} and set(arrays)=={"rgb"},"Unexpected request fields")
        rgb,pixel=arrays["rgb"],meta["pixel"]
        validate(rgb,pixel)
        start=time.perf_counter()
        masks,scores=predict(rgb,pixel)
        record=output(rgb,pixel,masks,scores,time.perf_counter()-start)
        out.write((json.dumps(record,allow_nan=False)+"\n").encode())
        out.flush()


def batch(pairs,checkpoint,uuid):
    require(0<len(pairs)<=LIMIT,"Expected one bounded image batch")
    chunks=[]
    for rgb,pixel in pairs:
        validate(rgb,pixel)
        packet=wire._pack(dict(pixel=pixel),dict(rgb=rgb))
        chunks.append(len(packet).to_bytes(4,"big")+packet)
    cmd=[sys.executable,"-B","-m","ambench_harness.x650.click_segment",str(checkpoint)]
    data=wire._invoke(b"".join(chunks),cmd,timeout=max(420,5*len(pairs)),gpu=uuid)
    lines=data.splitlines()
    require(len(lines)==len(pairs)+1,"Wrong answer count")
    meta=json.loads(lines[0])
    records=[json.loads(line) for line in lines[1:]]
    for (rgb,pixel),answer in zip(pairs,records,strict=True):
        region(rgb,pixel,answer)
    return meta,records


def worker(checkpoint,out):
    import torch
    import transformers
    from PIL import Image
    require(torch.cuda.is_available() and torch.cuda.device_count()==1,"Expected one dedicated GPU")
    torch.cuda.set_per_process_memory_fraction(.40)
    processor=transformers.SamProcessor.from_pretrained(checkpoint,local_files_only=True)
    model=transformers.SamModel.from_pretrained(checkpoint,local_files_only=True,
                   use_safetensors=True,dtype=torch.float32).eval().to("cuda")
    device=dict(torch=str(torch.__version__),transformers=transformers.__version__,
                gpu=torch.cuda.get_device_name(),dtype="float32")
    out.write((json.dumps(device)+"\n").encode())
    out.flush()

    @torch.inference_mode()
    def predict(rgb,pixel):
        inputs=processor(images=Image.fromarray(rgb),input_points=[[[pixel]]],
                         input_labels=[[[1]]],return_tensors="pt")
        values={k:inputs[k].to("cuda") for k in ("pixel_values","input_points","input_labels")}
        result=model(**values,multimask_output=True)
        masks=processor.image_processor.post_process_masks(
            result.pred_masks.cpu(),inputs["original_sizes"],inputs["reshaped_input_sizes"])[0][0]
        return masks.numpy().astype(bool),result.iou_scores[0,0].cpu().tolist()

    serve(sys.stdin.buffer,out,predict)


if __name__=="__main__":
    with os.fdopen(os.dup(1),"wb") as saved:
        os.dup2(2,1)
        worker(Path(sys.argv[1]),saved)
