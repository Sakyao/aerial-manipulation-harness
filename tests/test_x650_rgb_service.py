"""Protocol tests use fake answers. No GPU or model inference."""
import json
import os
import socket

import numpy as np
import pytest

from scripts import x650_rgb_service as service
from ambench_harness.x650 import tabletop_policy as camera, mission_policy as agenda
from ambench_harness.x650 import horizontal_policy as front


def fake(prompt, rgb):
    return dict(checkpoint="fake", config_sha256="a"*64, dtype="bfloat16", decoding="greedy",
                max_tokens=56, raw="[]", inference_s=.1)


def test_each_tabletop_call_is_bound_to_a_single_reply(tmp_path):
    frame = np.zeros((384,384,3), np.uint8)
    plan = dict(model="/tmp/fake", model_config_sha256="a"*64, model_budget=2, calls_per_cell=1,
                cells=[["depth", "A1", 1], ["vlm", "A1", 1], ["vlm", "A1", 2]])
    with service.process.broker(tmp_path, fake, 2, parent="/tmp", handler=service.Handler):
        for cell in plan["cells"][1:]:
            folder = service.parallel.folder(tmp_path, cell)
            folder.mkdir(parents=True)
            service.save(folder/"grounding.json", service.question("Pick it up.", frame))
    assert service.audit_calls(tmp_path, plan) == 2
    path = folder/"grounding.json"
    record = json.loads(path.read_text())
    path.write_text(json.dumps(dict(record, rgb_sha256="b"*64)))
    with pytest.raises(ValueError, match="differ"):
        service.audit_calls(tmp_path, plan)
    path.write_text(json.dumps(record))
    service.save(folder/"unexpected_reply.json", record)
    with pytest.raises(ValueError, match="Unaccounted"):
        service.audit_calls(tmp_path, plan)


@pytest.mark.parametrize("issue", ["job", "mask", "truncated", "oversize"])
def test_no_inference_with_metadata_or_incomplete_image(tmp_path, issue):
    data = dict(rgb=np.zeros((384,384,3), np.uint8))
    meta = dict(prompt="Locate.")
    if issue == "mask":
        data["mask"] = np.zeros((384,384), bool)
    if issue == "job":
        meta["job"] = "K1"
    raw = service.wire._pack(meta, data)
    size = len(raw) + int(issue == "truncated")
    if issue == "oversize":
        size, raw = service.MAX_PACKET, b""
    def forbidden(*args):
        pytest.fail("A malformed packet entered inference")
    with pytest.raises(ValueError, match="live requests failed"):
        with service.process.broker(tmp_path, forbidden, 1, parent="/tmp", handler=service.Handler):
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
                conn.settimeout(3)
                conn.connect(os.environ[service.process.CHANNEL])
                conn.sendall(size.to_bytes(4,"big")+raw)
                conn.shutdown(socket.SHUT_WR)
                assert not conn.recv(1)
    assert not list(tmp_path.glob("reply-*.json"))


@pytest.mark.parametrize("text", ['[438,200], [300,680], "lift"', '[[438,200],[300,680],"lift"]',
                                  '[438,200,300,680,"lift"]'])
def test_equivalent_pair_layouts_preserve_all_geometry(text):
    canonical = '[438,200,300,680,"lift"]'
    shape = (384,384)
    assert agenda.parse(text, shape) == agenda.parse(canonical, shape)
    uv, verb = front.survey_reply(text, shape)
    assert verb == "lift" and np.array_equal(uv, camera.parse_points("[438,200,300,680]", shape))


@pytest.mark.parametrize("text", ['[[438,200],[300],"lift"]', '[[1,true],[1,2],"lift"]',
                                  '[[1,2],[3,4],"pick_up"]', '[[1,2],3,4,"pull"]',
                                  '[1,2,3,4,"lift"] [1,2]', '[[10,11],[5,1001],"lift"]',
                                  'x [1,2,3,4,"lift"]', '[[[1,2]],[5,6],"lift"]'])
def test_refusal_without_an_unambiguous_complete_action(text):
    for parse in (agenda.parse, front.survey_reply):
        with pytest.raises(camera.Abstain):
            parse(text,(384,384))
