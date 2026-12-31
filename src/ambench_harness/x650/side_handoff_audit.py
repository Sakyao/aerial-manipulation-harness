"""Validate a new physical continuation against an independent frozen X650 source."""
from collections import Counter
from pathlib import Path

import numpy as np

from ..unified.stages import digest
from . import check_side, compare_carry, side_handoff as study, side_score, side_stages, workcell
from .flight import HZ

_raw = check_side._raw


def hashes(folder):
    return {p.name:digest(p) for p in folder.glob("*")
            if p.is_file() and p.suffix in (".npz", ".json", ".csv", ".mp4", ".txt")}


def conditions(episode):
    row = episode["row"]
    setup = row["setup"]
    return dict(job=setup["job"], seed=setup["seed"], station_jitter=setup["station_jitter"],
                video=row["video"] == "verified")


def read(folder, cell=None, *, expected_protocol=None):
    """Re-run the correct observation algorithms and the complete physical judge."""
    folder = Path(folder)
    result = _raw(folder/"result.json")
    check_side._match("solver",result["nmpc"],dict(solver="acados",algorithm="SQP_RTI",
          qp="PARTIAL_CONDENSING_HPIPM", horizon_steps=32, horizon_s=.64))
    primary = (expected_protocol or {}).get("selector", "adaptive")
    if cell is None:
        if "handoff" in result or result.get("proposal_method") != (expected_protocol or {}).get("proposal_method"):
            raise ValueError("Expected a main-arm source, not a study branch")
        row, data, actors = side_stages._read(folder, False)
        expected_route = study.BASE
    else:
        target, strategy = cell["target"], cell["strategy"]
        with study.installed(target, strategy, primary=primary) as marker:
            row, data, actors = side_stages._read(folder, False)
        if result["handoff"] != marker:
            raise ValueError("Activation marker does not match the replayed exposure")
        expected_route = study.route(target, strategy)
    setup = row["setup"]
    if (not row["verified_route"] or setup["method"] != primary+"_side_expert"
            or setup["route"] != expected_route or setup["interface"] != "native"
            or not setup["fast_control"] or setup["station_jitter"] != setup["job"].startswith("I")):
        raise ValueError("Expected matching grasp selector, native fast control and lamp jitter")
    if cell is None and (expected_protocol is not None or (folder.parent/"manifest.json").is_file()):
        manifest = _raw(folder.parent/"manifest.json")
        protocol = manifest["protocol"]
        if expected_protocol is None:
            check_side._match("main arm", protocol, dict(version="x650-nine-v1", controller="arc_nmpc",
                  solver_interface="native", fast_control=True, selector="adaptive", route_version=study.BASE,
                  station_jitter=["I2","I3"], observation_policy="depth_evidence_v4", retries=0))
        elif protocol != expected_protocol:
            raise ValueError("Different main-arm protocol")
        if (setup["job"] not in manifest["jobs"] or setup["seed"] not in manifest["seeds"]
                or manifest["video"] not in ("first","all")
                or (row["video"]=="verified") != (manifest["video"]=="all" or setup["seed"]==manifest["seeds"][0])):
            raise ValueError("Source is outside its parent run plan")
    allocation = check_side.check_l1._csv(folder/"allocation.csv", compare_carry.ALLOC, row["ticks"]+HZ)
    row["sha256"]["allocation.csv"] = digest(folder/"allocation.csv")
    return dict(folder=folder, row=row, data=data, actors=actors, allocation=allocation,
                case=_raw(folder/"case.json"), scene=_raw(folder/"scene.json"))


def segment(episode, target):
    """Score only through the end of pick while retaining all earlier physics."""
    row, data, case, scene = (episode[k] for k in ("row","data","case","scene"))
    item = row["targets"][target-1]
    shots = item["observations"]
    result = dict(ordinal=target, target=item["target"], eligible=False, status="not_entered",
                  grasp=None, closure=item["closure_commanded"], exposures=len(shots),
                  full_success=row["success"], full_outcome=row["outcome"], full_grasp=item["grasp_success"])
    if not shots:
        return result
    stage = item["stages"]["grasp"]
    begin, stop, first = stage["start_tick"], stage["stop_exclusive"], shots[0]["tick"]
    if not begin <= first < stop or any(not x.get("gate",{}).get("next_allowed")
                                       for x in row["targets"][:target-1]):
        raise ValueError("Invalid physical entry or prior delivery gate")
    result.update(pick_start=begin, switch_tick=first, stop_exclusive=stop, elapsed_s=(stop-first)/HZ,
                  refusal=shots[-1]["refusal"])
    if not stage["eligible"]:
        return dict(result, status="invalid_entry")
    # Lamp scoring needs the retained old lamp. Fruit scoring needs all prior fruit and the return.
    # No samples at or after the first transport command for this target enter this judge.
    prefix = {k:v[:stop] for k,v in data.items()}
    score = side_score.score(case, scene, prefix, at_boundary=True, refusal=result["refusal"])
    if case["job"].startswith("I"):
        label = "old" if item["target"].endswith("/old_lamp") else "new"
        grasp = score["stages"][label+"_grasp"]
        original = grasp
        result["confirmed_s"] = score["events_s"].get(label+"_grasp")
        if grasp:
            grip = score["measurements"][label]["grip_s"]
            intervals = {s["label"]:s for s in stage["segments"]}
            for event, name in ((grip,"close"),(result["confirmed_s"],"extract")):
                bounds = intervals[name]
                if not bounds["start_tick"] <= round(event*HZ) < bounds["stop_exclusive"]:
                    raise ValueError("Lamp event outside target extraction")
    else:
        trial = next((r for r in score["cycles"] if r["target"]==item["target"]), None)
        if not trial:
            return dict(result,status="unscored",detail=score["outcome"])
        original = trial["stages"]["grasp"]
        # A survey can start earlier than the first exposure. Preserve the main
        # verdict and independently measure displacement from the switch itself.
        name = item["target"]
        poses = data[side_score.path_key(name)][first:stop]
        if case["job"].startswith("A"):
            point = workcell.measured_center(scene,name,poses[0])
            if np.linalg.norm(point-scene["objects"][name]) > .010:
                return dict(result,status="invalid_entry",detail="target_detached_at_exposure")
        trace = np.column_stack((np.arange(stop-first)/HZ, poses, data["tcp"][first:stop], data["fingers"][first:stop]))
        local = workcell.score(dict(case,target=name),scene,trace,["pick"]*len(trace),side_entry=True)
        grasp = local["stages"]["grasp"]
        result.update(extraction_m=local["max_extraction_m"],hold_s=local["continuous_hold_s"],
                      original_pick_grasp=original)
    if grasp is None:
        return dict(result, status="unscored", detail=score["outcome"])
    if item["grasp_success"] is not None and original != item["grasp_success"]:
        raise ValueError("Grasp credit changes after the extraction cut")
    if result["refusal"] and grasp:
        raise ValueError("Grasp without a closure")
    status = "refused" if result["refusal"] else "success" if grasp else "failed_after_close"
    return dict(result, eligible=True, status=status, grasp=grasp)


def _images(left, right, target):
    """Compare every prior exposure and only the first current one. RGB is diagnostic."""
    def files(episode):
        items = episode["row"]["targets"][:target]
        return [(shot["file"],shot["tick"]) for i,item in enumerate(items,1)
                for shot in (item["observations"][:1] if i==target else item["observations"])]
    shots = files(left)
    if not shots or shots != files(right):
        return dict(exact=False, reason="exposure_schedule", checks=[])
    checks = []
    for name,tick in shots:
        with np.load(left["folder"]/name,allow_pickle=False) as a, np.load(right["folder"]/name,allow_pickle=False) as b:
            keys = ("mask","depth","camera_to_world","K","rgb")
            if any(a[k].shape != b[k].shape for k in keys):
                return dict(exact=False,reason="exposure_shape",checks=checks)
            depth, peer = a["depth"], b["depth"]
            finite = np.isfinite(depth) & np.isfinite(peer)
            equal = {k:bool(np.array_equal(a[k],b[k],equal_nan=True)) for k in keys}
            checks.append(dict(file=name,tick=tick,exact=equal,
                input_exact=all(equal[k] for k in keys if k!="rgb"),
                mask_pixels_changed=int(np.count_nonzero(a["mask"] != b["mask"])),
                depth_pixels_changed=int(np.count_nonzero(~np.isclose(depth,peer,rtol=0.,atol=0.,equal_nan=True))),
                max_depth_change_m=float(np.max(abs(depth[finite]-peer[finite]),initial=0.)),
                camera_max_abs=float(np.max(abs(a["camera_to_world"]-b["camera_to_world"])))))
    return dict(exact=all(row["input_exact"] for row in checks), checks=checks)


def compare(source, branch, target):
    left, right = (p["row"] for p in (source,branch))
    a,b = segment(source,target),segment(branch,target)
    out = dict(reference=a, branch=b, matched=False, same_seed=left["setup"]["seed"]==right["setup"]["seed"])
    if (conditions(source) != conditions(branch) or source["actors"] != branch["actors"]
            or source["case"] != branch["case"] or source["scene"] != branch["scene"]):
        return dict(out,status="different_conditions")
    if source["folder"].samefile(branch["folder"]) or all(
            left["sha256"][k] == right["sha256"][k] for k in ("nmpc.csv","states.npz")):
        return dict(out,status="duplicate_evidence")
    if not a["eligible"] or not b["eligible"]:
        return dict(out,status=("reference_"+a["status"] if not a["eligible"] else "branch_"+b["status"]))
    if a["switch_tick"] != b["switch_tick"] or a["pick_start"] != b["pick_start"]:
        return dict(out,status="different_entry_time")
    tick = a["switch_tick"]
    ldata, rdata = source["data"], branch["data"]
    actors = source["actors"]
    images = _images(source,branch,target)
    errors = side_stages._differences(ldata,rdata,actors,tick)
    # Exclude route *tags* and RGB. Compare measured history instead of subsequent policy choices.
    context = dict(protocol=study.PROTOCOL, target=target, tick=tick)
    ids = [side_stages._prefix_digest(context,record,tick) for record in (ldata,rdata)]
    allocation = compare_carry._difference(source["allocation"][:HZ+tick],branch["allocation"][:HZ+tick])
    same_settle = _raw(source["folder"]/"settle.json") == _raw(branch["folder"]/"settle.json")
    exact = ids[0] == ids[1] and allocation["exact"] and same_settle
    ok = exact and errors["passed"] and images["exact"]
    return dict(out, matched=ok, status="matched" if ok else "entry_mismatch", errors=errors,
                exact_physical_prefix=exact, prefix_sha256=ids, same_settle=same_settle,
                allocation=allocation, images=images)


def summarize(records):
    rows = []
    for strategy in study.STRATEGIES:
        chosen = [r for r in records if r["strategy"]==strategy]
        if not chosen:
            continue
        paired = [r for r in chosen if r["matched"]]
        n = len(paired)
        succeeded = sum(r["branch"]["grasp"] for r in paired)
        rows.append(dict(strategy=strategy, requested=len(chosen), matched=n,
            statuses=dict(Counter(r["status"] for r in chosen)),
            matched_outcomes=dict(Counter(r["branch"]["status"] for r in paired)),
            reference_grasps=sum(r["reference"]["grasp"] for r in paired),
            branch_grasps=succeeded, branch_grasp_rate=succeeded/n if n else None,
            gained=sum(r["branch"]["grasp"] and not r["reference"]["grasp"] for r in paired),
            lost=sum(r["reference"]["grasp"] and not r["branch"]["grasp"] for r in paired),
            matched_full_successes=sum(r["branch"]["full_success"] for r in paired)))
    return rows


def verify(reference, root):
    """Incomplete launches and invalid evidence are never recoded as a failed grasp."""
    root = Path(root)
    plan = _raw(root/"schedule.json")
    source = read(reference)
    settings = conditions(source)
    cells = study.schedule(plan["targets"],plan["strategies"],len(source["row"]["targets"]))
    if (plan["protocol"] != study.PROTOCOL or plan["settings"] != settings or plan["cells"] != cells
            or plan["reference"] != source["row"]["sha256"]):
        raise ValueError("Reference contents or conditions changed")
    rows, pids = [], set()
    for cell in cells:
        src = segment(source,cell["target"])
        folder = root/cell["directory"]
        path = root/(cell["directory"]+".json")
        item = dict(cell, reference=src, matched=False)
        if not src["eligible"]:
            if path.exists() or folder.exists():
                raise ValueError("Unexpected trial without a legal reference entry")
            rows.append(dict(item,status="reference_"+src["status"],launched=False))
            continue
        if not path.exists():
            rows.append(dict(item,status="incomplete"))
            continue
        try:
            receipt = _raw(path)
            if (receipt["cell"] != cell or receipt["schedule_sha256"] != digest(root/"schedule.json")
                    or receipt["files"] != hashes(folder) or receipt["pid"] in pids):
                raise ValueError("Invalid or duplicate worker receipt")
            pids.add(receipt["pid"])
            if receipt["returncode"] != 0 or not (folder/"result.json").is_file() or (folder/"failure.txt").exists():
                rows.append(dict(item,status="worker_failed",launched=True))
                continue
            peer = read(folder,cell)
            pair = compare(source,peer,cell["target"])
            if pair["status"] in ("duplicate_evidence","different_conditions"):
                raise ValueError(pair["status"])
            rows.append(dict(cell, **pair, launched=True, receipt_sha256=digest(path)))
        except (KeyError,OSError,TypeError,IndexError,ValueError) as exc:
            rows.append(dict(item,status="invalid_evidence",detail=str(exc)))
    return dict(protocol=study.PROTOCOL, settings=settings, schedule_sha256=digest(root/"schedule.json"),
                verified=all(r["status"] not in ("incomplete","worker_failed","invalid_evidence") for r in rows),
                records=rows, summary=summarize(rows))
