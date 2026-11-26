import json

with open("outputs/interaction_rois.json", "r") as f:
    rois = {r["interaction_id"]: r for r in json.load(f)["rois"]}

target_iids = ["INT-0001", "INT-0010", "INT-0012", "INT-0017", "INT-0035", "INT-0041", "INT-0047", "INT-0053", "INT-0060", "INT-0098"]

for iid in target_iids:
    r = rois.get(iid)
    if r:
        boxes = r.get("bounding_box_sequence", [])
        print(f"{iid}: person={r.get('person_track_id')}, vehicle={r.get('vehicle_track_id')}, start={r.get('start_frame')}, end={r.get('end_frame')}, boxes_len={len(boxes)}")
        if boxes:
            print(f"   first box: {boxes[0]}, last box: {boxes[-1]}")
