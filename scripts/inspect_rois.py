import json

with open("outputs/interaction_rois.json", "r") as f:
    rois = json.load(f)["rois"]

print("Total ROIs:", len(rois))
if rois:
    print("ROI sample:", json.dumps(rois[0], indent=2))
