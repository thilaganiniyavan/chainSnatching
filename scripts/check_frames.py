import json

with open("outputs/snatch_signature_results.json", "r") as f:
    snatches = json.load(f)["snatch_signature_results"]

with open("outputs/interaction_rois.json", "r") as f:
    rois = {r["interaction_id"]: r for r in json.load(f)["rois"]}

pos = [s for s in snatches if s.get("decision") in ("Strong Match", "High Confidence Match")]
seen = {}
for p in pos:
    iid = p["interaction_id"]
    if iid not in seen:
        seen[iid] = p

print(f"{'Interaction':<10} | {'Score':<5} | {'Decision':<14} | {'Person':<6} | {'Vehicle':<7} | {'ROI Start':<9} | {'ROI End':<7} | {'Frames':<6}")
print("-" * 75)
for iid, p in sorted(seen.items()):
    roi = rois.get(iid, {})
    meta = p["metadata"]
    print(f"{iid:<10} | {p['signature_score']:<5} | {p['decision']:<14} | {meta.get('person_track_id', '?'):<6} | {meta.get('vehicle_track_id', '?'):<7} | {roi.get('start_frame', '?'):<9} | {roi.get('end_frame', '?'):<7} | {roi.get('frame_count', '?'):<6}")
