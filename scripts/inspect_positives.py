import json

with open("outputs/snatch_signature_results.json", "r") as f:
    data = json.load(f)

pos = [r for r in data["snatch_signature_results"] if r.get("decision") in ("Strong Match", "High Confidence Match")]
print(f"Total positive signature evaluations: {len(pos)}")

interactions = {}
for p in pos:
    iid = p["interaction_id"]
    if iid not in interactions:
        interactions[iid] = p

for iid, p in interactions.items():
    meta = p["metadata"]
    print(f"Interaction {iid}: person_id={meta.get('person_track_id')}, vehicle_id={meta.get('vehicle_track_id')}, start_frame={meta.get('start_frame')}, end_frame={meta.get('end_frame')}, score={p['signature_score']}")
