import json

with open("outputs/snatch_signature_results.json", "r") as f:
    snatches = json.load(f)["snatch_signature_results"]

with open("outputs/fused_interactions.json", "r") as f:
    fused = {f["interaction_id"]: f for f in json.load(f)["fused_interactions"]}

pos = [s for s in snatches if s.get("decision") in ("Strong Match", "High Confidence Match")]
seen = {}
for p in pos:
    iid = p["interaction_id"]
    if iid not in seen:
        seen[iid] = p

print(f"Found {len(seen)} unique snatch interactions.")
for iid, p in sorted(seen.items()):
    f_info = fused.get(iid, {})
    tl = p.get("evidence_timeline", [])
    frames_in_tl = [e["frame"] for e in tl]
    print(f"{iid}: score={p['signature_score']}, person={p['metadata'].get('person_track_id')}, vehicle={p['metadata'].get('vehicle_track_id')}")
    print(f"   fused start={f_info.get('start_frame')}, end={f_info.get('end_frame')}, duration={f_info.get('duration_seconds')}s")
    if frames_in_tl:
        print(f"   timeline frames: min={min(frames_in_tl)}, max={max(frames_in_tl)}, total frames={len(frames_in_tl)}")
