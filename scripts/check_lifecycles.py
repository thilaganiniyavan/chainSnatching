import json

with open("outputs/behaviour_log.json", "r") as f:
    blog = {b["interaction_id"]: b for b in json.load(f)["interactions"]}

target_iids = ["INT-0001", "INT-0010", "INT-0012", "INT-0017", "INT-0035", "INT-0041", "INT-0047", "INT-0053", "INT-0060", "INT-0098"]

print(f"{'Interaction':<10} | {'Start Frame':<12} | {'End Frame':<10} | {'Duration (Frames)':<18} | {'Duration (Sec)':<14}")
print("-" * 75)
for iid in target_iids:
    b = blog.get(iid)
    if b:
        lc = b.get("lifecycle", {})
        print(f"{iid:<10} | {lc.get('start_frame'):<12} | {lc.get('end_frame'):<10} | {lc.get('duration_frames'):<18} | {lc.get('duration_seconds'):<14}")
    else:
        print(f"{iid:<10} | Not found in behaviour_log")
