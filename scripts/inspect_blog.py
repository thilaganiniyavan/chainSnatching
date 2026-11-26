import json

with open("outputs/behaviour_log.json", "r") as f:
    blog = json.load(f)
print("Keys:", list(blog.keys()))
if "interactions" in blog:
    print("Interactions count:", len(blog["interactions"]))
    print("Sample interaction:", blog["interactions"][0])
