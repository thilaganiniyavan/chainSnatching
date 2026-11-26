"""Visualize Chain Snatch Events & Highlight Objects with Forensic Bounding Boxes.

Extracts frames classified as Chain Snatching (Strong Match / High Confidence Match)
from input video, and highlights the involved objects:
- Red Glowing Box: Perpetrator / Vehicle
- Gold Glowing Box: Victim Pedestrian
- Dynamic Distance Vector between Perpetrator and Victim
- Semi-transparent top HUD banner with Forensic Score and Triggered Evidence
- Subdued/Gray outlines for non-involved bystanders

Exports:
1. Individual high-res highlight frames to outputs/snatch_visualizations/
2. An edited video reel containing ONLY chain snatch sequences to outputs/chain_snatch_highlights.avi
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import cv2
import numpy as np

# Add project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.detection.detector import Detector
from src.pipeline.tracking_stage import TrackingStage
from src.core.models.frame_context import FrameContext


def draw_emphasized_box(
    img: np.ndarray,
    bbox: tuple[int, int, int, int],
    label: str,
    color_bgr: tuple[int, int, int],
    thickness: int = 3,
    sub_label: str = "",
) -> None:
    """Draw a high-contrast forensic emphasized bounding box with filled header badge."""
    x1, y1, x2, y2 = bbox
    h_img, w_img = img.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w_img - 1, x2), min(h_img - 1, y2)

    # 1. Subtle glowing outer contour
    glow_color = tuple(min(255, c + 40) for c in color_bgr)
    cv2.rectangle(img, (x1 - 2, y1 - 2), (x2 + 2, y2 + 2), glow_color, 1)

    # 2. Main thick bounding box
    cv2.rectangle(img, (x1, y1), (x2, y2), color_bgr, thickness)

    # 3. Corner accents for tactical forensic look
    corner_len = min(20, (x2 - x1) // 4, (y2 - y1) // 4)
    if corner_len > 4:
        # Top-left
        cv2.line(img, (x1, y1), (x1 + corner_len, y1), (255, 255, 255), thickness + 1)
        cv2.line(img, (x1, y1), (x1, y1 + corner_len), (255, 255, 255), thickness + 1)
        # Top-right
        cv2.line(img, (x2, y1), (x2 - corner_len, y1), (255, 255, 255), thickness + 1)
        cv2.line(img, (x2, y1), (x2, y1 + corner_len), (255, 255, 255), thickness + 1)
        # Bottom-left
        cv2.line(img, (x1, y2), (x1 + corner_len, y2), (255, 255, 255), thickness + 1)
        cv2.line(img, (x1, y2), (x1, y2 - corner_len), (255, 255, 255), thickness + 1)
        # Bottom-right
        cv2.line(img, (x2, y2), (x2 - corner_len, y2), (255, 255, 255), thickness + 1)
        cv2.line(img, (x2, y2), (x2, y2 - corner_len), (255, 255, 255), thickness + 1)

    # 4. Filled Header Tag Badge
    font = cv2.FONT_HERSHEY_DUPLEX
    font_scale = 0.55
    text_thickness = 1
    (tw, th), baseline = cv2.getTextSize(label, font, font_scale, text_thickness)

    tag_y1 = max(0, y1 - th - 10)
    tag_y2 = tag_y1 + th + 8
    tag_x2 = min(w_img - 1, x1 + tw + 14)

    cv2.rectangle(img, (x1, tag_y1), (tag_x2, tag_y2), color_bgr, -1)
    text_color = (0, 0, 0) if (color_bgr[1] > 180 or color_bgr[2] > 200) else (255, 255, 255)
    cv2.putText(img, label, (x1 + 6, tag_y2 - 5), font, font_scale, text_color, text_thickness, cv2.LINE_AA)

    # 5. Optional Sub-label underneath box
    if sub_label:
        (sw, sh), _ = cv2.getTextSize(sub_label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        sub_y = min(h_img - 5, y2 + sh + 8)
        cv2.rectangle(img, (x1, y2 + 2), (x1 + sw + 8, sub_y + 2), (20, 20, 20), -1)
        cv2.putText(img, sub_label, (x1 + 4, sub_y - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color_bgr, 1, cv2.LINE_AA)


def draw_forensic_hud(
    img: np.ndarray,
    interaction_id: str,
    score: float,
    decision: str,
    frame_num: int,
    total_frames: int,
    person_id: int,
    vehicle_id: int,
    evidence_items: list[str],
    distance_px: float | None = None,
) -> None:
    """Draw a prominent forensic alert HUD banner at the top of the frame."""
    h, w = img.shape[:2]
    banner_h = 75

    # Semi-transparent dark banner background
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (w, banner_h), (15, 15, 25), -1)
    cv2.addWeighted(overlay, 0.85, img, 0.15, 0, img)

    # Top red alert bar
    cv2.rectangle(img, (0, 0), (w, 4), (0, 0, 255), -1)

    # Line 1: Alert Header
    title = f"CHAIN SNATCH DETECTED [{decision.upper()}]  |  Score: {score:.2f}/1.00  |  Frame: {frame_num}/{total_frames}"
    cv2.putText(img, title, (20, 26), cv2.FONT_HERSHEY_DUPLEX, 0.65, (0, 69, 255), 2, cv2.LINE_AA)

    # Line 2: Suspects and Evidence Details
    dist_str = f" | Dist: {distance_px:.1f}px" if distance_px else ""
    ev_str = "  ".join(f"[{e}]" for e in evidence_items[:4])
    line2 = f"Interaction: {interaction_id} | Perpetrator Vehicle: ID #{vehicle_id} <---> Victim: ID #{person_id}{dist_str}"
    cv2.putText(img, line2, (20, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 240, 240), 1, cv2.LINE_AA)

    line3 = f"Active Evidence: {ev_str}" if ev_str else ""
    if line3:
        cv2.putText(img, line3, (20, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 200), 1, cv2.LINE_AA)


def main():
    parser = argparse.ArgumentParser(description="Visualize Chain Snatch Highlights")
    parser.add_argument("--video", type=str, default="Snatch 1.0/Chain Snatching Videos/Normal/s_15.avi", help="Path to input video")
    parser.add_argument("--signatures", type=str, default="outputs/snatch_signature_results.json", help="Path to snatch signature results")
    parser.add_argument("--rois", type=str, default="outputs/interaction_rois.json", help="Path to interaction ROIs")
    parser.add_argument("--behaviour-log", type=str, default="outputs/behaviour_log.json", help="Path to behaviour log")
    parser.add_argument("--output-dir", type=str, default="outputs/snatch_visualizations", help="Output directory for frames & video")
    parser.add_argument("--min-score", type=float, default=0.65, help="Minimum score threshold (default: 0.65)")
    parser.add_argument("--padding-frames", type=int, default=8, help="Padding frames before/after peak interaction window")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, "frames"), exist_ok=True)

    if not os.path.exists(args.video):
        print(f"Error: Video file not found: {args.video}")
        return
    if not os.path.exists(args.signatures):
        print(f"Error: Signatures file not found: {args.signatures}")
        return

    # Load positive signature matches
    with open(args.signatures, "r") as f:
        sig_data = json.load(f)
    snatches = sig_data.get("snatch_signature_results", [])
    positives = [s for s in snatches if s.get("signature_score", 0.0) >= args.min_score]

    if not positives:
        print(f"No interactions met the score threshold >= {args.min_score}")
        return

    # Load interaction ROIs if present
    roi_map = {}
    if os.path.exists(args.rois):
        with open(args.rois, "r") as f:
            r_data = json.load(f)
            roi_map = {r["interaction_id"]: r for r in r_data.get("rois", [])}

    # Load lifecycle start/end frames from behaviour log
    lifecycle_map = {}
    if os.path.exists(args.behaviour_log):
        with open(args.behaviour_log, "r") as f:
            b_data = json.load(f)
            for item in b_data.get("interactions", []):
                iid = item.get("interaction_id")
                lc = item.get("lifecycle", {})
                if iid and "start_frame" in lc and "end_frame" in lc:
                    lifecycle_map[iid] = (lc["start_frame"], lc["end_frame"])

    # Aggregate by interaction
    interactions_to_visualize = {}
    for pos in positives:
        iid = pos["interaction_id"]
        if iid not in interactions_to_visualize:
            interactions_to_visualize[iid] = pos

    print(f"\n========================================================")
    print(f"  CHAIN SNATCH VISUALIZER: Highlighting Detected Crimes")
    print(f"========================================================")
    print(f"Found {len(interactions_to_visualize)} chain snatch candidate interactions (Score >= {args.min_score}):")

    # Determine frame ranges to extract
    target_frames_info = {}  # frame_num -> list of relevant interaction data
    peak_keyframes = {}

    for iid, p in sorted(interactions_to_visualize.items()):
        meta = p.get("metadata", {})
        pid = meta.get("person_track_id")
        vid = meta.get("vehicle_track_id")
        score = p.get("signature_score", 0.0)
        decision = p.get("decision", "Match")

        # Determine frame span
        lc_span = lifecycle_map.get(iid)
        roi_info = roi_map.get(iid)
        
        if lc_span:
            s_f, e_f = lc_span
        elif roi_info:
            s_f, e_f = roi_info.get("start_frame", 1), min(roi_info.get("start_frame", 1) + 40, roi_info.get("end_frame", 1))
        else:
            s_f = meta.get("start_frame", 1)
            e_f = s_f + 30

        # Peak keyframe is the start of physical contact or midpoint
        peak_f = s_f
        peak_keyframes[iid] = peak_f

        # Add padded frames to target set
        pad_s = max(1, s_f - args.padding_frames)
        pad_e = e_f + args.padding_frames

        print(f"  • {iid:<10} | Score: {score:.2f} | Perpetrator Vehicle #{vid} <---> Victim #{pid} | Frames: {s_f} - {e_f} (Padded: {pad_s}-{pad_e})")

        for f in range(pad_s, pad_e + 1):
            if f not in target_frames_info:
                target_frames_info[f] = []
            target_frames_info[f].append({
                "interaction_id": iid,
                "person_id": pid,
                "vehicle_id": vid,
                "score": score,
                "decision": decision,
                "evidence": [m["component"] for m in p.get("matched_evidence", [])],
                "distance": p.get("spatial_evidence", {}).get("min_distance_px"),
                "is_peak": (f == peak_f),
            })

    total_target_frames = len(target_frames_info)
    print(f"\nTotal chain snatch frames to render: {total_target_frames}")

    # Initialize video capture & detector/tracker for bounding boxes
    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 800)

    # Initialize output video writer for chain snatch highlight reel
    out_video_path = os.path.join(args.output_dir, "chain_snatch_highlight_reel.avi")
    fourcc = cv2.VideoWriter_fourcc(*"XVID")
    out_video = cv2.VideoWriter(out_video_path, fourcc, fps, (width, height))

    detector = Detector()
    tracker = TrackingStage()

    current_frame_num = 0
    rendered_count = 0
    saved_keyframe_paths = []

    print("\nRendering highlighted frames...")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        current_frame_num += 1

        # We need tracking state up to our frames, so run detector & tracker
        detections = detector.detect(frame)
        context = FrameContext(
            frame=frame,
            frame_number=current_frame_num,
            timestamp=current_frame_num / fps,
            detections=detections,
        )
        context = tracker.process(context)

        # Check if this frame is a chain snatch frame
        if current_frame_num in target_frames_info:
            active_events = target_frames_info[current_frame_num]
            annotated_frame = frame.copy()

            # Map active tracks by ID
            track_dict = {t.tracking_id: t for t in context.tracks}
            involved_ids = set()
            for ev in active_events:
                if ev["person_id"]:
                    involved_ids.add(ev["person_id"])
                if ev["vehicle_id"]:
                    involved_ids.add(ev["vehicle_id"])

            # 1. Draw non-involved bystanders in subtle gray
            for track in context.tracks:
                if track.tracking_id not in involved_ids and "bbox" in track.metadata:
                    bx1, by1, bx2, by2 = track.metadata["bbox"]
                    cv2.rectangle(annotated_frame, (bx1, by1), (bx2, by2), (90, 90, 90), 1)
                    cv2.putText(
                        annotated_frame,
                        f"{track.class_name} #{track.tracking_id}",
                        (bx1, max(12, by1 - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.35,
                        (140, 140, 140),
                        1,
                    )

            # 2. Draw Emphasized Boxes on Chain Snatch Objects
            top_event = active_events[0]
            perpetrator_center = None
            victim_center = None

            for ev in active_events:
                pid = ev["person_id"]
                vid = ev["vehicle_id"]

                # Draw Perpetrator / Vehicle
                if vid in track_dict and "bbox" in track_dict[vid].metadata:
                    vx1, vy1, vx2, vy2 = track_dict[vid].metadata["bbox"]
                    v_spd = track_dict[vid].instantaneous_speed or 0.0
                    sub = f"Escape Speed: {v_spd:.1f} px/f"
                    draw_emphasized_box(
                        annotated_frame,
                        (vx1, vy1, vx2, vy2),
                        f"PERPETRATOR VEHICLE (ID: {vid})",
                        color_bgr=(0, 0, 255),  # Crimson Red
                        thickness=3,
                        sub_label=sub,
                    )
                    perpetrator_center = ((vx1 + vx2) // 2, (vy1 + vy2) // 2)

                # Draw Victim Pedestrian
                if pid in track_dict and "bbox" in track_dict[pid].metadata:
                    px1, py1, px2, py2 = track_dict[pid].metadata["bbox"]
                    p_spd = track_dict[pid].instantaneous_speed or 0.0
                    draw_emphasized_box(
                        annotated_frame,
                        (px1, py1, px2, py2),
                        f"VICTIM (ID: {pid})",
                        color_bgr=(0, 215, 255),  # Gold / Amber Yellow
                        thickness=3,
                        sub_label=f"Reactive Motion: {p_spd:.1f} px/f",
                    )
                    victim_center = ((px1 + px2) // 2, (py1 + py2) // 2)

            # 3. Draw Dynamic Attack Vector Line connecting perpetrator and victim
            if perpetrator_center and victim_center:
                cv2.line(annotated_frame, perpetrator_center, victim_center, (0, 140, 255), 2, cv2.LINE_AA)
                cv2.circle(annotated_frame, perpetrator_center, 5, (0, 0, 255), -1)
                cv2.circle(annotated_frame, victim_center, 5, (0, 215, 255), -1)
                
                mid_x = (perpetrator_center[0] + victim_center[0]) // 2
                mid_y = (perpetrator_center[1] + victim_center[1]) // 2
                dist_px = np.linalg.norm(np.array(perpetrator_center) - np.array(victim_center))
                cv2.putText(
                    annotated_frame,
                    f"PROXIMITY: {dist_px:.1f}px",
                    (mid_x - 40, mid_y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (0, 255, 255),
                    1,
                    cv2.LINE_AA,
                )

            # 4. Draw Forensic Top HUD
            draw_forensic_hud(
                annotated_frame,
                interaction_id=top_event["interaction_id"],
                score=top_event["score"],
                decision=top_event["decision"],
                frame_num=current_frame_num,
                total_frames=total_video_frames,
                person_id=top_event["person_id"],
                vehicle_id=top_event["vehicle_id"],
                evidence_items=top_event["evidence"],
                distance_px=top_event["distance"],
            )

            # 5. Write to video output
            out_video.write(annotated_frame)
            rendered_count += 1

            # 6. Save Keyframe JPEGs for peak moments
            for ev in active_events:
                if ev.get("is_peak"):
                    img_name = f"snatch_{ev['interaction_id']}_frame_{current_frame_num:04d}.jpg"
                    img_path = os.path.join(args.output_dir, "frames", img_name)
                    cv2.imwrite(img_path, annotated_frame)
                    saved_keyframe_paths.append((ev["interaction_id"], ev["score"], img_path))

            if rendered_count % 50 == 0:
                print(f"  Rendered {rendered_count}/{total_target_frames} chain snatch frames...", flush=True)

        # Stop after max frames checked
        if current_frame_num >= 800:
            break

    cap.release()
    out_video.release()

    print(f"\n✓ Successfully rendered {rendered_count} chain snatch frames!")
    print(f"✓ Highlight video exported: {out_video_path}")
    print(f"✓ Peak evidence keyframes saved: {len(saved_keyframe_paths)} images in {os.path.join(args.output_dir, 'frames')}")

    # Generate an HTML / Markdown Visual Catalog
    report_path = os.path.join(args.output_dir, "snatch_visual_summary.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# Chain Snatch Visual Evidence Dossier\n\n")
        f.write(f"**Source Video:** `{args.video}`  \n")
        f.write(f"**Total Detected Snatch Events:** {len(interactions_to_visualize)}  \n")
        f.write(f"**Highlight Reel Video:** [`chain_snatch_highlight_reel.avi`](file:///{out_video_path.replace(os.sep, '/')})  \n\n")
        f.write("---\n\n")
        f.write("## Emphasized Forensic Keyframes\n\n")
        f.write("| Interaction ID | Match Score | Perpetrator | Victim | Evidence Keyframe Snapshot |\n")
        f.write("|---|---|---|---|---|\n")
        for iid, sc, pth in saved_keyframe_paths:
            f_url = f"file:///{pth.replace(os.sep, '/')}"
            fname = os.path.basename(pth)
            meta = interactions_to_visualize[iid]["metadata"]
            f.write(f"| **{iid}** | `{sc:.2f}` (Strong Match) | Vehicle `#{meta.get('vehicle_track_id')}` | Person `#{meta.get('person_track_id')}` | [{fname}]({f_url}) |\n")

    print(f"✓ Evidence catalog report created: {report_path}\n")


if __name__ == "__main__":
    main()
