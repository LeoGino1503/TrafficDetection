import math
from collections import Counter


def box_iou(a, b):
    intersection = (
        max(0, min(a[2], b[2]) - max(a[0], b[0]))
        * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    )
    if intersection == 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return intersection / (area_a + area_b - intersection)


def compare_tracker_input(detections, outputs):
    """Compare published detector boxes, without inferring NvDCF's association decision."""
    matches = []
    for detection in detections:
        matches.append([
            index for index, output in enumerate(outputs)
            if output["detector_bbox"] is not None
            and all(math.isclose(a, b, abs_tol=0.001) for a, b in zip(
                detection["bbox"], output["detector_bbox"]
            ))
        ])
    frequency = Counter(index for candidates in matches for index in candidates)

    observations = []
    for index, candidates in enumerate(matches):
        observation = {"input_index": index, "candidate_output_indices": candidates}
        if not candidates:
            observation["status"] = "no_matching_output_box"
        elif len(candidates) != 1 or frequency[candidates[0]] != 1:
            observation["status"] = "ambiguous_output_boxes"
        else:
            output = outputs[candidates[0]]
            observation.update(
                status="matching_detector_bbox",
                track_id=output["track_id"],
                input_class_id=detections[index]["class_id"],
                output_class_id=output["class_id"],
                class_id_changed=detections[index]["class_id"] != output["class_id"],
            )
        observations.append(observation)
    return observations


def annotate_observations(frames):
    prior_tracks = {}
    prior_detections = {}
    for frame in frames:
        source_id = frame["source_id"]
        frame_number = frame["frame_number"]
        inference = frame["inference"]
        detections = inference.get("detections", [])
        if inference.get("inference_count", 0):
            previous_frame, previous_boxes = prior_detections.get(source_id, (None, []))
            differences = []
            for old_index, old in enumerate(previous_boxes):
                for index, detection in enumerate(detections):
                    if old["class_id"] == detection["class_id"]:
                        continue
                    overlap = box_iou(old["bbox"], detection["bbox"])
                    if overlap >= 0.5:
                        differences.append({
                            "previous_frame": previous_frame,
                            "previous_detection_index": old_index,
                            "detection_index": index,
                            "previous_class_id": old["class_id"],
                            "class_id": detection["class_id"],
                            "iou": overlap,
                        })
            frame["detector_overlap_class_differences"] = differences
            prior_detections[source_id] = frame_number, detections

        tracking = frame["tracking"]
        if tracking is None:
            continue
        objects = tracking["objects"]
        tracking["input_output_box_comparison"] = compare_tracker_input(
            frame["nvdcf_input"]["detections"], objects
        )
        changes = []
        for obj in objects:
            track_id = obj["track_id"]
            if track_id is None:
                continue
            key = source_id, track_id
            previous = prior_tracks.get(key)
            if previous is not None:
                old_frame, old = previous
                if old["class_id"] != obj["class_id"]:
                    changes.append({
                        "track_id": track_id,
                        "previous_frame": old_frame,
                        "previous_class_id": old["class_id"],
                        "class_id": obj["class_id"],
                        "iou": box_iou(old["bbox"], obj["bbox"]),
                    })
            prior_tracks[key] = frame_number, obj
        tracking["observed_track_class_changes"] = changes
