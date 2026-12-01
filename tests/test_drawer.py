import numpy as np

from src.core.shared_data import SharedData
from src.visualization.drawer import Drawer
from src.visualization.trail_manager import TrailManager
from src.workers.draw_worker import DrawWorker


def current_trail(manager, track_id):
    return manager.get_current_trail(track_id)


def test_tracking_trail_keeps_points_per_track_id():
    drawer = Drawer(trail_length=5)
    frame = np.zeros((100, 100, 3), dtype=np.uint8)

    drawer.draw(
        frame,
        [(10, 10, 30, 30, 0.9, 2, 7)]
    )
    drawer.draw(
        frame,
        [(20, 20, 40, 40, 0.9, 2, 7),
         (50, 50, 70, 70, 0.9, 2, 8)]
    )

    assert {
        trail["track_id"] for trail in drawer.trails.values()
    } == {7, 8}
    assert list(current_trail(drawer.trail_manager, 7)["points"]) == [
        (20, 20), (30, 30)
    ]
    assert list(current_trail(drawer.trail_manager, 8)["points"]) == [
        (60, 60)
    ]


def test_tracking_trail_can_be_disabled():
    drawer = Drawer(trail_enabled=False)
    drawer.draw(
        np.zeros((100, 100, 3), dtype=np.uint8),
        [(10, 10, 30, 30, 0.9, 2, 7)]
    )

    assert drawer.trails == {}


def test_trail_remains_visible_during_temporary_detection_gap():
    drawer = Drawer()
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    drawer.draw(frame, [(10, 10, 30, 30, 0.9, 2, 7)])
    drawer.draw(frame, [(20, 10, 40, 30, 0.9, 2, 7)])

    gap_frame = drawer.draw(np.zeros_like(frame), [])

    assert current_trail(drawer.trail_manager, 7) is not None
    assert np.any(gap_frame)


def test_occluded_id_loses_its_trail_on_the_third_inference_result():
    drawer = Drawer()
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    drawer.draw(frame.copy(), [(25, 30, 45, 50, 0.9, 3, 7)])
    drawer.draw(frame.copy(), [(40, 30, 60, 50, 0.9, 3, 7)])
    # A box without an ID counts as a miss, even if the detector still sees it.
    for _ in range(2):
        drawer.draw(frame.copy(), [(40, 30, 60, 50, 0.9, 3)])
        assert current_trail(drawer.trail_manager, 7) is not None

    assert not np.any(drawer.draw(frame.copy(), []))
    assert current_trail(drawer.trail_manager, 7) is None


def test_skipped_renders_still_count_three_inference_results_without_an_id():
    shared = SharedData()
    worker = DrawWorker(shared)
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    worker.drawer.draw(frame.copy(), [(25, 30, 45, 50, 0.9, 3, 7)])
    worker.drawer.draw(frame.copy(), [(40, 30, 60, 50, 0.9, 3, 7)])
    old_trail = current_trail(worker.drawer.trail_manager, 7)

    detections = [(45, 30, 65, 50, 0.9, 3, 7)]
    shared.result_frame = frame
    shared.result_id = 40
    shared.detections = detections
    shared.pending_trail_updates.extend(
        (frame.shape, rows) for rows in ([], [], [], detections)
    )
    render = worker.drawer.draw

    def draw_latest(frame, rows):
        shared.running = False
        return render(frame, rows)

    worker.drawer.draw = draw_latest
    worker._run()

    fresh_trail = current_trail(worker.drawer.trail_manager, 7)
    assert fresh_trail["generation"] != old_trail["generation"]
    assert list(fresh_trail["points"]) == [(55, 40)]


def test_trail_is_deleted_after_confirmed_screen_exit():
    drawer = Drawer(
        screen_margin=20,
        outside_confirm_frames=3,
        max_points_per_track=10
    )
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    drawer.draw(frame, [(10, 10, 30, 30, 0.9, 2, 7)])

    for _ in range(3):
        drawer.draw(frame, [(125, 10, 145, 30, 0.9, 2, 7)])

    assert current_trail(drawer.trail_manager, 7) is None
    drawer.draw(frame, [(125, 10, 145, 30, 0.9, 2, 7)])
    assert current_trail(drawer.trail_manager, 7) is None


def test_trail_disappears_when_clipped_object_moves_offscreen():
    boxes_by_edge = (
        ((28, 40, 58, 60), (0, 40, 28, 60)),
        ((42, 40, 72, 60), (72, 40, 99, 60)),
        ((40, 28, 60, 58), (40, 0, 60, 28)),
        ((40, 42, 60, 72), (40, 72, 60, 99)),
    )
    blank = np.zeros((100, 100, 3), dtype=np.uint8)
    for before, at_edge in boxes_by_edge:
        drawer = Drawer(screen_margin=0, outside_confirm_frames=3)
        for box in (before, at_edge):
            drawer.draw(blank.copy(), [(*box, 0.9, 3, 7)])
        for _ in range(2):
            assert np.any(drawer.draw(blank.copy(), []))

        assert not np.any(drawer.draw(blank.copy(), []))
        assert current_trail(drawer.trail_manager, 7) is None
        drawer.draw(blank.copy(), [(*before, 0.9, 3, 7)])
        assert len(current_trail(drawer.trail_manager, 7)["points"]) == 1


def test_track_seen_again_on_exit_confirmation_frame_keeps_trail():
    drawer = Drawer(outside_confirm_frames=3)
    blank = np.zeros((100, 100, 3), dtype=np.uint8)
    at_edge = (72, 40, 99, 60, 0.9, 3, 7)
    drawer.draw(blank.copy(), [(42, 40, 72, 60, 0.9, 3, 7)])
    drawer.draw(blank.copy(), [at_edge])
    original = current_trail(drawer.trail_manager, 7)
    for _ in range(2):
        drawer.draw(blank.copy(), [])
    drawer.draw(blank.copy(), [at_edge])
    assert current_trail(drawer.trail_manager, 7) is original
    # The observation resets the consecutive miss count.
    for _ in range(2):
        drawer.draw(blank.copy(), [])
    assert current_trail(drawer.trail_manager, 7) is original


def test_trail_inside_screen_survives_many_detected_updates():
    manager = TrailManager(
        max_points_per_track=20,
        min_point_distance=5,
        adaptive_sampling=False,
        screen_margin=20
    )
    for frame_number in range(1, 1001):
        x = frame_number * 5
        manager.update(
            7, (x, 20, x + 20, 40), 2,
            frame_width=10000, frame_height=100, frame_number=frame_number
        )

    assert current_trail(manager, 7) is not None
    assert len(current_trail(manager, 7)["points"]) == 20


def test_short_outside_period_does_not_confirm_exit():
    manager = TrailManager(outside_confirm_frames=3, screen_margin=20)
    manager.update(7, (10, 10, 30, 30), 2, 100, 100, 1)
    manager.update(7, (125, 10, 145, 30), 2, 100, 100, 2)
    manager.update(7, (125, 10, 145, 30), 2, 100, 100, 3)

    assert current_trail(manager, 7) is not None


def test_returning_inside_resets_outside_confirmation():
    manager = TrailManager(outside_confirm_frames=3, screen_margin=20)
    manager.update(7, (10, 10, 30, 30), 2, 100, 100, 1)
    manager.update(7, (125, 10, 145, 30), 2, 100, 100, 2)
    manager.update(7, (20, 10, 40, 30), 2, 100, 100, 3)
    manager.update(7, (125, 10, 145, 30), 2, 100, 100, 4)

    assert current_trail(manager, 7)["outside_count"] == 1


def test_missing_update_breaks_consecutive_outside_confirmation():
    manager = TrailManager(outside_confirm_frames=3, screen_margin=20)
    manager.update(7, (10, 10, 30, 30), 2, 100, 100, 1)
    manager.update(7, (125, 10, 145, 30), 2, 100, 100, 2)
    manager.prune(3)
    manager.update(7, (125, 10, 145, 30), 2, 100, 100, 4)

    assert current_trail(manager, 7)["outside_count"] == 1


def test_screen_margin_keeps_boundary_track_inside():
    manager = TrailManager(screen_margin=20, outside_confirm_frames=2)
    for frame_number in range(1, 5):
        manager.update(
            7, (-18, 20, 5, 40), 2, 100, 100, frame_number
        )

    assert current_trail(manager, 7) is not None
    assert current_trail(manager, 7)["outside_count"] == 0


def test_lost_trail_expires_after_configured_retention():
    manager = TrailManager(lost_retention_frames=2)
    manager.update(7, (10, 10, 30, 30), 2, 100, 100, 1)
    manager.prune(2)
    assert current_trail(manager, 7) is not None
    manager.prune(3)

    assert current_trail(manager, 7) is None
    manager.update(7, (50, 10, 70, 30), 2, 100, 100, 3)
    assert list(current_trail(manager, 7)["points"]) == [(60, 20)]


def test_movement_below_minimum_distance_is_decimated():
    manager = TrailManager(
        min_point_distance=5,
        adaptive_sampling=False
    )
    for frame_number, x in enumerate((10, 13, 14, 16), start=1):
        manager.update(
            7, (x, 10, x, 10), 2, 100, 100, frame_number
        )

    assert list(current_trail(manager, 7)["points"]) == [(10, 10), (16, 10)]


def test_continuous_movement_keeps_trail_memory_bounded():
    manager = TrailManager(
        max_points_per_track=12,
        min_point_distance=5,
        adaptive_sampling=False
    )
    for frame_number in range(1, 5001):
        x = frame_number * 10
        manager.update(
            7, (x, 10, x, 10), 2,
            frame_width=100000, frame_height=100, frame_number=frame_number
        )

    points = current_trail(manager, 7)["points"]
    assert len(points) == 12
    assert points[0][0] > 10


def test_track_id_change_does_not_transfer_trail_points():
    manager = TrailManager()
    manager.update(7, (10, 10, 30, 30), 2, 100, 100, 1)
    manager.update(8, (50, 50, 70, 70), 2, 100, 100, 2)

    assert list(current_trail(manager, 7)["points"]) == [(20, 20)]
    assert list(current_trail(manager, 8)["points"]) == [(60, 60)]


def test_multiple_tracks_keep_independent_bounded_histories():
    manager = TrailManager(max_points_per_track=2, adaptive_sampling=False)
    for frame_number in range(1, 4):
        manager.update(
            7, (frame_number * 10, 10, frame_number * 10, 10), 2,
            100, 100, frame_number
        )
        manager.update(
            8, (frame_number * 10, 50, frame_number * 10, 50), 3,
            100, 100, frame_number
        )

    assert list(current_trail(manager, 7)["points"]) == [(20, 10), (30, 10)]
    assert list(current_trail(manager, 8)["points"]) == [(20, 50), (30, 50)]
    assert current_trail(manager, 7)["class_id"] != (
        current_trail(manager, 8)["class_id"]
    )


def test_same_class_detection_continues_same_generation():
    manager = TrailManager(adaptive_sampling=False)
    manager.update(7, (10, 10, 30, 30), 2, 100, 100, 1)
    first_key = next(iter(manager.trails))
    manager.update(7, (20, 10, 40, 30), 2, 100, 100, 2)

    trail = current_trail(manager, 7)
    assert next(iter(manager.trails)) == first_key
    assert trail["class_id"] == 2
    assert list(trail["points"]) == [(20, 20), (30, 20)]


def test_class_mismatch_does_not_append_or_overwrite_before_confirmation():
    manager = TrailManager(class_change_confirm_frames=3)
    manager.update(7, (10, 10, 30, 30), 2, 100, 100, 1)
    original = current_trail(manager, 7)
    original_key = next(iter(manager.trails))
    manager.update(7, (20, 10, 40, 30), 7, 100, 100, 2)
    manager.update(7, (30, 10, 50, 30), 7, 100, 100, 3)

    assert original["class_id"] == 2
    assert original["state"] == "class_mismatch"
    assert list(original["points"]) == [(20, 20)]
    assert original_key in manager.trails

    manager.update(7, (40, 10, 60, 30), 7, 100, 100, 4)
    replacement = current_trail(manager, 7)
    assert replacement["class_id"] == 7
    assert replacement["generation"] != original["generation"]
    assert list(replacement["points"]) == [(50, 20)]
    assert original_key not in manager.trails


def test_motorcycle_near_car_uses_independent_trail():
    manager = TrailManager()
    manager.update(7, (20, 20, 40, 40), 2, 100, 100, 1)
    manager.update(8, (20, 20, 40, 40), 3, 100, 100, 1)

    car = current_trail(manager, 7)
    motorcycle = current_trail(manager, 8)
    assert car["class_id"] == 2
    assert motorcycle["class_id"] == 3
    assert car["generation"] != motorcycle["generation"]
    assert list(car["points"]) == list(motorcycle["points"])


def test_crossing_classes_keep_independent_trajectories():
    manager = TrailManager(
        adaptive_sampling=False,
        max_sampling_distance=200
    )
    manager.update(7, (0, 10, 0, 10), 2, 100, 100, 1)
    manager.update(8, (100, 90, 100, 90), 7, 100, 100, 1)
    manager.update(7, (100, 10, 100, 10), 2, 100, 100, 2)
    manager.update(8, (0, 90, 0, 90), 7, 100, 100, 2)

    assert list(current_trail(manager, 7)["points"]) == [(0, 10), (100, 10)]
    assert list(current_trail(manager, 8)["points"]) == [(100, 90), (0, 90)]
    assert current_trail(manager, 7)["class_id"] == 2
    assert current_trail(manager, 8)["class_id"] == 7


def test_lost_car_and_new_truck_keep_separate_trails():
    manager = TrailManager()
    manager.update(7, (10, 10, 30, 30), 2, 100, 100, 1)
    manager.prune(2)
    manager.update(8, (10, 10, 30, 30), 7, 100, 100, 2)

    car = current_trail(manager, 7)
    truck = current_trail(manager, 8)
    assert car["state"] == "lost"
    assert car["class_id"] == 2
    assert truck["class_id"] == 7
    assert car["generation"] != truck["generation"]
    assert list(car["points"]) == [(20, 20)]
    assert list(truck["points"]) == [(20, 20)]


def test_track_id_reuse_after_cleanup_starts_new_generation():
    manager = TrailManager(lost_retention_frames=2)
    manager.update(7, (10, 10, 30, 30), 2, 100, 100, 1)
    old = current_trail(manager, 7)
    manager.prune(4)
    manager.update(7, (50, 10, 70, 30), 2, 100, 100, 4)
    new = current_trail(manager, 7)

    assert old["generation"] != new["generation"]
    assert list(new["points"]) == [(60, 20)]


def test_temporary_wrong_class_prediction_does_not_change_trail():
    manager = TrailManager(class_change_confirm_frames=3)
    manager.update(7, (10, 10, 30, 30), 2, 100, 100, 1)
    manager.update(7, (30, 10, 50, 30), 7, 100, 100, 2)
    manager.update(7, (20, 10, 40, 30), 2, 100, 100, 3)

    trail = current_trail(manager, 7)
    assert trail["class_id"] == 2
    assert trail["pending_class_id"] is None
    assert len(manager.trails) == 1
    assert list(trail["points"]) == [(20, 20), (30, 20)]


def test_confirmed_class_change_starts_separate_generation():
    manager = TrailManager(
        class_change_confirm_frames=2,
        allow_class_change=True
    )
    manager.update(7, (10, 10, 30, 30), 2, 100, 100, 1)
    original = current_trail(manager, 7)
    original_key = next(iter(manager.trails))
    manager.update(7, (30, 10, 50, 30), 7, 100, 100, 2)
    manager.update(7, (40, 10, 60, 30), 7, 100, 100, 3)
    replacement = current_trail(manager, 7)

    assert original_key in manager.trails
    assert original["state"] == "superseded"
    assert original["class_id"] == 2
    assert replacement["class_id"] == 7
    assert replacement["generation"] != original["generation"]
    assert list(original["points"]) == [(20, 20)]
    assert list(replacement["points"]) == [(50, 20)]


def test_mismatched_current_class_does_not_render_old_trail(monkeypatch):
    drawer = Drawer(class_change_confirm_frames=3)
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    drawer.draw(frame, [(10, 10, 30, 30, 0.9, 2, 7)])
    drawer.draw(frame, [(20, 10, 40, 30, 0.9, 2, 7)])
    line_calls = []
    monkeypatch.setattr(
        "src.visualization.drawer.cv2.line",
        lambda *args, **kwargs: line_calls.append(args)
    )

    drawer.draw(
        np.zeros_like(frame),
        [(30, 10, 50, 30, 0.9, 7, 7)]
    )

    assert line_calls == []
