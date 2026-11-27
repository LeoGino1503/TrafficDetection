import numpy as np

from src.visualization.drawer import Drawer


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

    assert set(drawer.trails) == {7, 8}
    assert list(drawer.trails[7]["points"]) == [(20, 20), (30, 30)]
    assert list(drawer.trails[8]["points"]) == [(60, 60)]


def test_tracking_trail_can_be_disabled():
    drawer = Drawer(trail_enabled=False)
    drawer.draw(
        np.zeros((100, 100, 3), dtype=np.uint8),
        [(10, 10, 30, 30, 0.9, 2, 7)]
    )

    assert drawer.trails == {}
