from sackcount.counter import LineCounter, SimpleTracker, Track
from sackcount.geometry import CountLine

LINE = CountLine((100, 0), (100, 200))  # drawn top to bottom: left to right is "in"


def box_at(x, y=100, w=30, h=20):
    return (x - w / 2, y - h / 2, x + w / 2, y + h / 2)


def feed(counter, xs, tid=1, y=100, start=0):
    events = []
    for i, x in enumerate(xs):
        events += counter.update(start + i, (start + i) / 10, [Track(tid, box_at(x, y))])
    return events


def test_one_crossing_counts_once():
    c = LineCounter(LINE)
    ev = feed(c, range(40, 180, 8))
    assert [e.direction for e in ev] == ["in"]
    assert c.counts == {"in": 1, "out": 0, "net": 1, "total": 1}


def test_right_to_left_is_out():
    c = LineCounter(LINE)
    feed(c, range(180, 40, -8))
    assert c.counts["out"] == 1 and c.counts["net"] == -1


def test_jitter_on_the_line_is_not_counted():
    c = LineCounter(LINE, margin=6)
    feed(c, [60, 70, 80, 97, 103, 98, 104, 96, 102, 99])
    assert c.counts["total"] == 0


def test_jitter_after_crossing_does_not_add_counts():
    c = LineCounter(LINE, margin=6)
    feed(c, [60, 70, 80, 90, 120, 95, 121, 94, 125, 140])
    # in, then back across (out), then in again: net stays at one bag
    assert c.counts["net"] == 1


def test_bag_pulled_back_is_netted_out():
    c = LineCounter(LINE)
    feed(c, [50, 60, 70, 80, 130, 140, 150, 90, 70, 50])
    assert c.counts == {"in": 1, "out": 1, "net": 0, "total": 2}


def test_short_lived_track_is_ignored():
    c = LineCounter(LINE, min_hits=3)
    feed(c, [80, 120])
    assert c.counts["total"] == 0


def test_passing_beside_the_segment_is_not_counted():
    c = LineCounter(LINE)
    feed(c, range(40, 180, 8), y=320)  # below the end of the line
    assert c.counts["total"] == 0


def test_two_bags_side_by_side_count_twice():
    c = LineCounter(LINE)
    for i, x in enumerate(range(40, 180, 8)):
        c.update(i, i / 10, [Track(1, box_at(x, 50)), Track(2, box_at(x - 4, 150))])
    assert c.counts["in"] == 2


def test_fraction_line_scales_to_pixels():
    line = CountLine((0.5, 0.0), (0.5, 1.0)).to_pixels(640, 480)
    assert line.a == (320.0, 0.0) and line.b == (320.0, 480.0)


def test_simple_tracker_keeps_ids():
    t = SimpleTracker()
    ids = []
    for x in range(0, 100, 5):
        out = t.update([(box_at(x), 0.9, "sack"), (box_at(x, y=170), 0.8, "sack")])
        ids.append(sorted(tr.id for tr in out))
    assert all(i == ids[0] for i in ids)
    assert len(ids[0]) == 2


def test_simple_tracker_forgets_after_max_missed():
    t = SimpleTracker(max_missed=2)
    first = t.update([(box_at(50), 0.9, "sack")])[0].id
    for _ in range(4):
        t.update([])
    again = t.update([(box_at(50), 0.9, "sack")])[0].id
    assert again != first
