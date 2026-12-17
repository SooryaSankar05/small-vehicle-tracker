import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from evaluate import evaluate, metrics  # noqa: E402
from tracker import Params, Tracker  # noqa: E402

SIZE = 24  # px, a small two-wheeler


def scene(n=60, drift=(0.0, 0.0), miss_every=0, seed=0):
    """Bike A moves right, bike B moves left, they cross at frame ~30; bike C is parked.
    Each moves 36 px/frame = 1.5x its size (no box overlap between frames). Camera drifts by `drift` px/frame."""
    rng = np.random.default_rng(seed)
    frames = []
    for f in range(n):
        cam = np.array(drift) * f
        objs = {1: (100 + 36 * f, 300), 2: (100 + 36 * 60 - 36 * f, 312), 3: (640, 600)}
        dets, gt = [], []
        for gid, (x, y) in objs.items():
            x, y = x - cam[0], y - cam[1]
            if not (0 < x < 1280):
                continue
            gt.append([f + 1, gid, x - SIZE / 2, y - SIZE / 2, SIZE, SIZE, 1, 3, -1, -1])
            if miss_every and f % miss_every == 0 and gid == 1:
                continue
            jx, jy = rng.normal(0, 1.5, 2)
            dets.append([x - SIZE / 2 + jx, y - SIZE / 2 + jy, x + SIZE / 2 + jx, y + SIZE / 2 + jy, 0.8, 3])
        M = np.eye(3)
        M[:2, 2] = -np.array(drift)          # prev -> current: content shifts opposite to camera motion
        frames.append((np.array(dets).reshape(-1, 6), M, gt))
    return frames


def run(frames, association="mahalanobis", use_cmc=True, params=None):
    t = Tracker(params, association=association)
    rows = []

    def add(f, outputs):
        rows.extend([f, tid, x1, y1, x2 - x1, y2 - y1, s, c, -1, -1] for tid, (x1, y1, x2, y2), s, c in outputs)
    for dets, M, _ in frames:
        add(*t.step(dets, M if use_cmc else None))
    for f, outputs in t.flush():
        add(f, outputs)
    gt = np.array([g for *_, gts in frames for g in gts], float)
    return np.array(rows, float).reshape(-1, 10), gt


def ids_for(pred, gt, gid):
    """Predicted ids that overlap GT object `gid` (centre within half a box)."""
    out = set()
    for row in gt[gt[:, 1] == gid]:
        p = pred[pred[:, 0] == row[0]]
        d = np.hypot(p[:, 2] - row[2], p[:, 3] - row[3])
        out |= set(p[d < SIZE / 2, 1].astype(int))
    return out


def test_crossing_fast_bikes_keep_ids_and_parked_bike_is_ignored():
    pred, gt = run(scene(miss_every=7))
    assert len(ids_for(pred, gt, 1)) == 1, "bike A changed ID"
    assert len(ids_for(pred, gt, 2)) == 1, "bike B changed ID"
    assert ids_for(pred, gt, 3) == set(), "parked bike got a track"


def test_all_bikes_mode_also_tracks_the_parked_bike():
    pred, gt = run(scene(miss_every=7), params=Params(all_tracks=True))
    assert all(len(ids_for(pred, gt, g)) == 1 for g in (1, 2, 3)), "every bike should get exactly one ID"


def test_recovery_keeps_id_through_a_camera_motion_glitch():
    """One wrong camera-motion estimate shifts every prediction off its box (IoU < 0.1); recovery re-links it."""
    frames = scene()
    glitch = np.eye(3)
    glitch[0, 2] = 20.0                          # bogus 20 px pan on one frame; the parked bike is 24 px wide
    frames[30] = (frames[30][0], glitch, frames[30][2])
    ids = lambda p: ids_for(run(frames, "iou", params=p)[0], frames_gt(frames), 3)
    assert len(ids(Params(all_tracks=True))) == 1, "recovery should keep the parked bike's ID"
    assert len(ids(Params(all_tracks=True, recover_dist=0))) == 1, "re-joining alone should also give the old ID back"
    assert len(ids(Params(all_tracks=True, recover_dist=0, rejoin_frames=0))) == 2, "without both, a new ID starts"


def frames_gt(frames):
    return np.array([g for *_, gts in frames for g in gts], float)


def test_bike_hidden_behind_a_car_keeps_its_box_and_id():
    """Bike A loses its detections for 10 frames (> the 3-frame gap filling) while a car covers it."""
    hidden = range(15, 25)
    frames = []
    for f, (dets, M, gt) in enumerate(scene()):
        if f in hidden:
            dets = dets[np.abs((dets[:, 1] + dets[:, 3]) / 2 - 300) > 6]        # drop bike A (y=300), keep B (y=312)
        frames.append((dets, M, gt))
    car = np.array([[100 + 36 * 15 - 40, 270, 100 + 36 * 24 + 40, 330]], float)

    def track(occluders):
        t, rows = Tracker(association="mahalanobis"), []
        for f, (dets, M, _) in enumerate(frames):
            out_f, outs = t.step(dets, M, occluders=occluders if f in hidden else None)
            rows += [(out_f, tid, box) for tid, box, _, _ in outs]
        rows += [(f, tid, box) for f, outs in t.flush() for tid, box, _, _ in outs]
        a = [(f, tid) for f, tid, box in rows if abs((box[1] + box[3]) / 2 - 300) < 5]    # bike A, not B (y=312)
        return {f for f, _ in a}, {tid for _, tid in a}

    shown, ids = track(car)
    assert all(f + 1 in shown for f in hidden) and len(ids) == 1, "hidden bike should keep its box and its ID"
    shown, _ = track(None)
    assert not any(f + 1 in shown for f in range(17, 23)), "without the occluder the long gap is not filled"


def test_iou_association_fails_on_very_fast_targets():
    """IoU's known limit: at > 1 box-size per frame boxes never overlap, so it cannot confirm (Mahalanobis can)."""
    pred, gt = run(scene(), association="iou")
    assert len(ids_for(pred, gt, 1)) == 0


def test_missed_detections_are_filled_by_interpolation():
    """Thanks to the output lag, a frame whose detection was missed gets a box interpolated from both sides."""
    pred, gt = run(scene(miss_every=7))         # gap filling is independent of the association cost
    bike = gt[gt[:, 1] == 1]
    for f in (15, 22, 29):                       # frames where bike A's detection is dropped
        row, p = bike[bike[:, 0] == f][0], pred[pred[:, 0] == f]
        assert (np.hypot(p[:, 2] - row[2], p[:, 3] - row[3]) < SIZE / 2).any(), f"no box at missed frame {f}"


def test_camera_motion_compensation_keeps_parked_bike_parked():
    frames = scene(drift=(4.0, 1.0))
    pred, gt = run(frames)
    assert ids_for(pred, gt, 3) == set()
    pred_nocmc, _ = run(frames, use_cmc=False)
    assert ids_for(pred_nocmc, gt, 3), "without CMC the drifting parked bike should look like it moves"


def test_evaluator_perfect_and_switch():
    gt = np.array([[f, 1, 10 * f, 100, 20, 20, 1, 3, -1, -1] for f in range(1, 21)], float)
    empty = np.zeros((0, 10))
    m = metrics(evaluate(gt, gt.copy(), empty, {1}, 0.5))
    assert m["MOTA"] == 1 and m["IDF1"] == 1 and m["IDSW"] == 0
    swapped = gt.copy()
    swapped[10:, 1] = 2
    m = metrics(evaluate(gt, swapped, empty, {1}, 0.5))
    assert m["IDSW"] == 1 and m["IDF1"] == 0.5
    m = metrics(evaluate(gt, gt.copy(), empty, set(), 0.5))     # GT stationary -> predictions are don't-care
    assert m["FP"] == 0 and m["stationary_leaks"] == 1


def test_detector_drops_two_wheelers_inside_a_car():
    """A car headlight detected as a motorbike lies inside the car's box; a bike beside the car does not."""
    import pytest
    torch = pytest.importorskip("torch")
    pytest.importorskip("ultralytics")
    from detector import Detector
    d = Detector.__new__(Detector)                 # no weights needed for the geometric filter
    d.vehicle_conf, d.max_inside = 0.3, 0.6
    car = torch.tensor([[100., 100., 300., 200., 0.9, 2]])
    bikes = torch.tensor([[110., 120., 140., 160., 0.5, 3],    # headlight: fully inside the car
                          [280., 150., 330., 220., 0.5, 3]])   # bike passing the car: mostly outside
    kept = d._drop_inside_vehicles(bikes, car)
    assert len(kept) == 1 and kept[0, 0] == 280
    assert len(d._drop_inside_vehicles(bikes, car * torch.tensor([1, 1, 1, 1, 0.1, 1]))) == 2   # weak car: keep all



def test_idd_annotation_maps_to_visdrone_classes(tmp_path):
    from prepare_idd import parse
    x = tmp_path / "a.xml"
    x.write_text("<annotation><size><width>200</width><height>100</height></size>"
                 "<object><name>motorcycle</name><bndbox><xmin>10</xmin><ymin>20</ymin><xmax>30</xmax><ymax>60</ymax></bndbox></object>"
                 "<object><name>rider</name><bndbox><xmin>0</xmin><ymin>0</ymin><xmax>20</xmax><ymax>20</ymax></bndbox></object>"
                 "<object><name>traffic sign</name><bndbox><xmin>0</xmin><ymin>0</ymin><xmax>9</xmax><ymax>9</ymax></bndbox></object>"
                 "</annotation>")
    b = parse(x)
    assert [c for c, *_ in b] == [9, 1], "motorcycle -> motor (9), rider -> people (1), signs dropped"
    assert b[0][1:] == (0.1, 0.4, 0.1, 0.4)                     # centre x, y and size, normalised by image size


def test_early_start_keeps_a_flickering_new_bike():
    """A bike entering with confidence 0.5, 0.5, then 0.2 (below the 0.3 birth threshold) for three frames:
    by default the new track dies on the weak frames; with weak_tentative it survives and is confirmed sooner."""
    conf = [0.5, 0.5, 0.2, 0.2, 0.2] + [0.5] * 15
    def first_output(p):
        t, first = Tracker(p, association="iou"), None
        for f, c in enumerate(conf):
            x = 100 + 8 * f
            f_out, tracks = t.step(np.array([[x, 300, x + SIZE, 300 + SIZE, c, 3]]))
            if tracks and first is None:
                first = f_out
        return first
    base = first_output(Params(all_tracks=True))
    early = first_output(Params(all_tracks=True, weak_tentative=True))
    assert early is not None and base is not None and early < base


def test_set_param_parses_bools_and_rejects_bad_values():
    from run import set_param
    p = Params(all_tracks=True)
    set_param(p, "all_tracks=False")
    assert p.all_tracks is False
    set_param(p, "max_coast=10")
    assert p.max_coast == 10
    for bad in ("all_tracks=maybe", "max_coast=x", "report_coast=3"):
        with pytest.raises(ValueError):
            set_param(p, bad)


def test_frame_sampling_gives_10_fps():
    from run import source_frame
    old = lambda k, step: k * step + step - 1                 # previous integer-step sampling
    assert [source_frame(k, 10) for k in range(50)] == [old(k, 1) for k in range(50)]
    assert [source_frame(k, 30) for k in range(50)] == [old(k, 3) for k in range(50)]
    for fps in (24, 25):                                      # integer step 2 gave 12-12.5 FPS
        picked = [source_frame(k, fps) for k in range(100)]
        assert picked == sorted(set(picked))                  # increasing, no frame used twice
        assert sum(f < 10 * fps for f in picked) == 100       # 100 frames per 10 s of input


def test_evaluate_fails_when_no_prediction_matches(tmp_path):
    import subprocess
    (tmp_path / "seq_gt.txt").write_text("1,1,10,10,20,20,1,3,0,0\n")
    r = subprocess.run([sys.executable, str(Path(__file__).resolve().parents[1] / "evaluate.py"), "--data", str(tmp_path),
                        "--pred-dir", str(tmp_path), "--tag", "missing"], capture_output=True, text=True)
    assert r.returncode != 0 and "no predictions" in r.stderr and "MOTA" not in r.stdout


def test_one_box_drops_half_bike_inside_whole_bike_but_keeps_far_bike():
    torch = pytest.importorskip("torch")   # CI installs the tracker only, not the detector
    pytest.importorskip("ultralytics")
    from detector import Detector
    whole = [100, 100, 300, 250, 0.9, 1]
    half = [110, 120, 200, 245, 0.5, 2]        # ~38 % of the whole box's area, fully inside: same bicycle
    far = [250, 110, 270, 130, 0.6, 9]         # inside too, but tiny: a real bike behind the near one
    other = [400, 100, 500, 200, 0.8, 1]
    kept = Detector._drop_nested(torch.tensor([whole, half, far, other], dtype=torch.float32))
    assert kept[:, 4].tolist() == pytest.approx([0.9, 0.6, 0.8])
