"""Group the 30 Multi-Illumination everett test scenes by tripod position and by view.

A scene of the dataset is one tripod setup photographed under 25 flash directions. Some
everett scenes were shot without moving the tripod (only the objects were exchanged),
some from a camera that was moved by a few percent of the frame, and all 30 lie in four
rooms. So the scenes are not 30 independent places. An evaluation that resamples everett
by cluster reads configs/multilum_everett_groups.json, which this script writes from the
input photographs and the dataset's meta.json alone (no metric, no score).

Three levels, from fine to coarse, each scene has one id per level:
  tripod  the camera did not move between the scenes of a group
  view    a group is a chain of scenes, each showing the same spot as the next from a
          camera moved by at most 8 % of the frame width, plus the pairs for which the
          photographs cannot decide this (grouped, see FORCED_LINKS)
  room    the room of the dataset's meta.json
Every tripod group lies inside one view group, every view group inside one room.

The rule
  1. One evenly lit grey image per scene: the mean of its 25 `dir_<i>_mip2.jpg`, resized to
     750 x 500 px (cv2.INTER_AREA).
  2. SIFT (2,500 features) on both images of a pair, ratio test 0.75, one homography by
     USAC_MAGSAC (3 px). `matches` = the matches that agree with the homography,
     `median_displacement_px` = the median distance between their two positions, in px of
     the 750 px wide image. All 435 pairs are tested.
  3. TRIPOD link: matches >= 20 and median_displacement_px <= 6.
     VIEW link:   matches >= 20 and median_displacement_px <= 60 (8 % of the width).
  4. Groups = connected components of the links of a level (a chain a-b, b-c is one
     group). A group is named by its first scene.
  5. `FORCED_LINKS` holds pairs that the rule does not link and that the photographs
     cannot decide; they are grouped, because a larger cluster is the conservative side
     for an interval. Each carries its reason and is written with source "by eye".

Second evidence, stored with every link and borderline pair, not part of the rule:
  scene_matches, scene_median_displacement_px
      the same measure with the two probe balls (chrome and grey, bounding boxes of
      meta.json) and their sticks masked out in both images. The balls stand in the
      scene, and the chrome ball mirrors the room behind the camera, so matches on it
      say where the ball stands, not where the camera stands. A link that holds with the
      balls masked rests on the scene itself.
  probe_shift_px
      the larger of the distances between the two chrome-ball centres and between the two
      grey-ball centres. Unmoved camera and unmoved balls give 0.
Pairs close to a threshold are written under `borderline` with the decision taken, so the
grouping can be judged without rerunning.

Usage (main venv, CPU, about two minutes):
  python scripts/build_multilum_everett_groups.py           # write the config
  python scripts/build_multilum_everett_groups.py --check   # rebuild, compare the grouping
                                                            # and the evidence, write nothing
  python scripts/build_multilum_everett_groups.py --sheet out.jpg   # also a contact sheet
Data resolves through GCONBENCH_DATA_ROOT.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path

import cv2
import numpy as np

from gconbench.utils.paths import data_root

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "configs" / "multilum_everett_groups.json"
DATE = "2026-11-16"

MIN_MATCHES = 20
MAX_DISP_PX = 6.0  # tripod level
VIEW_MAX_DISP_PX = 60.0  # view level, 8 % of the width
WIDTH_PX, HEIGHT_PX = 750, 500
CAPTURE_WIDTH_PX = 6000  # the bounding boxes of meta.json are in px of the original capture
N_DIRS = 25
SIFT_FEATURES = 2500
RATIO = 0.75
RANSAC_PX = 3.0
BALL_PAD_PX = 8  # margin around a ball's bounding box when it is masked out
# a pair is reported as borderline if it is no link of a level but within these wider
# limits (with or without the balls), or a rule link that only just passes
BORDER_MIN_MATCHES = 10
BORDER_MIN_SCENE_MATCHES = 8
BORDER_MAX_DISP_PX = {"tripod": 15.0, "view": VIEW_MAX_DISP_PX}
WEAK_LINK_MATCHES = 30
WEAK_LINK_DISP_PX = 4.0

# (level, scene a, scene b, reason): grouped although the rule does not link them
FORCED_LINKS: list[tuple[str, str, str, str]] = [
    (
        "view",
        "everett_kitchen4",
        "everett_kitchen5",
        "Same sink, faucet and dish rack at a similar framing by eye. All 15 matches lie on "
        "the chrome ball (it stands within 9 px of its place in the other scene); with the "
        "balls masked 8 matches remain at about 58 px, below the 20 the rule asks for. The "
        "photographs cannot decide whether this is one view, so the pair is grouped.",
    ),
    (
        "view",
        "everett_kitchen14",
        "everett_kitchen17",
        "Same crock pot on a kitchen counter. 10 of the 12 matches lie on the chrome ball "
        "(within 5 px of its place in the other scene); with the balls masked nothing "
        "consistent remains, and by eye the counter edge lies at another height of the "
        "frame. The photographs cannot decide whether this is the same spot from a "
        "slightly moved camera, so the pair is grouped.",
    ),
]
# (scene a, scene b): what the eye says about a borderline pair that stays unlinked
BORDERLINE_NOTES: dict[tuple[str, str], str] = {
    ("everett_lobby17", "everett_lobby18"): "matches on the chrome ball only; by eye another "
    "part of the wall (no ledge in lobby17), a different view",
    ("everett_lobby17", "everett_lobby19"): "matches on the chrome ball only; by eye another "
    "part of the wall, a different view",
    ("everett_lobby17", "everett_lobby20"): "matches on the chrome ball only; by eye the same "
    "golf bag, but about a quarter of the frame further right, a different view",
}


def is_link(matches: int, median_disp_px: float | None, max_disp_px: float = MAX_DISP_PX) -> bool:
    if median_disp_px is None or math.isnan(median_disp_px):
        return False
    return matches >= MIN_MATCHES and median_disp_px <= max_disp_px


def components(scenes: list[str], links: list[tuple[str, str]]) -> dict[str, str]:
    """scene -> the first (sorted) scene of its connected component."""
    parent = {s: s for s in scenes}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in links:
        ra, rb = find(a), find(b)  # KeyError on a scene that is not in the list
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    return {s: find(s) for s in scenes}


def mean_image(scene_dir: Path) -> np.ndarray:
    """The evenly lit grey image of a scene, HEIGHT_PX x WIDTH_PX, uint8."""
    acc = None
    for i in range(N_DIRS):
        img = cv2.imread(str(scene_dir / f"dir_{i}_mip2.jpg"), cv2.IMREAD_COLOR)
        if img is None:
            raise SystemExit(f"cannot read {scene_dir.name}/dir_{i}_mip2.jpg")
        acc = img.astype(np.float64) if acc is None else acc + img
    mean = np.clip(acc / N_DIRS, 0, 255).astype(np.uint8)
    small = cv2.resize(mean, (WIDTH_PX, HEIGHT_PX), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)


def features(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
    kp, desc = cv2.SIFT_create(nfeatures=SIFT_FEATURES).detectAndCompute(gray, None)
    return np.float32([k.pt for k in kp]).reshape(-1, 2), desc


def pair_evidence(fa, fb) -> tuple[int, float]:
    """(matches on one homography, their median displacement in px)."""
    (pa, da), (pb, db) = fa, fb
    if da is None or db is None or len(pa) < 8 or len(pb) < 8:
        return 0, float("nan")
    knn = cv2.BFMatcher(cv2.NORM_L2).knnMatch(da, db, k=2)
    good = [m[0] for m in knn if len(m) == 2 and m[0].distance < RATIO * m[1].distance]
    if len(good) < 8:
        return 0, float("nan")
    a = pa[[m.queryIdx for m in good]]
    b = pb[[m.trainIdx for m in good]]
    cv2.setRNGSeed(0)
    try:
        _, mask = cv2.findHomography(a, b, cv2.USAC_MAGSAC, RANSAC_PX)
    except cv2.error:
        mask = None
    if mask is None or not mask.any():
        return 0, float("nan")
    sel = mask.ravel().astype(bool)
    return int(sel.sum()), float(np.median(np.linalg.norm(a[sel] - b[sel], axis=1)))


def ball_boxes(meta: dict) -> list[tuple[float, float, float, float]]:
    """(x0, y0, x1, y1) of the chrome and the grey ball in px of the WIDTH_PX wide image."""
    s = WIDTH_PX / CAPTURE_WIDTH_PX
    out = []
    for name in ("chrome", "gray"):
        b = meta[name]["bounding_box"]
        out.append((b["x"] * s, b["y"] * s, (b["x"] + b["w"]) * s, (b["y"] + b["h"]) * s))
    return out


def outside_balls(feat, boxes: list[tuple[float, float, float, float]]):
    """The features that lie neither on a ball (box plus margin) nor on the stick below."""
    pts, desc = feat
    if desc is None:
        return feat
    keep = np.ones(len(pts), bool)
    for x0, y0, x1, _ in boxes:
        in_x = (pts[:, 0] >= x0 - BALL_PAD_PX) & (pts[:, 0] <= x1 + BALL_PAD_PX)
        keep &= ~(in_x & (pts[:, 1] >= y0 - BALL_PAD_PX))  # the ball and everything below it
    return pts[keep], desc[keep]


def probe_shift(ba, bb) -> float:
    centre = lambda box: np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])  # noqa: E731
    return float(max(np.linalg.norm(centre(x) - centre(y)) for x, y in zip(ba, bb, strict=True)))


def _round(d: float, n: int) -> float | None:
    return round(d, 2) if n else None


def _groups(scenes: list[str], ids: dict[str, str]) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {}
    for s in scenes:
        groups.setdefault(ids[s], []).append(s)
    return groups


def build(test_dir: Path) -> tuple[dict, dict[str, np.ndarray]]:
    scenes = sorted(p.name for p in test_dir.iterdir() if p.is_dir())
    rooms, balls = {}, {}
    for s in scenes:
        meta = json.loads((test_dir / s / "meta.json").read_text(encoding="utf-8"))
        if meta["building"] != "everett":
            raise SystemExit(f"{s}: building {meta['building']!r} in the everett test split")
        rooms[s] = meta["room"]
        balls[s] = ball_boxes(meta)
    images = {s: mean_image(test_dir / s) for s in scenes}
    feats = {s: features(images[s]) for s in scenes}

    def row(a: str, b: str) -> dict:
        n, d = pair_evidence(feats[a], feats[b])
        both = balls[a] + balls[b]
        ns, ds = pair_evidence(outside_balls(feats[a], both), outside_balls(feats[b], both))
        return {
            "a": a,
            "b": b,
            "matches": n,
            "median_displacement_px": _round(d, n),
            "scene_matches": ns,
            "scene_median_displacement_px": _round(ds, ns),
            "probe_shift_px": round(probe_shift(balls[a], balls[b]), 1),
        }

    limit = {"tripod": MAX_DISP_PX, "view": VIEW_MAX_DISP_PX}
    links: dict[str, list[dict]] = {"tripod": [], "view": []}
    near: dict[tuple[str, str], dict] = {}
    for a, b in itertools.combinations(scenes, 2):
        r = row(a, b)
        n, d = r["matches"], r["median_displacement_px"]
        ns, ds = r["scene_matches"], r["scene_median_displacement_px"]
        for level in ("tripod", "view"):
            if is_link(n, d, limit[level]):
                links[level].append({**r, "source": "rule"})
        if is_link(n, d) and (n < WEAK_LINK_MATCHES or d > WEAK_LINK_DISP_PX):
            near[(a, b)] = {**r, "decision": "tripod link by the rule, close to a threshold"}
        for level in ("tripod", "view"):  # the finer level names the pair
            if is_link(n, d, limit[level]) or (a, b) in near:
                continue
            close = d is not None and n >= BORDER_MIN_MATCHES and d <= BORDER_MAX_DISP_PX[level]
            close_scene = (
                ds is not None
                and ns >= BORDER_MIN_SCENE_MATCHES
                and ds <= BORDER_MAX_DISP_PX[level]
            )
            if close or close_scene:
                note = BORDERLINE_NOTES.get((a, b))
                near[(a, b)] = {
                    **r,
                    "decision": f"no {level} link by the rule" + (f": {note}" if note else ""),
                }
    for level, a, b, reason in FORCED_LINKS:
        a, b = sorted((a, b))
        if any((x["a"], x["b"]) == (a, b) for x in links[level]):
            raise SystemExit(f"forced {level} link {a} / {b} is already a link by the rule")
        forced = {**row(a, b), "source": "by eye", "reason": reason}
        links[level].append(forced)
        if level == "tripod" and not any((x["a"], x["b"]) == (a, b) for x in links["view"]):
            links["view"].append(forced)  # a tripod group lies inside a view group
        if (a, b) in near:
            near[(a, b)]["decision"] = f"no link by the rule, grouped by eye at the {level} level"

    ids = {level: components(scenes, [(x["a"], x["b"]) for x in links[level]]) for level in links}
    groups = {level: _groups(scenes, ids[level]) for level in links}
    for level, grp in groups.items():
        for name, lst in grp.items():
            if len({rooms[s] for s in lst}) != 1:
                raise SystemExit(f"{level} group {name} spans rooms: {lst}")
    for lst in groups["tripod"].values():
        if len({ids["view"][s] for s in lst}) != 1:
            raise SystemExit(f"tripod group {lst} is split over view groups")

    record = {
        "_doc": "Tripod position, view and room of each Multi-Illumination everett test "
        "scene, for evaluations that resample everett by cluster. Written by "
        "scripts/build_multilum_everett_groups.py from the input photographs and the "
        "dataset's meta.json alone. `scenes` maps a scene to its room, its tripod group "
        "(the camera did not move) and its view group (a chain of scenes, each showing "
        "the same spot as the next from a camera moved by at most 8 % of the frame width, "
        "plus the pairs the photographs cannot decide, source 'by eye'); a group is named "
        "by its first scene. `tripod_groups` and `view_groups` list the members; "
        "`tripod_links` and `view_links` are the pairs that make the groups (connected "
        "components); `borderline` are the pairs close to a threshold with the decision "
        "taken. From fine to coarse the clusters are tripod, view, room; the coarser one "
        "is the more conservative choice for an interval. Scenes of different view groups "
        "in one room can still show parts of the same furniture from another position.",
        "date": DATE,
        "rule": {
            "image": f"mean of the {N_DIRS} dir_<i>_mip2.jpg, {WIDTH_PX} x {HEIGHT_PX} px, grey",
            "image_width_px": WIDTH_PX,
            "matcher": f"SIFT ({SIFT_FEATURES} features), ratio test {RATIO}, homography by "
            f"USAC_MAGSAC ({RANSAC_PX} px)",
            "opencv": cv2.__version__,
            "min_matches": MIN_MATCHES,
            "max_median_displacement_px": MAX_DISP_PX,
            "view_max_median_displacement_px": VIEW_MAX_DISP_PX,
            "pairs_tested": len(scenes) * (len(scenes) - 1) // 2,
            "closure": "connected components of the links of a level",
            "scene_matches": "second evidence, not part of the rule: the same measure with "
            "the chrome and the grey probe ball and their sticks masked out in both images "
            f"(bounding boxes of meta.json plus {BALL_PAD_PX} px)",
            "probe_shift_px": "second evidence, not part of the rule: the larger of the "
            "distances between the two chrome-ball centres and between the two grey-ball "
            f"centres (meta.json), in px of the {WIDTH_PX} px wide image",
            "borderline_window": f"no link of a level, but matches >= {BORDER_MIN_MATCHES} "
            f"(or scene_matches >= {BORDER_MIN_SCENE_MATCHES}) at a displacement <= "
            f"{BORDER_MAX_DISP_PX['tripod']} px (tripod) or {BORDER_MAX_DISP_PX['view']} px "
            f"(view); or a tripod link with matches < {WEAK_LINK_MATCHES} or displacement > "
            f"{WEAK_LINK_DISP_PX} px",
        },
        "n_scenes": len(scenes),
        "n_tripod_groups": len(groups["tripod"]),
        "n_view_groups": len(groups["view"]),
        "n_rooms": len(set(rooms.values())),
        "scenes": {
            s: {"room": rooms[s], "tripod": ids["tripod"][s], "view": ids["view"][s]}
            for s in scenes
        },
        "tripod_groups": groups["tripod"],
        "view_groups": groups["view"],
        "tripod_links": links["tripod"],
        "view_links": links["view"],
        "borderline": [near[k] for k in sorted(near)],
    }
    return record, images


def contact_sheet(record: dict, images: dict[str, np.ndarray], path: Path) -> None:
    """All scenes, ordered by room, view and tripod group, labelled with their groups."""
    sc = record["scenes"]
    order = sorted(sc, key=lambda s: (sc[s]["room"], sc[s]["view"], sc[s]["tripod"], s))
    tw, th, lab, cols = 300, 200, 16, 6
    rows = math.ceil(len(order) / cols)
    sheet = np.full((rows * (th + lab), cols * tw), 255, np.uint8)
    for i, s in enumerate(order):
        y, x = (i // cols) * (th + lab), (i % cols) * tw
        sheet[y + lab : y + lab + th, x : x + tw] = cv2.resize(images[s], (tw, th))
        tag = s.removeprefix("everett_")
        if len(record["tripod_groups"][sc[s]["tripod"]]) > 1:
            tag += " T:" + sc[s]["tripod"].removeprefix("everett_")
        if len(record["view_groups"][sc[s]["view"]]) > 1:
            tag += " V:" + sc[s]["view"].removeprefix("everett_")
        cv2.putText(sheet, tag, (x + 3, y + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, 0, 1, cv2.LINE_AA)
    cv2.imwrite(str(path), sheet)


def _dump(obj: dict) -> str:
    return json.dumps(obj, indent=2, ensure_ascii=False) + "\n"


def _sizes(groups: dict[str, list[str]]) -> list[int]:
    return sorted((len(v) for v in groups.values()), reverse=True)


def _line(x: dict) -> str:
    return (
        f"{x['a']} / {x['b']}: {x['matches']} matches at {x['median_displacement_px']} px, "
        f"balls masked {x['scene_matches']} at {x['scene_median_displacement_px']} px, "
        f"probes {x['probe_shift_px']} px"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--check", action="store_true", help="compare with the file, write nothing")
    ap.add_argument("--sheet", type=Path, help="write a contact sheet of the 30 scenes")
    args = ap.parse_args()

    record, images = build(data_root() / "multilum" / "test")
    print(
        f"{record['n_scenes']} scenes, {record['n_tripod_groups']} tripod groups "
        f"{_sizes(record['tripod_groups'])}, {record['n_view_groups']} view groups "
        f"{_sizes(record['view_groups'])}, {record['n_rooms']} rooms"
    )
    for level in ("tripod", "view"):
        for x in record[f"{level}_links"]:
            print(f"  {level} link ({x['source']}) {_line(x)}")
    for x in record["borderline"]:
        print(f"  borderline {_line(x)}; {x['decision']}")
    if args.sheet:
        contact_sheet(record, images, args.sheet)
    if args.check:
        old = json.loads(OUT.read_text(encoding="utf-8"))
        if old["scenes"] != record["scenes"]:
            diff = sorted(
                s for s in record["scenes"] if old["scenes"].get(s) != record["scenes"][s]
            )
            raise SystemExit(f"grouping differs from {OUT.name} for {diff}")
        print("check: the grouping matches the committed file")
        drift = [k for k in ("tripod_links", "view_links", "borderline") if old[k] != record[k]]
        if drift or old["rule"] != record["rule"]:
            print(
                f"check: the evidence differs in {drift or ['rule']} (OpenCV here "
                f"{cv2.__version__}, file {old['rule'].get('opencv')}); the grouping is the same"
            )
        else:
            print("check: links, borderline pairs and rule are identical")
        return
    OUT.write_bytes(_dump(record).encode("utf-8"))  # LF on every platform
    print(f"wrote {OUT.relative_to(REPO).as_posix()}")


if __name__ == "__main__":
    main()
