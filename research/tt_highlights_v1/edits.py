"""Trace the actual point backwards and forwards on the original source timeline."""

from .common import FPS, WORK, identity, read

EDGE_STAGES = tuple(f"cut_{side}_{n}" for n in (*range(1, 5), "fine") for side in ("start", "end"))
EDGE_STATUS = ["observed", "continues", "uncertain"]


def top_ten(rows):
    return sorted(
        rows, key=lambda r: (-r["highlight_score"], -r["confidence"], r["video_id"], r["chunk_id"])
    )[:10]


def edge_windows(stage, rows, chunks, earlier):
    _, side, attempt = stage.split("_")
    result = []
    for row in top_ten(rows):
        key = identity(row)
        original = chunks[key]
        limit = int(read(WORK / "media" / key[0] / "source.json")["duration"] * FPS)
        if attempt == "fine":
            prior = earlier.get(key)
            if not prior:
                continue
            lab = prior["label"]
            if lab["status"] == "observed":
                left, right = lab["frame_before_sec"], lab["frame_after_sec"]
                if right - left <= 1.4:
                    continue
                lo, hi = round((left - 0.7) * FPS), round((right + 0.7) * FPS) + 1
            elif lab["status"] == "uncertain":
                center = lab["same_play_sec"]
                if center is None:
                    center = row["precise_" + side + "_sec"]
                if center is None:
                    center = row["timestamps"][side]
                lo = round((center - (3.0 if side == "start" else 1.3)) * FPS)
                hi = lo + round(4.3 * FPS) + 1
            else:
                continue
            lo, hi = max(0, lo), min(limit, hi)
        elif attempt == "1":
            inner = max(
                original["start_frame"] + FPS,
                (original["start_frame"] + original["end_frame"]) // 2,
            )
            if side == "start":
                lo, hi = max(0, original["start_frame"] - 9 * FPS), inner + 1
            else:
                lo, hi = inner, min(limit, original["end_frame"] + 9 * FPS)
        else:
            prior = earlier.get(key)
            if not prior or prior["label"]["status"] != "continues":
                continue
            context = prior["chunk"]
            if side == "start":
                lo, hi = max(0, context["start_frame"] - 9 * FPS), context["start_frame"] + 2 * FPS
            else:
                lo, hi = context["end_frame"] - 2 * FPS, min(limit, context["end_frame"] + 9 * FPS)
            if lo == context["start_frame"] or hi == context["end_frame"]:
                continue
        if hi - lo < 12:
            continue
        result.append(
            dict(
                original,
                start_frame=lo,
                end_frame=hi,
                candidate_start_frame=original["start_frame"],
                candidate_end_frame=original["end_frame"],
            )
        )
    return result


def edit_decisions(rows, completed):
    output = []
    for rank, row in enumerate(top_ten(rows), 1):
        key = identity(row)
        src = read(WORK / "media" / key[0] / "source.json")
        sides = {}
        for side in ("start", "end"):
            chronological = [completed(s).get(key) for s in EDGE_STAGES if f"_{side}_" in s]
            receipts = [r for r in chronological if r]
            estimate = row["precise_" + side + "_sec"]
            edit_edge = estimate if estimate is not None else row["timestamps"][side]
            mode = "candidate_model" if estimate is not None else "candidate_window"
            bracket = None
            observations = []
            for r in receipts:
                lab = r["label"]
                observations.append(lab["observation"])
                if r["stage"].endswith("_fine") and bracket and lab["status"] != "observed":
                    continue
                if lab["status"] == "observed":
                    new_bracket = [lab["frame_before_sec"], lab["frame_after_sec"]]
                    if bracket and (new_bracket[1] < bracket[0] or new_bracket[0] > bracket[1]):
                        observations.append(
                            "兩次抽幀指出不同過渡位置，剪點採用涵蓋較廣的原過渡區。"
                        )
                        continue
                    bracket = new_bracket
                    estimate = round(sum(bracket) / 2, 4)
                    edit_edge = bracket[0 if side == "start" else 1]
                    mode = "observed_transition"
                elif lab["same_play_sec"] is not None:
                    point = lab["same_play_sec"]
                    edit_edge = min(edit_edge, point) if side == "start" else max(edit_edge, point)
                    if mode != "candidate_model" or edit_edge != estimate:
                        mode, estimate = "visible_action_boundary_uncertain", None
                if lab["status"] == "continues":
                    source_edge = (
                        r["chunk"]["start_frame"] / FPS
                        if side == "start"
                        else r["chunk"]["end_frame"] / FPS
                    )
                    edit_edge = (
                        min(edit_edge, source_edge)
                        if side == "start"
                        else max(edit_edge, source_edge)
                    )
                    mode, estimate = "continues_to_context_edge", None
            sides[side] = {
                "precise_sec": estimate,
                "edit_edge_sec": edit_edge,
                "source": mode,
                "transition_bracket_sec": bracket,
                "observations": observations,
                "request_ids": [r["request_id"] for r in receipts],
            }
        if sides["start"]["edit_edge_sec"] >= sides["end"]["edit_edge_sec"]:
            for side in sides:
                sides[side].update(
                    precise_sec=None,
                    edit_edge_sec=row["timestamps"][side],
                    source="candidate_window_after_conflicting_context",
                    transition_bracket_sec=None,
                )
        output.append(
            {
                "rank": rank,
                "video_id": key[0],
                "chunk_id": row["chunk_id"],
                "source_chunk_id": key[1],
                "candidate": row["timestamps"],
                "score": row["highlight_score"],
                "start": sides["start"],
                "end": sides["end"],
                "padding_sec": 0.85,
                "render_start_sec": round(max(0, sides["start"]["edit_edge_sec"] - 0.85), 4),
                "render_end_sec": round(
                    min(src["duration"], sides["end"]["edit_edge_sec"] + 0.85), 4
                ),
            }
        )
    return output
