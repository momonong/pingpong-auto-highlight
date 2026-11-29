"""Freeze a confirmed Drive listing and admit the entire cohort from private local copies."""

import hashlib
import json
import re
import sqlite3
import subprocess
from contextlib import closing
from pathlib import Path

from research.tt_cluster_distill import intake as local
from research.tt_highlights_v1.common import now, read, save


def cohort_identity(cohort: dict) -> str:
    fields = {key: cohort[key] for key in ("remote", "folder", "new", "previously_processed")}
    return hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()


def validate_cohort(cohort: dict) -> None:
    if not cohort["new"] or not cohort["previously_processed"]:
        raise ValueError("The confirmed new and historical cohorts must both be present.")
    if cohort["identity"] != cohort_identity(cohort):
        raise ValueError("Frozen Drive cohort checksum changed; intake must stop.")


def freeze(work: Path, previous: Path, remote: str, folder: str, count: int) -> dict:
    """The operator supplies the confirmed count once. Watching never expands that permission."""
    target = work / "cohort.json"
    if target.exists():
        cohort = read(target)
        validate_cohort(cohort)
        if (cohort["folder"], cohort["remote"], len(cohort["new"])) != (folder, remote, count):
            raise ValueError("The requested scope differs from this frozen batch.")
        return cohort
    rows = local.listing(remote, folder)
    if count < 1 or len(rows) != count:
        raise ValueError(f"Drive lists {len(rows)} recordings; expected the confirmed {count}.")
    new = []
    for file_id, row in sorted(rows.items()):
        checksum = row.get("Hashes", {}).get("md5", "")
        if not re.fullmatch("[0-9a-f]{32}", checksum) or row["Size"] <= 0:
            raise ValueError(f"Incomplete Drive revision for {row['Name']}")
        new.append({key: row[key] for key in ("Name", "Path", "Size", "ModTime", "Hashes")})
        new[-1]["ID"] = file_id
    historic = {}
    for path in sorted((previous / "waves").glob("*/plan.json")):
        for s in read(path)["sources"]:
            historic[s["video_id"]] = {
                k: s[k] for k in ("video_id", "video_path", "sha256", "md5", "size")
            }
    if not historic:
        raise ValueError("The comparison cohort is missing.")
    cohort = dict(
        remote=remote, folder=folder, new=new, previously_processed=list(historic.values())
    )
    cohort["identity"] = cohort_identity(cohort)
    cohort["confirmed_at"] = now()
    save(target, cohort)
    return cohort


def seed_receipts(work: Path, previous: Path) -> None:
    """Import prior readback. The local verifier still requires an identical stat signature."""
    if (work / "intake.sqlite").exists() or not (previous / "intake.sqlite").is_file():
        return
    source = sqlite3.connect((previous / "intake.sqlite").resolve().as_uri() + "?mode=ro", uri=True)
    dest = local.connect(work)
    try:
        with dest:
            for table in ("verified", "seen"):
                rows = source.execute(f"SELECT * FROM {table}")
                slots = ",".join("?" for _ in rows.description)
                dest.executemany(f"INSERT OR IGNORE INTO {table} VALUES ({slots})", rows)
    finally:
        source.close()
        dest.close()


def admit(
    work: Path, previous: Path, config: dict, cohort: dict, settle: int = 30
) -> tuple[dict, list]:
    """Staging a single file never dispatches a single-film wave."""
    seed_receipts(work, previous)
    inputs = [Path(s) for s in config["input_dirs"]]
    sync_root = previous if previous / "inbox" in [p.resolve() for p in inputs] else work
    stage = work / "inbox"
    stage.mkdir(parents=True, exist_ok=True, mode=0o700)
    state = local.scan(work, [*inputs, stage], settle=settle)
    ready = {(s["size"], s["md5"]): s for s in state["sources"]}
    errors = list(state["errors"])
    checked_new = []
    with closing(local.connect(work)) as db:
        for entry in cohort["new"]:
            signature = (entry["Size"], entry["Hashes"]["md5"])
            if signature not in ready:
                try:
                    matched = local.sync_listed_file(
                        db, sync_root, config.get("sync_from", []), entry, settle
                    )
                except (
                    ValueError,
                    OSError,
                    RuntimeError,
                    StopIteration,
                    subprocess.SubprocessError,
                ) as error:
                    errors.append({"source": entry["Name"], "reason": str(error)})
                else:
                    if matched:
                        ready[signature] = matched
            rec = ready.get(signature)
            if rec:
                rec.update(drive_file_id=entry["ID"], drive_revision=local.signature(entry))
            checked_new.append(
                {"name": entry["Name"], "size": entry["Size"], "verified": bool(rec)}
            )
    missing_old = [
        s["video_id"]
        for s in cohort["previously_processed"]
        if ready.get((s["size"], s["md5"]), {}).get("sha256") != s["sha256"]
    ]
    wanted = {(s["size"], s["md5"]) for s in cohort["previously_processed"]}
    wanted.update((e["Size"], e["Hashes"]["md5"]) for e in cohort["new"])
    sources = sorted((s for key, s in ready.items() if key in wanted), key=lambda s: s["video_id"])
    new_ok = sum(entry["verified"] for entry in checked_new)
    gate = dict(
        utc=now(),
        cohort_identity=cohort["identity"],
        new_total=len(checked_new),
        new_verified=new_ok,
        new=checked_new,
        historical_total=len(cohort["previously_processed"]),
        missing_historical=missing_old,
        distinct_sources=len(sources),
        pending=state["pending"],
        errors=errors,
        ready=new_ok == len(checked_new) and not missing_old,
    )
    save(work / "admission.json", gate)
    return gate, sources
