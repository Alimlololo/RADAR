"""Bring Label Studio annotations back into SQLite (annotator_1, annotator_2, final_label).

Label Studio export (JSON): a list of tasks. Each task has our `radar_id` in `data` and a list of
`annotations`, one per person (`completed_by` = Label Studio user id, `result` = the chosen class).
User ids belong to the whole Label Studio server, not to a project, so one person has the same id
in every project.

Annotation is done in separate projects (docs/DECISIONS.md, D13): "Radar v1 - A" (annotator 1),
"Radar v1 - B" (annotator 2) and "Radar v1 - adj" (only the disagreements, adjudicator). Their
exports are imported TOGETHER, in one command; answers are joined by radar_id.

Rules:
  * annotator_1 / annotator_2 = the two annotators with the smallest user ids (the adjudicator,
    if given with --adjudicator, is not one of them). Their answers stay untouched: kappa is
    computed from them.
  * final_label = their common answer if they agree; if they disagree, the adjudicator's answer
    (--adjudicator USER_ID); if there is no adjudicator answer yet, final_label stays empty.
  * Skipped (cancelled) annotations are ignored. If one person answered twice, the last one counts.
  * Tasks without any answer are ignored (their labels in the database stay as they are).
  * A person must answer in ONE export only. If the same user id appears in two exports (someone
    labelled another person's project), the import stops with the task's radar_id: nothing is
    silently overwritten.
  * An export with only the adjudicator's answers, without A and B, is refused (it would wipe
    annotator_1/annotator_2).

Command line:
    python -m radar.ingest.labelstudio_import A.json B.json adj.json --adjudicator 3
    python -m radar.ingest.labelstudio_import one_project.json        (one project, two annotators)
"""

import argparse
import json
import sys
from pathlib import Path

from sqlalchemy.orm import Session

from radar.config import get_db_path
from radar.db import LABELS, Message, make_engine, make_session_factory


def _user_id(annotation: dict):
    user = annotation.get("completed_by")
    return user.get("id") if isinstance(user, dict) else user


def _chosen_label(annotation: dict) -> str | None:
    for item in annotation.get("result", []):
        if item.get("type") == "choices":
            choices = item["value"]["choices"]
            if len(choices) == 1 and choices[0] in LABELS:
                return choices[0]
    return None


def _answers_in_one_export(tasks: list[dict]) -> dict[int, dict]:
    """{radar_id: {user id: label}} for one export file."""
    answers: dict[int, dict] = {}
    for task in tasks:
        radar_id = task["data"]["radar_id"]
        per_user = {}
        for annotation in task.get("annotations", []):
            if annotation.get("was_cancelled"):
                continue
            label = _chosen_label(annotation)
            if label:
                per_user[_user_id(annotation)] = label  # the last answer of a person wins
        # A task nobody has answered yet is left out, so that exporting a half-done project
        # never wipes labels that are already in the database.
        if per_user:
            answers[radar_id] = per_user
    return answers


def parse_exports(exports: list[tuple[str, list[dict]]],
                  adjudicator: int | None = None) -> dict[int, dict]:
    """Join several exports [(file name, tasks), ...] by radar_id.

    Return {radar_id: {"annotator_1": ..., "annotator_2": ..., "final_label": ...}}."""
    answers: dict[int, dict] = {}  # radar_id -> {user id: label}, over all exports
    export_of_user: dict = {}  # user id -> name of the export where this person answered
    for name, tasks in exports:
        for radar_id, per_user in _answers_in_one_export(tasks).items():
            for user, label in per_user.items():
                first = export_of_user.setdefault(user, name)
                if first != name:
                    raise ValueError(f"task radar_id={radar_id}: user {user} answered both in "
                                     f"{first} and in {name}; each person works in one project")
                answers.setdefault(radar_id, {})[user] = label

    annotators = sorted({u for per_user in answers.values() for u in per_user if u != adjudicator})
    if answers and not annotators:
        raise ValueError("only adjudicator answers found: import the A and B exports in the "
                         "same command, together with the adjudicator's export")
    if len(annotators) > 2:
        raise ValueError(f"expected 2 annotators, found user ids {annotators}; "
                         "pass --adjudicator for the third person")
    first, second = (annotators + [None, None])[:2]

    result = {}
    for radar_id, per_user in answers.items():
        a1, a2 = per_user.get(first), per_user.get(second)
        final = None
        if a1 and a1 == a2:
            final = a1
        elif a1 and a2 and adjudicator is not None:
            final = per_user.get(adjudicator)
        result[radar_id] = {"annotator_1": a1, "annotator_2": a2, "final_label": final}
    return result


def parse_export(tasks: list[dict], adjudicator: int | None = None) -> dict[int, dict]:
    """One export only (one project where both annotators worked)."""
    return parse_exports([("export", tasks)], adjudicator)


def apply_annotations(session: Session, parsed: dict[int, dict]) -> dict:
    updated = unknown = 0
    for radar_id, values in parsed.items():
        message = session.get(Message, radar_id)
        if message is None:
            unknown += 1
            continue
        message.annotator_1 = values["annotator_1"]
        message.annotator_2 = values["annotator_2"]
        message.final_label = values["final_label"]
        updated += 1
    session.commit()
    pending = sum(1 for v in parsed.values() if v["annotator_1"] and v["annotator_2"]
                  and not v["final_label"])
    return {"updated": updated, "unknown_ids": unknown, "disagreements_without_final": pending}


def main() -> None:
    parser = argparse.ArgumentParser(description="Import Label Studio annotations into SQLite.")
    parser.add_argument("export_json", type=Path, nargs="+",
                        help="one or more Label Studio JSON exports (A, B, adjudicator)")
    parser.add_argument("--adjudicator", type=int, help="Label Studio user id of the third person")
    args = parser.parse_args()

    exports = [(path.name, json.loads(path.read_text(encoding="utf-8")))
               for path in args.export_json]
    session = make_session_factory(make_engine(get_db_path()))()
    try:
        summary = apply_annotations(session, parse_exports(exports, args.adjudicator))
    except ValueError as err:
        print(f"Import failed: {err}", file=sys.stderr)
        sys.exit(1)
    finally:
        session.close()
    print(summary)


if __name__ == "__main__":
    main()
