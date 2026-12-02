from radar.ingest.csv_importer import import_csv
from radar.ingest.labelstudio_export import build_tasks
from tests.conftest import DEMO_CSV


def test_tasks_contain_only_anonymized_text(session, anonymizer):
    import_csv(DEMO_CSV, session, anonymizer, dataset_version="demo-v1")
    tasks = build_tasks(session, dataset_version="demo-v1")
    assert len(tasks) == 20
    first = tasks[0]["data"]
    assert set(first) == {"radar_id", "text_anonymized", "language"}  # no source hints
    assert "<HANDLE_" in first["text_anonymized"]
    assert all("demo_easy_money01" not in t["data"]["text_anonymized"] for t in tasks)


def test_only_unlabelled_filter(session, anonymizer):
    import_csv(DEMO_CSV, session, anonymizer, dataset_version="demo-v1")
    assert len(build_tasks(session, only_unlabelled=True)) == 20  # no final labels yet


def test_real_only_leaves_out_synthetic(session, anonymizer):
    import_csv(DEMO_CSV, session, anonymizer, dataset_version="demo-v1")  # all synthetic
    assert build_tasks(session, real_only=True) == []
