from radar.db import Message
from radar.gate import gate_counts


def add(session, n, label, synthetic=False, tag=""):
    for i in range(n):
        session.add(Message(text_anonymized=f"{tag}{label}{synthetic}{i}", language="ru",
                            source_type="synthetic" if synthetic else "news", source_id="S",
                            is_synthetic=synthetic, final_label=label, dataset_version="t",
                            content_hash=f"{tag}{label}{synthetic}{i}"))
    session.commit()


def test_synthetic_messages_do_not_count(session):
    add(session, 500, "SUSPICIOUS_RECRUITMENT", synthetic=True)
    add(session, 500, "LEGITIMATE_JOB", synthetic=True)
    result = gate_counts(session)
    assert result["counts"] == {"SUSPICIOUS_RECRUITMENT": 0, "LEGITIMATE_JOB": 0, "OTHER": 0}
    assert result["go"] is False


def test_go_at_exactly_300_each(session):
    add(session, 300, "SUSPICIOUS_RECRUITMENT")
    add(session, 300, "LEGITIMATE_JOB")
    assert gate_counts(session)["go"] is True


def test_no_go_when_one_class_is_short(session):
    add(session, 299, "SUSPICIOUS_RECRUITMENT")
    add(session, 900, "LEGITIMATE_JOB")
    add(session, 50, "OTHER")
    result = gate_counts(session)
    assert result["go"] is False and result["counts"]["OTHER"] == 50
