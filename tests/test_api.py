def test_health(loaded_client):
    r = loaded_client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["database"] == "ok"
    assert body["messages"] == 20


def test_messages_pagination(loaded_client):
    r = loaded_client.get("/messages", params={"page": 1, "page_size": 5})
    body = r.json()
    assert r.status_code == 200
    assert body["total"] == 20
    assert len(body["items"]) == 5
    assert [m["id"] for m in body["items"]] == [1, 2, 3, 4, 5]

    last = loaded_client.get("/messages", params={"page": 4, "page_size": 5}).json()
    assert [m["id"] for m in last["items"]] == [16, 17, 18, 19, 20]


def test_messages_are_anonymized(loaded_client):
    items = loaded_client.get("/messages", params={"page_size": 100}).json()["items"]
    for m in items:
        assert "@" not in m["text_anonymized"].replace("<", "")  # no raw handles/emails
        assert m["source_id"].startswith("SRC_")
        assert "example" not in m["text_anonymized"]


def test_messages_filters(loaded_client):
    body = loaded_client.get("/messages", params={"label": "SUSPICIOUS_RECRUITMENT"}).json()
    assert body["total"] == 8
    assert all(m["label"] == "SUSPICIOUS_RECRUITMENT" for m in body["items"])

    kk = loaded_client.get("/messages", params={"language": "kk"}).json()
    assert kk["total"] > 0
    assert all(m["language"] == "kk" for m in kk["items"])

    none = loaded_client.get("/messages", params={"is_synthetic": "false"}).json()
    assert none["total"] == 0


def test_structured_validation_error(loaded_client):
    r = loaded_client.get("/messages", params={"page_size": 1000, "label": "SCAM"})
    assert r.status_code == 422
    err = r.json()["error"]
    assert err["code"] == "validation_error"
    fields = {d["field"] for d in err["details"]}
    assert fields == {"query.page_size", "query.label"}


def test_unknown_route_is_structured_404(loaded_client):
    r = loaded_client.get("/nope")
    assert r.status_code == 404
    assert r.json()["error"]["code"] == "http_404"
