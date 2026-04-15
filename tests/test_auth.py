import os

from src import auth


def test_create_and_verify_user(tmp_path, monkeypatch):
    monkeypatch.setattr(auth, "USERS_FILE", tmp_path / "users.json")
    user = auth.create_user("alice", "s3cret", tenant_id="acme", roles=["viewer"])
    verified = auth.verify_credentials("alice", "s3cret")
    assert verified is not None
    assert verified.tenant_id == "acme"

    assert auth.verify_credentials("alice", "wrong") is None


def test_token_round_trip(tmp_path, monkeypatch):
    monkeypatch.setattr(auth, "USERS_FILE", tmp_path / "users.json")
    user = auth.create_user("bob", "pw", tenant_id="t1", roles=["admin"])
    token = auth.issue_token(user)
    parsed = auth.verify_token(token)
    assert parsed is not None
    assert parsed.username == "bob"
    assert parsed.tenant_id == "t1"
    assert "admin" in parsed.roles


def test_token_invalid_signature(tmp_path, monkeypatch):
    monkeypatch.setattr(auth, "USERS_FILE", tmp_path / "users.json")
    user = auth.create_user("c", "p")
    token = auth.issue_token(user)
    tampered = token[:-4] + "AAAA"
    assert auth.verify_token(tampered) is None
