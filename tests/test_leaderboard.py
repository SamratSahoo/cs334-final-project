"""The Spells leaderboard: rounds' points and photos, kept on disk."""

import base64

import pytest
from fastapi.testclient import TestClient

from orchestra.app import create_app
from orchestra.config import Settings
from orchestra.leaderboard import Leaderboard

JPEG = b"\xff\xd8\xff\xe0" + b"\x00" * 64 + b"\xff\xd9"


@pytest.fixture
def client(tmp_path) -> TestClient:
    (tmp_path / "sounds").mkdir()
    app = create_app(Settings(), tmp_path / "sounds", tmp_path / "dist", persist=False,
                     leaderboard_dir=tmp_path / "board")
    with TestClient(app) as test_client:
        yield test_client


def entry(points, photo=JPEG, **more):
    body = {"points": points, "hoops": points, "mana": 40, "players": 2, "seconds": 120, **more}
    body["photo"] = base64.b64encode(photo).decode() if photo else None
    return body


def test_a_round_is_kept_with_its_photo_best_first(client, tmp_path):
    first = client.post("/api/leaderboard", json=entry(2)).json()
    client.post("/api/leaderboard", json=entry(5, photo=None))
    client.post("/api/leaderboard", json=entry(2))
    entries = client.get("/api/leaderboard").json()["entries"]
    assert [e["points"] for e in entries] == [5, 2, 2]
    # A tie goes to whoever got there first.
    assert entries[1]["id"] == first["id"]
    assert entries[0]["photo"] is False and entries[1]["photo"] is True
    photo = client.get(f"/api/leaderboard/{first['id']}/photo")
    assert photo.status_code == 200 and photo.content == JPEG
    assert photo.headers["content-type"] == "image/jpeg"
    assert client.get(f"/api/leaderboard/{entries[0]['id']}/photo").status_code == 404
    # On disk, so a restarted server still has them.
    again = Leaderboard(tmp_path / "board").entries()
    assert [e["points"] for e in again] == [5, 2, 2]


def test_an_entry_can_be_removed_with_its_photo(client, tmp_path):
    made = client.post("/api/leaderboard", json=entry(3)).json()
    assert (tmp_path / "board" / f"{made['id']}.jpg").exists()
    assert client.delete(f"/api/leaderboard/{made['id']}").status_code == 200
    assert client.get("/api/leaderboard").json()["entries"] == []
    assert not (tmp_path / "board" / f"{made['id']}.jpg").exists()
    assert client.delete(f"/api/leaderboard/{made['id']}").status_code == 404


def test_the_whole_board_can_be_cleared_with_its_photos(client, tmp_path):
    client.post("/api/leaderboard", json=entry(3))
    client.post("/api/leaderboard", json=entry(1, photo=None))
    client.post("/api/leaderboard", json=entry(7))
    assert len(list((tmp_path / "board").glob("*.jpg"))) == 2
    response = client.delete("/api/leaderboard")
    assert response.status_code == 200 and response.json() == {"cleared": 3}
    assert client.get("/api/leaderboard").json()["entries"] == []
    assert list((tmp_path / "board").glob("*.jpg")) == []
    # Still cleared after a restart, and clearing an empty board is fine.
    assert Leaderboard(tmp_path / "board").entries() == []
    assert client.delete("/api/leaderboard").json() == {"cleared": 0}
    # The board still takes new rounds afterwards.
    client.post("/api/leaderboard", json=entry(2))
    assert [e["points"] for e in client.get("/api/leaderboard").json()["entries"]] == [2]


def test_bad_entries_are_refused(client):
    assert client.post("/api/leaderboard", json=entry(-1)).status_code == 422
    assert client.post("/api/leaderboard", json=entry("lots")).status_code == 422
    assert client.post("/api/leaderboard", json=entry(1, photo=b"GIF89a not a jpeg")).status_code == 422
    assert client.post("/api/leaderboard", json={**entry(1), "photo": "%%%not base64"}).status_code == 422
    assert client.post("/api/leaderboard", content=b"[1, 2]", headers={"content-type": "application/json"}).status_code == 422
    assert client.get("/api/leaderboard").json()["entries"] == []


def test_other_sites_cannot_add_or_remove_entries(client):
    evil = {"origin": "https://evil.example"}
    assert client.post("/api/leaderboard", json=entry(9), headers=evil).status_code == 403
    made = client.post("/api/leaderboard", json=entry(1)).json()
    assert client.delete(f"/api/leaderboard/{made['id']}", headers=evil).status_code == 403
    assert client.delete("/api/leaderboard", headers=evil).status_code == 403
    assert len(client.get("/api/leaderboard").json()["entries"]) == 1


def test_photo_paths_cannot_leave_the_folder(client):
    assert client.get("/api/leaderboard/..%2F..%2Fsettings/photo").status_code == 404
    assert client.get("/api/leaderboard/a.b/photo").status_code == 404
