import asyncio
from urllib.parse import parse_qs

import pytest

from pokax.common import ps_bridge as bridge
from pokax.singles_63.play import TEAMS


class Socket:
    def __init__(self, *frames):
        self.frames = iter(frames)
        self.sent = []
        self.closed = False

    async def recv_text(self, timeout):
        return next(self.frames, None)

    async def send_text(self, msg):
        self.sent.append(msg)

    async def close(self):
        self.closed = True


def bot(**kwargs):
    team = (TEAMS / "regmd_train/01_sun_zardy_offense.txt").read_text()
    return bridge.ShowdownServerBot("TestBot", lambda *_: 0, team, **kwargs)


def test_login_search_timer_rejoin(monkeypatch):
    challenges = []

    class Login:
        status = 200

        def __init__(self, host, timeout):
            assert host == "play.pokemonshowdown.com"

        def request(self, method, path, body, headers):
            assert (method, path) == ("POST", "/api/login")
            params = parse_qs(body)
            assert params["pass"] == ["a+b&c"]
            challenges.extend(params["challstr"])

        def getresponse(self):
            return self

        def read(self):
            return b']{"assertion":"signed"}'

        def close(self):
            pass

    user = "|updateuser| TestBot|1|1|{}"
    room = ">battle-test-1\n|init|battle\n|player|p1|TestBot|1\n|player|p2|Opponent|1"
    first = Socket("|challstr|1|abc", user, user, room)
    second = Socket(
        "|challstr|2|def",
        user,
        room + '\n|request|{"teamPreview":true,"rqid":42}\n|sentchoice|team 123',
        ">battle-test-1\n|win|TestBot",
        ">battle-test-2\n|player|p1|TestBot|1\n|tie|",
    )
    sockets = iter([first, second])

    async def connect(url, timeout):
        return next(sockets)

    async def sleep(delay):
        assert delay == 1

    async def inline(func, *args):
        return func(*args)

    monkeypatch.setattr(asyncio, "to_thread", inline)
    monkeypatch.setattr(bridge.http.client, "HTTPSConnection", Login)
    monkeypatch.setattr(bridge._AsyncWebSocketClient, "connect", connect)
    monkeypatch.setattr(asyncio, "sleep", sleep)
    client = bot(password="a+b&c", server_url="wss://example.invalid/showdown/websocket")
    results = asyncio.run(client.run(search=True, timer=True, reconnects=1, max_games=2))
    assert [r.won for r in results] == [True, None]
    assert challenges == ["1|abc", "2|def"]
    assert first.closed and second.closed
    for ws in (first, second):
        assert ws.sent[0] == "|/trn TestBot,0,signed"
        assert ws.sent.count("|/search gen9championsbssregmd") == 1
        assert ws.sent.count("battle-test-1|/timer on") == 1
        assert not any("/choose" in line or "a+b&c" in line for line in ws.sent)
    assert second.sent[1] == "|/join battle-test-1"
    assert second.sent.index("|/leave battle-test-1") < second.sent.index("|/search gen9championsbssregmd")


def test_reject_unsafe_or_conflicting_options():
    with pytest.raises(ValueError, match="wss"):
        bot(password="unused")
    with pytest.raises(ValueError, match="either"):
        asyncio.run(bot().run(challenge_user="Opponent", search=True))


def test_reconnect_exhaustion(monkeypatch):
    attempts = []

    async def connect(url, timeout):
        attempts.append(url)
        raise ConnectionError("offline")

    async def sleep(delay):
        pass

    monkeypatch.setattr(bridge._AsyncWebSocketClient, "connect", connect)
    monkeypatch.setattr(asyncio, "sleep", sleep)
    with pytest.raises(ConnectionError, match="offline"):
        asyncio.run(bot().run(reconnects=2))
    assert len(attempts) == 3


def test_queue_ping_pong_and_dead_peer():
    async def exercise():
        reader = asyncio.StreamReader()
        ws = bridge._AsyncWebSocketClient(reader, None)
        pings = []

        async def send(opcode, payload):
            pings.append(opcode)
            if len(pings) == 1:
                reader.feed_data(b"\x8a\x05pokax\x81\x02ok")

        ws._send_frame = send
        assert await ws.recv_text(timeout=0.01) == "ok"
        with pytest.raises(asyncio.TimeoutError):
            await ws.recv_text(timeout=0.01)
        assert pings == [9, 9]

    asyncio.run(exercise())


def test_noinit_requeues_rotates_and_logs(monkeypatch, tmp_path):
    user = "|updateuser| TestBot|1|1|{}"
    first = Socket(user, ">battle-old\n|player|p1|TestBot|1")
    second = Socket(
        user,
        ">battle-old\n|noinit|nonexistent",
        ">battle-old\n|noinit|nonexistent",
        ">battle-new\n|player|p1|TestBot|1\n|tie|",
    )
    sockets = iter([first, second])

    async def connect(url, timeout):
        return next(sockets)

    monkeypatch.setattr(bridge._AsyncWebSocketClient, "connect", connect)
    teams = [p.read_text() for p in sorted((TEAMS / "regmd_train").glob("*.txt"))[:2]]
    client = bridge.ShowdownServerBot("TestBot", lambda *_: 0, teams, log_dir=tmp_path)
    results = asyncio.run(client.run(search=True, reconnects=1))
    assert results[0].room_id == "battle-new"
    assert second.sent.count("|/search gen9championsbssregmd") == 1
    for ws, team in zip((first, second), teams):
        assert "|/utm " + bridge.pack_showdown_team(team) in ws.sent
    assert "|noinit|" in (tmp_path / "battle-old.log").read_text()
    assert (tmp_path / "battle-new.log").read_text() == ">battle-new\n|player|p1|TestBot|1\n|tie|\n"


def test_replay_uses_latest_history_and_excludes_requests(tmp_path):
    from scripts.verify_replays import _load_replay_source

    path = tmp_path / "battle-room.log"
    path.write_text(
        ">battle-room\n|init|battle\n|turn|1\n>battle-room\n|init|battle\n|turn|1\n"
        '|request|{"side":{}}\n|sentchoice|move 1\n>battle-room\n|win|TestBot\n'
    )
    assert _load_replay_source(path)[2] == ["|init|battle", "|turn|1", "|win|TestBot"]


def test_incoming_pm_challenge(monkeypatch):
    challenge = "|pm| Player| TestBot|/challenge gen9championsbssregmd|gen9championsbssregmd|||"
    ws = Socket(
        "|updateuser| TestBot|1|1|{}",
        "|pm| TestBot| Player|/challenge gen9championsbssregmd|",
        "|pm| Player| TestBot|/challenge gen9ou|",
        challenge,
        challenge,
        "|pm| Player| TestBot|/challenge",
        challenge,
        ">battle-gen9championsbssregmd-1\n|player|p1|TestBot|1\n|tie|",
    )

    async def connect(url, timeout):
        return ws

    ready = asyncio.Event()
    monkeypatch.setattr(bridge._AsyncWebSocketClient, "connect", connect)
    asyncio.run(bot().run(ready=ready))
    assert ready.is_set()
    assert [line for line in ws.sent if line.startswith("|/accept")] == ["|/accept player", "|/accept player"]


def test_room_log_hp_projection():
    from scripts.verify_replays import _public_hp

    assert (
        _public_hp("|switch|p2a: Rotom|Rotom-Wash, L50|75/157 brn") == "|switch|p2a: Rotom|Rotom-Wash, L50|47/100 brn"
    )
    assert _public_hp("|-damage|p1a: A|1/220") == "|-damage|p1a: A|1/100"
    assert _public_hp("|-sethp|p1a: A|40/200|p2a: B|101/200") == "|-sethp|p1a: A|20/100r|p2a: B|50/100g"
