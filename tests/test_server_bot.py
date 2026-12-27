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
