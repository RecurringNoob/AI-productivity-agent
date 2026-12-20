"""CodeforcesProvider / LeetCodeProvider against faked HTTP (no network)."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import httpx

from src.tools.contests import CodeforcesProvider, LeetCodeProvider

NOW = datetime.now(timezone.utc)


def transport(handler):
    return httpx.MockTransport(handler)


def ts(delta_hours: float) -> int:
    return int((NOW + timedelta(hours=delta_hours)).timestamp())


class TestCodeforces:
    def _payload(self):
        return {
            "status": "OK",
            "result": [
                {"id": 3, "name": "Late", "phase": "BEFORE", "startTimeSeconds": ts(48), "durationSeconds": 7200},
                {"id": 1, "name": "Soon", "phase": "BEFORE", "startTimeSeconds": ts(2), "durationSeconds": 10800},
                {"id": 2, "name": "Finished", "phase": "FINISHED", "startTimeSeconds": ts(-5), "durationSeconds": 7200},
                {"id": 4, "name": "Running", "phase": "CODING", "startTimeSeconds": ts(-1), "durationSeconds": 7200},
                {"id": 5, "name": "No start", "phase": "BEFORE"},
                {"id": 6, "name": "Default length", "phase": "BEFORE", "startTimeSeconds": ts(24)},
            ],
        }

    async def test_filters_sorts_and_maps_fields(self):
        p = CodeforcesProvider(transport(lambda r: httpx.Response(200, json=self._payload())))
        got = await p.fetch(10)

        assert [c.title for c in got] == ["Soon", "Default length", "Late"]
        soon = got[0]
        assert soon.provider == "codeforces" and soon.external_id == "codeforces-1"
        assert soon.end - soon.start == timedelta(hours=3)
        assert got[1].end - got[1].start == timedelta(hours=2)  # default when API omits duration
        assert all(c.start.tzinfo is not None for c in got)

    async def test_respects_limit(self):
        p = CodeforcesProvider(transport(lambda r: httpx.Response(200, json=self._payload())))
        assert [c.title for c in await p.fetch(1)] == ["Soon"]

    async def test_non_ok_status_returns_empty(self):
        p = CodeforcesProvider(transport(lambda r: httpx.Response(200, json={"status": "FAILED"})))
        assert await p.fetch(5) == []

    async def test_http_error_returns_empty_instead_of_raising(self):
        p = CodeforcesProvider(transport(lambda r: httpx.Response(503)))
        assert await p.fetch(5) == []

    async def test_network_failure_returns_empty(self):
        def boom(request):
            raise httpx.ConnectTimeout("slow", request=request)

        assert await CodeforcesProvider(transport(boom)).fetch(5) == []

    async def test_malformed_json_returns_empty(self):
        p = CodeforcesProvider(transport(lambda r: httpx.Response(200, content=b"<html>nope")))
        assert await p.fetch(5) == []


class TestLeetCode:
    def _payload(self):
        return {
            "data": {
                "allContests": [
                    {"title": "Weekly 2", "titleSlug": "weekly-2", "startTime": ts(72), "duration": 5400},
                    {"title": "Weekly 1", "titleSlug": "weekly-1", "startTime": ts(5), "duration": 5400},
                    {"title": "Old", "titleSlug": "old", "startTime": ts(-100), "duration": 5400},
                    {"title": "No Slug", "startTime": ts(10), "duration": 3600},
                ]
            }
        }

    async def test_filters_past_sorts_and_builds_ids(self):
        p = LeetCodeProvider(transport(lambda r: httpx.Response(200, json=self._payload())))
        got = await p.fetch(10)

        assert [c.title for c in got] == ["Weekly 1", "No Slug", "Weekly 2"]
        assert got[0].external_id == "leetcode-weekly-1" and got[0].provider == "leetcode"
        assert got[1].external_id == "leetcode-no-slug"  # slug derived from title
        assert got[0].end - got[0].start == timedelta(minutes=90)

    async def test_sends_a_graphql_post(self):
        seen = {}

        def handler(request: httpx.Request):
            seen["method"] = request.method
            seen["body"] = json.loads(request.content)
            return httpx.Response(200, json=self._payload())

        await LeetCodeProvider(transport(handler)).fetch(1)
        assert seen["method"] == "POST" and "allContests" in seen["body"]["query"]

    async def test_null_data_returns_empty(self):
        p = LeetCodeProvider(transport(lambda r: httpx.Response(200, json={"data": None})))
        assert await p.fetch(5) == []

    async def test_http_error_returns_empty(self):
        assert await LeetCodeProvider(transport(lambda r: httpx.Response(500))).fetch(5) == []
