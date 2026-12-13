"""联网工具测试：把 requests.get 打桩，不真的发请求。

这样测试既快又稳定，还能断言"我们到底请求了什么参数"。
"""

from __future__ import annotations

import unittest
from unittest.mock import patch

import requests

from agent_infra.tools import build_registry
from agent_infra.types import ToolCall


class FakeResponse:
    def __init__(self, payload, status_code: int = 200):
        self._payload = payload
        self.status_code = status_code

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} Client Error")


GEOCODE_OK = {
    "results": [{
        "name": "北京市", "country": "中国",
        "latitude": 39.9075, "longitude": 116.39723,
    }]
}

WEATHER_OK = {
    "current": {
        "time": "2026-12-01T10:00",
        "temperature_2m": 3.4,
        "wind_speed_10m": 5.2,
    }
}


class TestCity2LatLon(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.registry = build_registry()

    async def test_ok(self):
        with patch("agent_infra.tools.web.requests.get",
                   return_value=FakeResponse(GEOCODE_OK)) as get:
            tr = await self.registry.call(
                ToolCall(id="a", name="city2latlon", arguments='{"city":"北京"}'))
        self.assertTrue(tr.ok, tr.output)
        self.assertIn("39.9075", tr.output)
        self.assertIn("latitude", tr.output)
        # 断言我们真的按参数调用了地理编码接口
        args, kwargs = get.call_args
        self.assertIn("geocoding-api.open-meteo.com", args[0])
        self.assertEqual(kwargs["params"]["name"], "北京")
        self.assertEqual(kwargs["params"]["count"], 1)
        self.assertIsNotNone(kwargs["timeout"])      # 必须有超时，否则会挂死

    async def test_city_not_found(self):
        with patch("agent_infra.tools.web.requests.get",
                   return_value=FakeResponse({"results": []})):
            tr = await self.registry.call(
                ToolCall(id="a", name="city2latlon", arguments='{"city":"火星"}'))
        self.assertFalse(tr.ok)
        self.assertIn("没有找到城市", tr.output)

    async def test_timeout_is_reported(self):
        with patch("agent_infra.tools.web.requests.get",
                   side_effect=requests.exceptions.Timeout()):
            tr = await self.registry.call(
                ToolCall(id="a", name="city2latlon", arguments='{"city":"北京"}'))
        self.assertFalse(tr.ok)
        self.assertIn("超时", tr.output)

    async def test_connection_error_is_reported(self):
        with patch("agent_infra.tools.web.requests.get",
                   side_effect=requests.exceptions.ConnectionError()):
            tr = await self.registry.call(
                ToolCall(id="a", name="city2latlon", arguments='{"city":"北京"}'))
        self.assertFalse(tr.ok)
        self.assertIn("网络连接失败", tr.output)


class TestGetWeather(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.registry = build_registry()

    async def test_ok_and_compact_payload(self):
        with patch("agent_infra.tools.web.requests.get",
                   return_value=FakeResponse(WEATHER_OK)) as get:
            tr = await self.registry.call(ToolCall(
                id="a", name="get_weather",
                arguments='{"lat": 39.9, "lon": 116.4}'))
        self.assertTrue(tr.ok, tr.output)
        self.assertIn("3.4", tr.output)
        self.assertIn("celsius", tr.output)
        # 返回的是精简 JSON，不是原始响应全文
        self.assertLess(len(tr.output), 200)
        params = get.call_args.kwargs["params"]
        self.assertEqual(params["latitude"], 39.9)
        self.assertEqual(params["temperature_unit"], "celsius")

    async def test_unit_fahrenheit_passthrough(self):
        with patch("agent_infra.tools.web.requests.get",
                   return_value=FakeResponse(WEATHER_OK)) as get:
            tr = await self.registry.call(ToolCall(
                id="a", name="get_weather",
                arguments='{"lat": 39.9, "lon": 116.4, "unit": "fahrenheit"}'))
        self.assertTrue(tr.ok, tr.output)
        self.assertEqual(get.call_args.kwargs["params"]["temperature_unit"], "fahrenheit")

    async def test_invalid_unit(self):
        tr = await self.registry.call(ToolCall(
            id="a", name="get_weather",
            arguments='{"lat": 39.9, "lon": 116.4, "unit": "kelvin"}'))
        self.assertFalse(tr.ok)
        self.assertIn("celsius", tr.output)

    async def test_missing_temperature_field(self):
        with patch("agent_infra.tools.web.requests.get",
                   return_value=FakeResponse({"current": {}})):
            tr = await self.registry.call(ToolCall(
                id="a", name="get_weather", arguments='{"lat": 1, "lon": 2}'))
        self.assertFalse(tr.ok)
        self.assertIn("温度", tr.output)


if __name__ == "__main__":
    unittest.main()
