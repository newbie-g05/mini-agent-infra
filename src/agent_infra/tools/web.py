"""两个真实联网工具（沿用你在 M1 main.py 里的设计）：
    city2latlon(city) -> 经纬度
    get_weather(lat, lon, unit) -> 当前天气

相对于 M1 版本，这里做了 4 处关键改造，每一处都是 M2 的必修课：

1. **同步改异步**：`requests.get` 是阻塞的，在 `async def` 里直接调用会把整个事件
   循环卡死（M5 的 MCP、M6 的流式都靠事件循环）。所以用 `asyncio.to_thread()` 把它
   丢到线程池里执行。
2. **去掉 "Observation: " 前缀**：那是 M1 文本协议的产物，现在由 Registry 统一包装，
   工具只应返回"纯数据"。
3. **错误改为 raise**：M1 里工具自己返回 "Observation: Error: ..." 字符串，导致
   "成功"和"失败"混在同一个返回值里。现在抛异常，由 Registry 统一转成 ok=False +
   可读错误，模型看到的内容一致。
4. **返回结构化 JSON 而不是原始响应文本**：原始 `resp.text` 里塞满了模型用不到的字段，
   白烧 token。
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

import requests
from pydantic import BaseModel, Field

from ..registry import Registry

GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
WEATHER_URL = "https://api.open-meteo.com/v1/forecast"
HTTP_TIMEOUT_S = 10.0


class GeocodeArgs(BaseModel):
    city: str = Field(description="城市名，例如 北京 / Shenzhen / Tokyo")


class WeatherArgs(BaseModel):
    lat: float = Field(description="纬度，来自 city2latlon 的返回值")
    lon: float = Field(description="经度，来自 city2latlon 的返回值")
    unit: str = Field("celsius", description="温度单位：celsius（摄氏）或 fahrenheit（华氏）")


async def _get_json(url: str, params: dict[str, Any]) -> dict[str, Any]:
    """把阻塞的 requests 调用丢到线程里，避免卡住事件循环。"""

    def _sync() -> dict[str, Any]:
        resp = requests.get(url, params=params, timeout=HTTP_TIMEOUT_S)
        resp.raise_for_status()
        return resp.json()

    try:
        return await asyncio.to_thread(_sync)
    except requests.exceptions.Timeout:
        raise RuntimeError(f"请求超时（>{HTTP_TIMEOUT_S}s），请重试或稍后再试")
    except requests.exceptions.ConnectionError:
        raise RuntimeError("网络连接失败，无法访问外部服务")
    except requests.exceptions.HTTPError as e:
        raise RuntimeError(f"服务返回错误状态：{e}")
    except ValueError:
        raise RuntimeError("服务返回的不是合法 JSON")


def register(registry: Registry) -> None:
    @registry.tool(
        "city2latlon",
        "把城市名转换成经纬度。查询任何城市天气前必须先调用本工具拿到纬度和经度",
        GeocodeArgs,
    )
    async def city2latlon(city: str) -> str:
        data = await _get_json(GEOCODE_URL, {"name": city, "count": 1, "language": "zh"})
        results = data.get("results") or []
        if not results:
            raise ValueError(f"没有找到城市 {city}，请换一个写法（例如用拼音或英文名）")
        top = results[0]
        return json.dumps(
            {
                "city": top.get("name"),
                "country": top.get("country"),
                "latitude": top.get("latitude"),
                "longitude": top.get("longitude"),
            },
            ensure_ascii=False,
        )

    @registry.tool(
        "get_weather",
        "按经纬度查询当前天气和风速。经纬度必须来自 city2latlon 的结果，不要自己猜",
        WeatherArgs,
    )
    async def get_weather(lat: float, lon: float, unit: str = "celsius") -> str:
        unit = (unit or "celsius").lower()
        if unit not in ("celsius", "fahrenheit"):
            raise ValueError(f"unit 只能是 celsius 或 fahrenheit，收到 {unit}")
        data = await _get_json(
            WEATHER_URL,
            {
                "latitude": lat,
                "longitude": lon,
                "current": "temperature_2m,wind_speed_10m",
                "temperature_unit": unit,
            },
        )
        current = data.get("current") or {}
        if "temperature_2m" not in current:
            raise RuntimeError("天气服务没有返回温度字段，请稍后重试")
        return json.dumps(
            {
                "temperature": current.get("temperature_2m"),
                "unit": unit,
                "wind_speed": current.get("wind_speed_10m"),
                "observed_at": current.get("time"),
            },
            ensure_ascii=False,
        )
