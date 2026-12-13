from urllib import request
import ast,json,os,operator,re,urllib.parse,requests
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
client = OpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com/v1"
)

#工具
def calculate(expr: str) -> str:
    try:
        TOOL_URL = "https://api.mathjs.org/v4/"
        params = {"expr": expr}
        resp = requests.get(TOOL_URL, params=params, timeout=10)
        resp.raise_for_status()
        return f"Observation: {resp.text}"
    except requests.exceptions.Timeout:
        return "Observation: Error: Timeout: 请求超时"
    except requests.exceptions.ConnectionError:
        return "Observation: Error: ConnectionError: 网络连接失败"
    except Exception as e:
        return f"Observation: Error: {type(e).__name__}: {str(e)}"

def city2latlon(city: str) -> str:
    try:
        url = "https://geocoding-api.open-meteo.com/v1/search"
        params = {"name": city, "count": 1}
        resp = requests.get(url, params=params, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        if not data.get("results"):
            return "Observation: Error: 未找到该城市的经纬度"
        res = data["results"][0]
        lat = res["latitude"]
        lon = res["longitude"]
        return f"Observation: latitude={lat}, longitude={lon}"
    except requests.exceptions.Timeout:
        return "Observation: Error: Timeout: 地理编码接口超时"
    except requests.exceptions.ConnectionError:
        return "Observation: Error: ConnectionError: 地理编码接口连接失败"
    except Exception as e:
        return f"Observation: Error: {type(e).__name__}: {str(e)}"

# get_weather 入参为 lat, lon，不接收 city
def get_weather(lat: float, lon: float) -> str:
    try:
        url = "https://api.open-meteo.com/v1/forecast"
        params = {
            "latitude": lat,
            "longitude": lon,
            "current": "temperature_2m,wind_speed_10m",
            "temperature_unit": "fahrenheit"
        }
        resp = requests.get(url, params=params, timeout=10)
        resp.raise_for_status()
        return f"Observation: {resp.text}"
    except requests.exceptions.Timeout:
        return "Observation: Error: Timeout: 天气接口超时"
    except requests.exceptions.ConnectionError:
        return "Observation: Error: ConnectionError: 天气接口连接失败"
    except Exception as e:
        return f"Observation: Error: {type(e).__name__}: {str(e)}"

TOOLS = {"calculate": calculate, "city2latlon": city2latlon, "get_weather": get_weather}

#提示词工程
SYSTEM = """
你可以使用以下工具：
1. city2latlon(city:str)：输入城市名，返回 latitude、longitude
2. get_weather(lat:float, lon:float)：输入经纬度，查询实时天气，温度单位为华氏度
3. calculate(expr:str)：数学表达式计算

严格按下列格式输出，每次只输出一个动作：

Thought: 我需要先查天气
Action: get_weather
Action Input: {"city": "北京"}

收到 Observation 后继续。能回答时输出：
Final Answer: <最终答案>

注意：
- 查询天气必须先调用 city2latlon 获取经纬度，拿到结果后，再调用 get_weather
- 不要在一次Action里同时调用多个工具
- 仔细读取上一轮Observation里的经纬度数值作为get_weather的入参
"""

#解析模型输出---工具名+参数字典
def parse_action(action: str) -> tuple[str, dict] | None:
    action = action.replace("\r", "")
    pattern = re.compile(r"Action:\s*(.*?)\s*\nAction Input:\s*(.*?)(?=\n|$)", re.S)
    match = pattern.search(action)
    if not match:
        return None
    action_name = match.group(1).strip()
    action_input_str = match.group(2).strip()
    try:
        action_input = json.loads(action_input_str)
    except json.JSONDecodeError:
        return None
    return action_name, action_input

#主循环
def main(question: str, max_steps: int = 6) -> str:
    msgs = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": question}
    ]
    for _ in range(max_steps):
        resp = client.chat.completions.create(
            model="deepseek-chat",
            messages=msgs,
            temperature=0
        )
        out = resp.choices[0].message.content
        msgs.append({"role": "assistant", "content": out})

        # 判断是否已经给出最终答案
        if "Final Answer:" in out:
            return out.split("Final Answer:")[-1].strip()

        # 解析Action，调用工具
        parsed = parse_action(out)
        if parsed is None:
            msgs.append({"role": "user", "content": "格式错误，请严格按照 Thought + Action + Action Input 格式重新输出"})
            continue

        action_name, args = parsed
        if action_name not in TOOLS:
            # 工具不存在，返回Observation错误，继续循环
            obs = f"Observation: Error: 工具 {action_name} 不存在，可用 {TOOLS.keys()}"
            msgs.append({"role": "user", "content": obs})
            continue

        tool_ret = TOOLS[action_name](**args)
        msgs.append({"role": "user", "content": f"Observation: {tool_ret}"})

    return "（达到最大步数，未能完成）"

if __name__ == "__main__":
    res = main("查北京天气(把温度换算成华氏度)，再算 sqrt(144)+cos(pi)")
    print(res)