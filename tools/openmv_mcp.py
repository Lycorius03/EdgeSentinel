# tools/openmv_mcp.py -- 通过 OpenMV MCP server (127.0.0.1:15257) 调用工具
# 用途: 连接 OpenMV、临时运行脚本(不烧录)、读取输出、采集帧等。
# 用法:
#   python openmv_mcp.py camera_list
#   python openmv_mcp.py camera_connect <cameraPath>
#   python openmv_mcp.py camera_info <cameraPath>
#   python openmv_mcp.py script_run <cameraPath> <scriptfile.py>   # 临时运行
#   python openmv_mcp.py script_stop <cameraPath>
#   python openmv_mcp.py script_output <cameraPath>
#   python openmv_mcp.py script_running <cameraPath>
#   python openmv_mcp.py frame_capture <cameraPath> <out.jpg>
#   python openmv_mcp.py camera_reset <cameraPath>
import json
import sys
import urllib.request

BASE = "http://127.0.0.1:15257/mcp"
SESSION_FILE = "D:/ClaudeCodeData/projects/f--EdgeSentinel/openmv_mcp_session.json"


def rpc(payload, session_id=None, timeout=120):
    data = json.dumps(payload).encode()
    req = urllib.request.Request(BASE, data=data, method="POST")
    req.add_header("Content-Type", "application/json")
    req.add_header("Accept", "application/json, text/event-stream")
    if session_id:
        req.add_header("mcp-session-id", session_id)
    resp = urllib.request.urlopen(req, timeout=timeout)
    sid = resp.headers.get("mcp-session-id")
    return sid, resp.read().decode()


def get_session():
    try:
        with open(SESSION_FILE) as f:
            return json.load(f)["sid"]
    except Exception:
        return None


def save_session(sid):
    with open(SESSION_FILE, "w") as f:
        json.dump({"sid": sid}, f)


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    tool = sys.argv[1]
    args = sys.argv[2:]

    sid = get_session()
    if not sid:
        sid, _ = rpc({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                      "params": {"protocolVersion": "2025-03-26", "capabilities": {},
                                 "clientInfo": {"name": "claude-code", "version": "1.0"}}})
        save_session(sid)
        rpc({"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}}, sid)

    params = {}
    if tool == "camera_list" or tool == "script_stop" or tool == "script_output" \
            or tool == "script_running" or tool == "camera_info" or tool == "frame_capture":
        params = {"cameraPath": args[0]} if args else {}
    elif tool == "camera_connect" or tool == "camera_reset" or tool == "camera_boot" \
            or tool == "camera_disconnect":
        params = {"cameraPath": args[0]}
    elif tool == "script_run":
        with open(args[1], "r", encoding="utf-8") as f:
            script = f.read()
        params = {"cameraPath": args[0], "script": script}
    elif tool == "frame_capture":
        params = {"cameraPath": args[0]}
    elif tool == "frame_enable":
        params = {"cameraPath": args[0], "enable": args[1].lower() == "true"}
    else:
        print("unknown tool", tool)
        sys.exit(1)

    sid, body = rpc({"jsonrpc": "2.0", "id": 100, "method": "tools/call",
                     "params": {"name": tool, "arguments": params}}, sid, timeout=180)

    # 解析 SSE 或 JSON 响应
    if body.startswith("{"):
        obj = json.loads(body)
        res = obj.get("result", {})
        content = res.get("content", [])
        for c in content:
            print(c.get("text", ""))
        if res.get("isError"):
            print("ERROR: %s" % json.dumps(res), file=sys.stderr)
            sys.exit(2)
    else:
        # SSE 流：提取最后一个 data: 块
        for line in body.splitlines():
            if line.startswith("data: "):
                try:
                    obj = json.loads(line[6:])
                    res = obj.get("result", {})
                    for c in res.get("content", []):
                        print(c.get("text", ""))
                except Exception:
                    pass


if __name__ == "__main__":
    main()
