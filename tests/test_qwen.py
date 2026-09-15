from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
import pytest
from rumi.config import load_config
from rumi.qwen import QwenClient
from rumi.agent import AgentRuntime
from rumi.memory import Memory, MemoryBank
from rumi.utility import IndependentUtility


def test_local_protocol_and_agent():
    captured = []
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"data":[{"id":"Qwen3-14B"}]}')
        def do_POST(self):
            captured.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"choices":[{"message":{"content":"OK"}}]}')
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        c = load_config("configs/model.yaml")
        c["base_url"] = f"http://127.0.0.1:{server.server_port}/v1"
        client = QwenClient(c)
        client.health()
        bank = MemoryBank()
        bank.add(Memory("a", "context", [1., 0.], "g"))
        model = IndependentUtility({"a": "g"})
        agent = AgentRuntime(bank, model, client, candidate_count=1)
        result = agent.act("test", [1., 0.])
        assert result["response"]["choices"][0]["message"]["content"] == "OK"
        assert captured[0]["chat_template_kwargs"] == {"enable_thinking": False}
        assert captured[0]["seed"] == c["seed"]
        agent.feedback("a", 1)
        assert model.score("a") > .5
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_remote_endpoint_rejected():
    c = load_config("configs/model.yaml")
    c["base_url"] = "https://example.com/v1"
    with pytest.raises(ValueError):
        QwenClient(c)
