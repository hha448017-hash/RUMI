"""Local OpenAI-compatible protocol, no commercial API dependency."""
import json
from urllib.parse import urlparse
from urllib.request import Request, build_opener, ProxyHandler, HTTPRedirectHandler


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise RuntimeError("Unexpected redirect from local inference service")


class QwenClient:
    def __init__(self, config):
        self.config = dict(config)
        parsed = urlparse(config["base_url"])
        if parsed.scheme != "http" or parsed.hostname not in ("localhost", "127.0.0.1", "::1"):
            raise ValueError("QwenClient requires an HTTP loopback service")
        if parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("Invalid inference URL")
        self.opener = build_opener(ProxyHandler({}), NoRedirect())

    def _request(self, path, payload=None):
        data = json.dumps(payload).encode() if payload is not None else None
        req = Request(self.config["base_url"].rstrip("/")+path, data=data,
                      headers={"Content-Type": "application/json"})
        with self.opener.open(req, timeout=self.config["timeout_seconds"]) as response:
            return json.load(response)

    def health(self):
        result = self._request("/models")
        if self.config["served_model_name"] not in [x["id"] for x in result["data"]]:
            raise RuntimeError("Configured model is not served")
        return result

    def chat(self, messages):
        c = self.config
        body = {"model": c["served_model_name"], "messages": messages,
                "temperature": c["temperature"], "top_p": c["top_p"],
                "max_tokens": c["max_tokens"], "seed": c["seed"],
                "chat_template_kwargs": {"enable_thinking": c["thinking"]}}
        if c["tools"]:
            body.update(tools=c["tools"], tool_choice=c["tool_choice"])
        return self._request("/chat/completions", body)
