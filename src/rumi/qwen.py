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


class TransformersQwenClient:
    """Run a local Qwen checkpoint directly when vLLM is unavailable."""

    def __init__(self, config):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.config = dict(config)
        model_path = self.config["model_path"]
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        dtype = getattr(torch, self.config.get("torch_dtype", "bfloat16"))
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, torch_dtype=dtype, device_map="auto", low_cpu_mem_usage=True,
            trust_remote_code=True,
        )
        self.model.eval()
        self.input_device = next(self.model.parameters()).device

    def health(self):
        return {"data": [{"id": self.config.get("served_model_name", "Qwen3-14B")}]} 

    def _prompt(self, messages):
        kwargs = {"tokenize": False, "add_generation_prompt": True}
        try:
            return self.tokenizer.apply_chat_template(
                messages, enable_thinking=bool(self.config.get("thinking", False)), **kwargs
            )
        except TypeError:
            return self.tokenizer.apply_chat_template(messages, **kwargs)

    def chat(self, messages):
        prompt = self._prompt(messages)
        inputs, usage = self._encode_prompt(prompt)
        inputs = {key: value.to(self.input_device) for key, value in inputs.items()}
        generation = {
            "max_new_tokens": int(self.config.get("max_tokens", 256)),
            "pad_token_id": (self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None
                             else self.tokenizer.eos_token_id),
            "do_sample": float(self.config.get("temperature", 0.6)) > 0,
        }
        if generation["do_sample"]:
            generation.update({
                "temperature": float(self.config.get("temperature", 0.6)),
                "top_p": float(self.config.get("top_p", 0.95)),
            })
        self.torch.manual_seed(int(self.config.get("seed", 42)))
        with self.torch.inference_mode():
            output = self.model.generate(**inputs, **generation)
        prompt_tokens = inputs["input_ids"].shape[1]
        text = self.tokenizer.decode(output[0][prompt_tokens:], skip_special_tokens=True)
        usage["completion_tokens"] = int(output.shape[1] - prompt_tokens)
        return {"choices": [{"message": {"content": text}}], "usage": usage}

    def _encode_prompt(self, prompt):
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=False)
        original_tokens = int(inputs["input_ids"].shape[1])
        limit = int(self.config.get("max_input_tokens", 16000))
        overflow = original_tokens > limit
        if overflow:
            if self.config.get("input_overflow_policy", "error") != "truncate":
                raise ValueError(f"Reader prompt has {original_tokens} tokens, exceeding {limit}; "
                                 "run CPU token-budget preflight before a GPU experiment")
            inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=limit)
        return inputs, {"original_prompt_tokens": original_tokens,
                        "prompt_tokens": int(inputs["input_ids"].shape[1]),
                        "prompt_truncated": overflow}
