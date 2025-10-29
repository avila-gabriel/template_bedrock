import json

def build_body(model_id: str, prompt: str, system: str | None, max_tokens: int, temperature: float, top_p: float):
    if model_id.startswith("anthropic."):
        b = {"messages":[{"role":"user","content":[{"type":"text","text":prompt}]}],"max_tokens":max_tokens,"temperature":temperature,"top_p":top_p}
        if system: b["system"]=[{"type":"text","text":system}]
        return b
    return {"inputText": prompt, "textGenerationConfig": {"maxTokenCount": max_tokens, "temperature": temperature, "topP": top_p}}

def invoke(runtime, model_id: str, body: dict):
    r = runtime.invoke_model(modelId=model_id, body=json.dumps(body))
    return json.loads(r["body"].read().decode("utf-8"))

def extract_text(model_id: str, payload: dict) -> str:
    if model_id.startswith("anthropic."):
        for p in payload.get("content", []):
            if p.get("type") == "text": return p.get("text","")
        return ""
    if "outputText" in payload: return payload["outputText"]
    if "generation" in payload: return payload["generation"]
    return json.dumps(payload)
