import time, json
from pydantic import BaseModel, Field
from ..utils.bedrock import build_body, invoke, extract_text

class Args(BaseModel):
    text: str = Field(min_length=1)
    system: str | None = None
    max_tokens: int = Field(default=800, ge=1, le=8192)
    temperature: float = Field(default=0.7, ge=0, le=2)
    top_p: float = Field(default=0.95, ge=0, le=1)
    log: bool = True

def run(env, session, params: dict):
    a = Args(**params)
    rt = session.client("bedrock-runtime")
    body = build_body(env.bedrock_model_id, a.text, a.system, a.max_tokens, a.temperature, a.top_p)
    payload = invoke(rt, env.bedrock_model_id, body)
    text = extract_text(env.bedrock_model_id, payload)
    print(text)
    if a.log and env.log_bucket:
        s3 = session.client("s3")
        ts = time.strftime("%Y%m%d-%H%M%S")
        base = f"{ts}-{env.bedrock_model_id.replace(':','_').replace('.','_')}"
        jkey = f"{env.log_prefix.rstrip('/')}/{base}.json"
        tkey = f"{env.log_prefix.rstrip('/')}/{base}.txt"
        rec = {"timestamp": ts, "region": env.aws_region, "model_id": env.bedrock_model_id, "request": body, "response": payload, "text": text}
        s3.put_object(Bucket=env.log_bucket, Key=jkey, Body=json.dumps(rec, ensure_ascii=False, indent=2).encode(), ContentType="application/json")
        s3.put_object(Bucket=env.log_bucket, Key=tkey, Body=text.encode("utf-8"), ContentType="text/plain; charset=utf-8")
