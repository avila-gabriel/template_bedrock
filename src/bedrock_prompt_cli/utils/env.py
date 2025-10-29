from pathlib import Path
import os, json, time, hashlib, boto3
from typing import Optional
from dotenv import load_dotenv
from pydantic import BaseModel, Field

load_dotenv()

class Env(BaseModel):
    aws_access_key_id: Optional[str] = None
    aws_secret_access_key: Optional[str] = None
    aws_session_token: Optional[str] = None
    aws_region: str = Field(default=os.getenv("AWS_REGION") or "us-east-1", min_length=2)
    bedrock_model_id: str = Field(default=os.getenv("BEDROCK_MODEL_ID") or "anthropic.claude-3-5-sonnet-20240620-v1:0", min_length=3)
    log_bucket: Optional[str] = os.getenv("BEDROCK_LOG_BUCKET")
    log_prefix: str = os.getenv("BEDROCK_LOG_PREFIX") or "bedrock/runs"

def _sig(e: Env) -> str:
    h = hashlib.sha256()
    for part in [e.aws_access_key_id or "", e.aws_region, e.bedrock_model_id, "v1"]:
        h.update(part.encode())
    return h.hexdigest()

def _cache_path() -> Path:
    root = Path(os.getenv("XDG_CACHE_HOME") or Path.home()/".cache")
    p = root / "bedrock-prompt-cli"
    p.mkdir(parents=True, exist_ok=True)
    return p / "env.json"

def make_session(e: Env):
    return boto3.session.Session(
        region_name=e.aws_region,
        aws_access_key_id=e.aws_access_key_id or os.getenv("AWS_ACCESS_KEY_ID"),
        aws_secret_access_key=e.aws_secret_access_key or os.getenv("AWS_SECRET_ACCESS_KEY"),
        aws_session_token=e.aws_session_token or os.getenv("AWS_SESSION_TOKEN"),
    )

def validate_env(e: Env, ttl_seconds: int = 86400, skip: bool = False) -> dict:
    cp = _cache_path()
    sig = _sig(e)
    if not skip and cp.exists():
        try:
            data = json.loads(cp.read_text())
            if data.get("sig") == sig and (time.time() - data.get("ts", 0)) < ttl_seconds:
                return data
        except:
            pass
    s = make_session(e)
    sts = s.client("sts")
    ident = sts.get_caller_identity()
    bedrock = s.client("bedrock")
    out = bedrock.list_foundation_models(byOutputModality="TEXT")
    ok = any(m.get("modelId") == e.bedrock_model_id for m in out.get("modelSummaries", []))
    data = {"ts": time.time(), "sig": sig, "account": ident["Account"], "arn": ident["Arn"], "region": e.aws_region, "model": e.bedrock_model_id, "model_available": ok}
    cp.write_text(json.dumps(data, indent=2))
    return data
