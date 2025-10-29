#!/usr/bin/env python3
from pathlib import Path
import os, json, time, boto3
from typing import Optional
from dotenv import load_dotenv
from pydantic import BaseModel, Field, validator
import typer

load_dotenv()
app = typer.Typer(help="Prompt AWS Bedrock models and optionally log outputs to S3")

AWS_REGION = os.getenv("AWS_REGION", "us-east-1")
AWS_ACCESS_KEY_ID = os.getenv("AWS_ACCESS_KEY_ID")
AWS_SECRET_ACCESS_KEY = os.getenv("AWS_SECRET_ACCESS_KEY")
BEDROCK_MODEL_ID = os.getenv("BEDROCK_MODEL_ID", "anthropic.claude-3-5-sonnet-20240620-v1:0")
LOG_BUCKET = os.getenv("BEDROCK_LOG_BUCKET", "")
LOG_PREFIX = os.getenv("BEDROCK_LOG_PREFIX", "bedrock/runs")

session = boto3.session.Session(
    region_name=AWS_REGION,
    aws_access_key_id=AWS_ACCESS_KEY_ID,
    aws_secret_access_key=AWS_SECRET_ACCESS_KEY,
)
bedrock_rt = session.client("bedrock-runtime")
s3 = session.client("s3")

class RunArgs(BaseModel):
    prompt: str = Field(min_length=1)
    system: Optional[str] = None
    model_id: str = Field(min_length=3)
    max_tokens: int = Field(ge=1, le=8192, default=800)
    temperature: float = Field(ge=0, le=2, default=0.7)
    top_p: float = Field(ge=0, le=1, default=0.95)
    log_to_s3: bool = True
    bucket: Optional[str] = None
    prefix: Optional[str] = None

    @validator("bucket", always=True)
    def v_bucket(cls, v):
        return v or LOG_BUCKET or None

    @validator("prefix", always=True)
    def v_prefix(cls, v):
        return v or LOG_PREFIX

def _anthropic_body(prompt: str, system: Optional[str], max_tokens: int, temperature: float, top_p: float):
    body = {
        "messages": [{"role": "user", "content": [{"type": "text", "text": prompt}]}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
    }
    if system:
        body["system"] = [{"type": "text", "text": system}]
    return body

def _build_body(model_id: str, prompt: str, system: Optional[str], max_tokens: int, temperature: float, top_p: float):
    if model_id.startswith("anthropic."):
        return _anthropic_body(prompt, system, max_tokens, temperature, top_p)
    return {"inputText": prompt, "textGenerationConfig": {"maxTokenCount": max_tokens, "temperature": temperature, "topP": top_p}}

def _extract_text(model_id: str, payload: dict) -> str:
    if model_id.startswith("anthropic."):
        parts = payload.get("content", [])
        for p in parts:
            if p.get("type") == "text":
                return p.get("text", "")
        return ""
    if "outputText" in payload:
        return payload["outputText"]
    if "generation" in payload:
        return payload["generation"]
    return json.dumps(payload)

def _save_to_s3(bucket: str, prefix: str, base: str, record: dict, text: str):
    jkey = f"{prefix.rstrip('/')}/{base}.json"
    tkey = f"{prefix.rstrip('/')}/{base}.txt"
    s3.put_object(Bucket=bucket, Key=jkey, Body=json.dumps(record, ensure_ascii=False, indent=2).encode("utf-8"), ContentType="application/json")
    s3.put_object(Bucket=bucket, Key=tkey, Body=text.encode("utf-8"), ContentType="text/plain; charset=utf-8")
    url = s3.generate_presigned_url("get_object", Params={"Bucket": bucket, "Key": tkey}, ExpiresIn=3600)
    return {"json_key": jkey, "text_key": tkey, "presigned_text_url": url}

@app.command()
def prompt(
    prompt: str = typer.Argument(..., help="User prompt"),
    system: str = typer.Option(None, "--system", help="System instruction"),
    model_id: str = typer.Option(BEDROCK_MODEL_ID, "--model-id", help="Bedrock model ID"),
    max_tokens: int = typer.Option(800, "--max-tokens", help="Max tokens"),
    temperature: float = typer.Option(0.7, "--temperature", help="Sampling temperature"),
    top_p: float = typer.Option(0.95, "--top-p", help="Top-p nucleus sampling"),
    no_log: bool = typer.Option(False, "--no-log", help="Disable S3 logging"),
    bucket: str = typer.Option(LOG_BUCKET, "--bucket", help="S3 bucket for logs"),
    prefix: str = typer.Option(LOG_PREFIX, "--prefix", help="S3 prefix for logs"),
):
    args = RunArgs(
        prompt=prompt,
        system=system,
        model_id=model_id,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        log_to_s3=not no_log,
        bucket=bucket or None,
        prefix=prefix or None,
    )
    body = _build_body(args.model_id, args.prompt, args.system, args.max_tokens, args.temperature, args.top_p)
    resp = bedrock_rt.invoke_model(modelId=args.model_id, body=json.dumps(body))
    raw = resp["body"].read()
    payload = json.loads(raw.decode("utf-8"))
    text = _extract_text(args.model_id, payload)
    typer.echo(text)
    if args.log_to_s3 and args.bucket:
        ts = time.strftime("%Y%m%d-%H%M%S")
        base = f"{ts}-{args.model_id.replace(':','_').replace('.','_')}"
        record = {
            "timestamp": ts,
            "region": AWS_REGION,
            "model_id": args.model_id,
            "request": body,
            "response": payload,
            "text": text,
        }
        saved = _save_to_s3(args.bucket, args.prefix, base, record, text)
        typer.echo(f"\nSaved: s3://{args.bucket}/{saved['text_key']}")
        typer.echo(f"Link (60m): {saved['presigned_text_url']}")

@app.command()
def models():
    bedrock = session.client("bedrock")
    out = bedrock.list_foundation_models(byProvider=None, byOutputModality="TEXT")
    names = [m["modelId"] for m in out.get("modelSummaries", [])]
    for n in names:
        typer.echo(n)

if __name__ == "__main__":
    app()
