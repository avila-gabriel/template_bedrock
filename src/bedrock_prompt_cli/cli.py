import importlib
import time
import json
import typer
from .utils.env import Env, make_session, validate_env
from .utils.io import parse_kv

app = typer.Typer(help="Run Bedrock recipes by filename name in recipes/")

@app.callback()
def init(no_check: bool = typer.Option(False, "--no-check", help="Skip AWS env validation"),
         cache_ttl: int = typer.Option(86400, "--cache-ttl", help="Seconds to trust cached AWS check"),
         echo: bool = typer.Option(True, "--echo/--no-echo", help="Print environment summary")):
    e = Env()
    data = validate_env(e, ttl_seconds=cache_ttl, skip=no_check)
    if echo: typer.echo(f"{data['account']} {data['region']} {data['model']} avail={data['model_available']}")

@app.command()
def run(name: str = typer.Argument(..., help="Recipe name (file in recipes/ without .py)"),
        param: list[str] = typer.Option([], "--param", "-p", help="key=value pairs")):
    e = Env()
    s = make_session(e)
    mod = importlib.import_module(f"bedrock_prompt_cli.recipes.{name}")
    args = parse_kv(param)
    mod.run(e, s, args)
