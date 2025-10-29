def run(env, session, params: dict):
    b = session.client("bedrock")
    out = b.list_foundation_models(byOutputModality="TEXT")
    for m in out.get("modelSummaries", []):
        print(m["modelId"]) 
