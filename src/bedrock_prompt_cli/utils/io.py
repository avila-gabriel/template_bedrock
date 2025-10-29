from typing import Dict, List

def parse_kv(items: List[str]) -> Dict[str, str]:
    out = {}
    for x in items:
        if "=" not in x: continue
        k, v = x.split("=", 1)
        out[k.strip()] = v.strip()
    return out
