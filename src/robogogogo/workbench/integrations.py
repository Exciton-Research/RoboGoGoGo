"""Discover installed adapters and reviewed policy recipes without loading their code."""

from .backends import providers

LEVELS = {
    "listed": "A resource is identified; no executable adapter is claimed.",
    "inspectable": "Adapter or recipe metadata can be inspected; execution is not established.",
    "runnable": "Execution was exercised for a declared configuration.",
    "validated": "Recorded checks cover the exact named pairing and conditions.",
}


def integration_catalog():
    from .workflows.models import RECIPES

    environments = []
    for identity, provider in providers().items():
        environments.append(
            {
                "id": f"environment:{identity}",
                "name": identity,
                "role": "environment",
                "level": "inspectable",
                "provider": provider["kind"],
                "adapter": provider["adapter"],
                "distribution": provider.get("distribution"),
                "requirements": provider.get("requirements", []),
                "runtime": identity if provider["kind"] == "builtin" else "application",
                "installed_in_application": provider["installed"],
                "scope": "Reset, step, observation/action contracts and episode recording. "
                "Task success and policy compatibility need their own evidence.",
            }
        )
    policies = []
    for item in RECIPES:
        checked = item.get("status") in {"verified", "native-smoke-verified"} and bool(
            item.get("validation")
        )
        policies.append(
            {
                "id": f"policy:{item['id']}",
                "name": item["name"],
                "role": "policy",
                "level": "validated" if checked else "inspectable",
                "provider": "builtin",
                "adapter": item["adapter"],
                "runtime": item["runtime"],
                "checkpoint": {
                    "repository": item.get("repository"),
                    "revision": item.get("revision"),
                },
                "scope": item.get("validation") or item["description"],
                "license": item.get("license"),
                "recommended_vram_gb": item.get("recommended_vram_gb"),
                "approximate_download_gb": item.get("approximate_download_gb"),
            }
        )
    return {
        "schema": "robogogogo-integrations-v1",
        "levels": LEVELS,
        "scope": "Recorded support and installed adapter metadata. Local runtime, assets, "
        "weights and pairing readiness are checked separately when running a workflow.",
        "integrations": environments + policies,
    }
