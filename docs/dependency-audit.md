# Dependency advisory review — 2 December 2026

**Older optional ML runtime pins have open security advisories.** These are an
outstanding quality/release issue. The focused workbench UX and execution checks
passed; they do not resolve dependency security findings.

GitHub reported 25 repository alerts during push (9 high, 13 moderate, 3 low).
The following local checks use npm's advisory service and `pip-audit` against the
current checkout. These results do not map individual GitHub alerts to local
findings or establish whether an affected code path is reachable.

| Scope | Result | Coverage |
|---|---|---|
| `studio/package-lock.json` | No known advisories | `npm audit`; 86 dependencies including development/optional entries |
| Running application Python environment | No known advisories in queried packages | 28 PyPI packages queried; local RoboGoGoGo and SDK distributions skipped |
| Declared exact framework pins | Four package/version pairs have advisories | 38 exact pins from `pyproject.toml`; no optional transitive dependency resolution |

Affected declared pins:

| Package/version | Distinct advisory IDs returned |
|---|---:|
| Diffusers 0.11.1 | 3 |
| Transformers 4.40.1 | 26 |
| Torch 2.7.1 | 10 |
| Torch 2.8.0 | 9 |

Counts are deduplicated by returned advisory ID within each version. They are not
unique CVE counts; aliases and findings can overlap between versions. The
[validation inventory](validation/dependency-audit-v1.json) retains IDs, aliases
and reported fix versions. A version listed as fixing one advisory is not a
recommendation that it fixes all findings or remains compatible with a policy.

## Qualified follow-up: Panda policies

The SB3 Panda runtime now pins **Torch 2.13.0** and uses a separate `torch213`
runtime directory. Both learned policies retained their checkpoint identities
and matched the original 40 native trials, including individual outcomes and
step counts. [Qualification and preserved setup](trained-panda.md#qualified-runtime-update).

The new runtime's installed-package audit queried 69 packages with no known
advisories. It skipped the two local project distributions and the official
`torch==2.13.0+cpu` wheel, which is not indexed by that service. A separate query
of the normalized **Torch 2.13.0** release reported no known advisories. The
[update inventory](validation/sb3-torch213-v1.json) retains both audit scopes.
These checks do not establish that every optional runtime is clear.

Other integrations still use the older Torch/Diffusers/Transformers pins shown
in the initial inventory. Their findings remain open and need independent
policy/runtime qualification. Existing environments were preserved.

## Required follow-up

1. Triage the advisory paths used by each affected runtime, including model/file
   loading, third-party model code and distributed features. Preserve findings
   that lack a confirmed applicability assessment.
2. Qualify patched framework versions in separate runtime environments using the
   exact checkpoints, processors, robot controls and fresh native evaluations.
   OpenVLA and older Diffusion Policy integrations have version-specific behavior;
   a global dependency bump would not establish compatibility.
3. Record new version inventories and outcomes before making replacement runtimes
   the supported default. Preserve current experiments, model files and existing
   environments; migrate explicitly.

The initial advisory review changed no dependency pins or runtime installation. The current
application's advisory result is distinct from the optional model environments.
Runtime separation alone does not eliminate an advisory, and passing simulation
checks does not establish security.

## Reproduce

Run `npm audit --prefix studio --json` for the frontend. Use an isolated
`pip-audit` tool with `--path <application-site-packages>` for the installed
application. For declared framework pins, use `--no-deps --disable-pip -r <pins>`
and separate incompatible versions of the same package into different input
files. Querying these pins installs no simulator or model framework.

Advisory databases change over time. The committed inventory is a dated snapshot;
raw reports remain in the local audit workspace. Git-sourced packages and optional
transitive dependencies still need their own assessment.
