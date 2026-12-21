"""Download empirical datacenter CDFs and Alibaba cluster traces into data/.

Downloads:
  - data/empirical-traffic-gen/{DCTCP_CDF, VL2_CDF, FB_CDF}
  - data/alibaba-clusterdata/cluster-trace-gpu-v2020/simulator/traces/pai/pai_job_no_estimate_100K.csv
  - data/alibaba-clusterdata/cluster-trace-v2026-GenAI/qps.tar.gz
  - data/alibaba-clusterdata/cluster-trace-v2026-GenAI/lora_request_trace.csv
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
EMP_DIR = DATA_DIR / "empirical-traffic-gen"
ALI_DIR = DATA_DIR / "alibaba-clusterdata"

sys.path.insert(0, str(ROOT))


def _fetch_bytes(url: str, timeout: int = 30) -> bytes:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "GreenNet-RL-V3-Dataset-Downloader/1.0"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status} for {url}")
        data = resp.read()
    if not data:
        raise RuntimeError(f"Empty response from {url}")
    if data.startswith(b"version https://git-lfs.github.com/spec/v1"):
        raise RuntimeError(f"Git LFS pointer returned instead of actual file: {url}")
    return data


def _download_github_file(repo: str, rel_path: str, dest: Path, branches: tuple[str, ...] = ("master", "main")) -> str:
    last_err: Exception | None = None
    for br in branches:
        url = f"https://raw.githubusercontent.com/{repo}/{br}/{rel_path}"
        try:
            data = _fetch_bytes(url, timeout=60)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
            return url
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"Failed to download {repo}:{rel_path} ({last_err})")


def _find_empirical_paths() -> dict[str, tuple[str, str]]:
    """Query GitHub tree for datacenter/empirical-traffic-gen to locate CDF files."""
    found: dict[str, tuple[str, str]] = {}
    for br in ("master", "main"):
        api_url = f"https://api.github.com/repos/datacenter/empirical-traffic-gen/git/trees/{br}?recursive=1"
        try:
            tree = json.loads(_fetch_bytes(api_url, timeout=20).decode("utf-8"))
            for item in tree.get("tree", []):
                p = item.get("path", "")
                name = Path(p).name
                if name in ("DCTCP_CDF", "VL2_CDF", "FB_CDF") and name not in found:
                    found[name] = (br, p)
            if found:
                break
        except Exception:
            continue
    return found


def main() -> None:
    downloaded: list[tuple[str, str, int]] = []

    # 1. Empirical CDFs
    emp_paths = _find_empirical_paths()
    for name in ("DCTCP_CDF", "VL2_CDF", "FB_CDF"):
        dest = EMP_DIR / name
        if name in emp_paths:
            br, rel_path = emp_paths[name]
            url = _download_github_file("datacenter/empirical-traffic-gen", rel_path, dest, branches=(br,))
            downloaded.append((str(dest.relative_to(ROOT)), url, dest.stat().st_size))
        else:
            # Fallback: export exact published table from dc_traffic_loader
            from src.data.dc_traffic_loader import get_builtin_empirical_cdf

            cdf = get_builtin_empirical_cdf(name)
            dest.parent.mkdir(parents=True, exist_ok=True)
            lines = [f"{int(v)} {p:.6f}\n" for v, p in zip(cdf.values_bytes, cdf.cdf_probs)]
            dest.write_text("".join(lines), encoding="utf-8")
            downloaded.append((str(dest.relative_to(ROOT)), "builtin://dc_traffic_loader._BUILTIN_CDF_TABLES", dest.stat().st_size))

    # 2. Alibaba clusterdata traces
    ali_files = [
        "cluster-trace-gpu-v2020/simulator/traces/pai/pai_job_no_estimate_100K.csv",
        "cluster-trace-v2026-GenAI/qps.tar.gz",
        "cluster-trace-v2026-GenAI/lora_request_trace.csv",
    ]
    for rel_path in ali_files:
        dest = ALI_DIR / rel_path
        url = _download_github_file("alibaba/clusterdata", rel_path, dest, branches=("master", "main"))
        downloaded.append((str(dest.relative_to(ROOT)), url, dest.stat().st_size))

    # 3. Write data/README.md
    readme_lines = [
        "# GreenNet-RL Yerel Veri Setleri (`data/`)\n\n",
        "Bu klasör, `src/data/dc_traffic_loader.py` tarafından kullanılan tüm ampirik veri merkezi ",
        "akış boyutu dağılımlarını (CDF) ve Alibaba küme zaman serisi izlerini içerir.\n\n",
        "| Yerel Dosya | Boyut (Bayt) | Kaynak |\n",
        "|---|---:|---|\n",
    ]
    for rel, src_url, sz in downloaded:
        readme_lines.append(f"| `{rel}` | {sz:,} | {src_url} |\n")

    readme_lines.append(
        "\n## Kullanım\n"
        "```python\n"
        "from src.data.dc_traffic_loader import discover_empirical_cdfs, discover_cluster_traces\n"
        "cdfs = discover_empirical_cdfs('data/empirical-traffic-gen')\n"
        "traces = discover_cluster_traces('data/alibaba-clusterdata')\n"
        "```\n"
    )
    (DATA_DIR / "README.md").write_text("".join(readme_lines), encoding="utf-8")

    for rel, src_url, sz in downloaded:
        print(f"OK: {rel} ({sz:,} bytes) <- {src_url}")


if __name__ == "__main__":
    main()
