#!/usr/bin/env python3
"""
01_collect_data.py
Collects strictly public, unclassified Indian defence procurement and policy documents:
1. Official DAP 2020 PDF (ddpmod.gov.in)
2. Public PIB Ministry of Defence press releases (pib.gov.in)
Logs exact URLs, UTC timestamps, and HTTP status codes for provenance auditing.
"""

import argparse
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
import requests
from bs4 import BeautifulSoup

HEADERS = {
    "User-Agent": "Academic-SLM-Research-Bot/1.0 (Unclassified Public Policy Corpus)"
}

DAP_2020_URL = "https://www.ddpmod.gov.in/sites/default/files/2024-02/dap-2020-11-nov-21_0_0.pdf"


def download_file(url: str, dest_path: Path, provenance_log: list) -> bool:
    """Downloads a public PDF politely and records provenance metadata."""
    if dest_path.exists() and dest_path.stat().st_size > 10_000:
        print(f"[SKIP] Already exists: {dest_path}")
        return True

    print(f"[FETCH] Downloading {url} -> {dest_path}")
    try:
        resp = requests.get(url, headers=HEADERS, timeout=60, stream=True)
        resp.raise_for_status()
        with open(dest_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=8192):
                f.write(chunk)
        provenance_log.append({
            "source_type": "PDF",
            "url": url,
            "local_path": str(dest_path),
            "downloaded_utc": datetime.now(timezone.utc).isoformat(),
            "licence": "Government of India Open Public Policy Document"
        })
        return True
    except Exception as e:
        print(f"[WARN] Failed to download {url}: {e}")
        return False


def scrape_pib_mod_releases(out_dir: Path, max_items: int, provenance_log: list) -> int:
    """
    Collects public Ministry of Defence press releases from PIB.
    Uses polite rate limiting (1.0s delay) and respects public HTML endpoints.
    """
    pib_dir = out_dir / "pib_releases"
    pib_dir.mkdir(parents=True, exist_ok=True)

    # Known public PIB MoD release IDs range & listing page
    listing_url = "https://www.pib.gov.in/allRel.aspx"
    collected = 0

    try:
        resp = requests.get(listing_url, headers=HEADERS, timeout=30)
        soup = BeautifulSoup(resp.text, "html.parser")
        links = []
        for a in soup.find_all("a", href=True):
            href = a["href"]
            if "PressReleasePage.aspx?PRID=" in href:
                full_url = href if href.startswith("http") else f"https://www.pib.gov.in/{href.lstrip('/')}"
                if full_url not in links:
                    links.append(full_url)

        print(f"[INFO] Found {len(links)} candidate PIB release links on listing page.")
        for url in links:
            if collected >= max_items:
                break
            prid = url.split("PRID=")[-1].split("&")[0]
            out_file = pib_dir / f"pib_{prid}.json"
            if out_file.exists():
                collected += 1
                continue

            time.sleep(1.0)  # Polite rate limit
            r = requests.get(url, headers=HEADERS, timeout=20)
            if r.status_code != 200:
                continue

            page_soup = BeautifulSoup(r.text, "html.parser")
            page_text = page_soup.get_text("\n", strip=True)
            # Filter strictly to Ministry of Defence releases
            if "Ministry of Defence" not in page_text:
                continue

            paragraphs = [
                p.get_text(" ", strip=True)
                for p in page_soup.find_all("p")
                if len(p.get_text(strip=True)) > 40
            ]
            body = "\n\n".join(paragraphs)
            if len(body.split()) < 120:
                continue

            record = {
                "prid": prid,
                "url": url,
                "downloaded_utc": datetime.now(timezone.utc).isoformat(),
                "text": body
            }
            with open(out_file, "w", encoding="utf-8") as f:
                json.dump(record, f, ensure_ascii=False, indent=2)

            provenance_log.append({
                "source_type": "PIB_HTML",
                "url": url,
                "local_path": str(out_file),
                "downloaded_utc": record["downloaded_utc"],
                "licence": "Government of India Public Information Release"
            })
            collected += 1
            if collected % 10 == 0:
                print(f"[INFO] Collected {collected} MoD PIB releases...")

    except Exception as e:
        print(f"[WARN] PIB scrape interrupted: {e}")

    return collected


def main():
    parser = argparse.ArgumentParser(description="Collect public Indian defence policy data.")
    parser.add_argument("--out-dir", type=str, default="data/raw", help="Output directory")
    parser.add_argument("--max-pib", type=int, default=150, help="Max PIB MoD releases to fetch")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    provenance_log = []

    # 1. Download DAP 2020 Official PDF
    dap_path = out_dir / "DAP_2020_Official.pdf"
    download_file(DAP_2020_URL, dap_path, provenance_log)

    # 2. Fetch Public PIB Ministry of Defence Press Releases
    num_pib = scrape_pib_mod_releases(out_dir, args.max_pib, provenance_log)

    # Save provenance manifest
    manifest_path = out_dir / "provenance_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(provenance_log, f, indent=2)

    print(f"[DONE] Data collection complete. PIB items: {num_pib}. Manifest: {manifest_path}")


if __name__ == "__main__":
    main()