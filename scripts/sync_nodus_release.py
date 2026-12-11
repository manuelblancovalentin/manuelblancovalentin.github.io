#!/usr/bin/env python3
"""Verify a public Nodus release, then import its untouched documentation bundle.

Check only: python3 scripts/sync_nodus_release.py
Import:     python3 scripts/sync_nodus_release.py --apply
Requires Python 3.10+ and Git. Does not commit, push, publish or change hosting.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
METADATA = ROOT / "_data/nodus.json"
REPOSITORY = "https://github.com/manuelblancovalentin/nodus"
API = "https://api.github.com/repos/manuelblancovalentin/nodus"


class PendingRelease(Exception):
    """The requested release has not yet passed both public publication gates."""


def get_json(url: str, missing_ok: bool = False) -> dict | list | None:
    request = urllib.request.Request(url, headers={"User-Agent": "nodus-website-release-sync"})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        if missing_ok and error.code == 404:
            return None
        raise


def get_text(url: str) -> str:
    request = urllib.request.Request(url, headers={"User-Agent": "nodus-website-release-sync"})
    with urllib.request.urlopen(request, timeout=30) as response:
        return response.read().decode("utf-8")


def published_bibtex(record: dict) -> str:
    """Retain Zenodo's actual export, checking its identity against the JSON record."""
    doi = record["doi"]
    record_id = doi.rsplit(".", 1)[1]
    text = get_text(f"https://zenodo.org/records/{record_id}/export/bibtex")
    fields = dict(re.findall(r"\b(author|title|version|doi|url)\s*=\s*\{([^{}]*)\}", text, re.S))
    metadata = record["metadata"]
    normalize = lambda value: " ".join(value.split())
    authors = " and ".join(creator["name"] for creator in metadata["creators"])
    if (fields.get("doi") != doi or fields.get("url") != f"https://doi.org/{doi}" or
        fields.get("version", "").removeprefix("v") != metadata["version"].removeprefix("v") or
        normalize(fields.get("title", "")) != normalize(metadata["title"]) or
        normalize(fields.get("author", "")) != normalize(authors)):
        raise ValueError("Zenodo BibTeX does not match its published record")
    return text


def published_release(version: str) -> tuple[dict, dict]:
    """Use the version-specific production API and releases list, including prereleases."""
    package = get_json(f"https://pypi.org/pypi/nodus/{version}/json", missing_ok=True)
    if package is None:
        raise PendingRelease(f"Production PyPI has not published nodus {version}.")
    if package["info"]["name"].lower() != "nodus" or package["info"]["version"] != version:
        raise ValueError("PyPI package identity/version does not match the requested release")
    distributions = [file for file in package.get("urls", []) if not file.get("yanked")]
    if not distributions or any(not re.fullmatch(r"[a-f0-9]{64}", file.get("digests", {}).get("sha256", "")) for file in distributions):
        raise PendingRelease("PyPI has no usable, hashed distribution files for this version.")
    tag = f"v{version}"
    page = 1
    while True:
        releases = get_json(f"{API}/releases?per_page=100&page={page}")
        for release in releases:
            if release["tag_name"] == tag and not release["draft"] and release.get("published_at"):
                if release.get("html_url") != f"{REPOSITORY}/releases/tag/{tag}":
                    raise ValueError("GitHub Release URL does not match the public repository/tag")
                return package, release
        if len(releases) < 100:
            raise PendingRelease(f"GitHub has no published Release for {tag}; a tag or draft is insufficient.")
        page += 1


def release_commit(tag: str) -> str:
    target = get_json(f"{API}/git/ref/tags/{tag}")["object"]
    for _ in range(10):
        if target["type"] == "commit" and re.fullmatch(r"[a-f0-9]{40}", target["sha"]):
            return target["sha"]
        if target["type"] != "tag":
            break
        target = get_json(f"{API}/git/tags/{target['sha']}")["object"]
    raise ValueError("The published release tag does not resolve to a commit")


def validate_bundle(bundle: Path, version: str, commit: str) -> dict:
    """Validate every original byte and its versioned front matter before installation."""
    manifest = json.loads((bundle / "manifest.json").read_text())
    expected = {"name": "nodus", "version": version, "commit": commit,
                "ref": f"v{version}", "base": f"/nodus/docs/{version}"}
    for key, value in expected.items():
        if manifest.get(key) != value:
            raise ValueError(f"Documentation manifest {key} mismatch")
    if not manifest.get("pages") or not manifest.get("assets"):
        raise ValueError("Documentation bundle is empty")
    files = {"manifest.json"}
    for kind in ("pages", "assets"):
        for item in manifest[kind]:
            name = item["slug"] + ".md" if kind == "pages" else item["name"]
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name):
                raise ValueError("Unsafe filename in documentation manifest")
            relative = f"{kind}/{name}"
            if relative in files:
                raise ValueError("Duplicate file in documentation manifest")
            files.add(relative)
            path = bundle / relative
            if path.is_symlink() or not path.is_file():
                raise ValueError(f"Missing or unsafe bundle file: {relative}")
            content = path.read_bytes()
            if hashlib.sha256(content).hexdigest() != item["sha256"]:
                raise ValueError(f"Documentation hash mismatch: {relative}")
            if kind == "pages":
                text = content.decode("utf-8")
                if not text.startswith("---\n"):
                    raise ValueError(f"Missing generated front matter: {relative}")
                front = text.split("---\n", 2)[1]
                fields = {key: json.loads(value) for key, value in
                          (line.split(": ", 1) for line in front.splitlines())}
                if (fields.get("nodus_version") != version or
                    fields.get("permalink") != f"{expected['base']}/{item['slug']}/" or
                    fields.get("title") != item["title"] or
                    fields.get("nav_order") != item["nav_order"] or
                    not fields.get("source") or
                    any(not url.startswith(f"{REPOSITORY}/blob/v{version}/") for url in fields["source"])):
                    raise ValueError(f"Generated page metadata mismatch: {relative}")
    actual = {str(path.relative_to(bundle)) for path in bundle.rglob("*") if path.is_file()}
    if actual != files or any(path.is_symlink() for path in bundle.rglob("*")):
        raise ValueError("Unlisted or unsafe files in documentation bundle")
    return manifest


def verified_zenodo(version: str, release: dict, checkout: Path) -> dict | None:
    """A DOI string is only a candidate until its public Zenodo record agrees."""
    citation = checkout / "CITATION.cff"
    text = release.get("body") or ""
    if citation.exists():
        text += "\n" + citation.read_text()
    candidates = set(re.findall(r"10\.5281/zenodo\.(\d+)", text))
    for record_id in sorted(candidates, reverse=True):
        try:
            record = get_json(f"https://zenodo.org/api/records/{record_id}", missing_ok=True)
        except (OSError, ValueError):
            # Archival can follow package publication; unavailable citations stay hidden.
            continue
        if not record:
            continue
        metadata = record.get("metadata", {})
        links = [item.get("identifier", "").rstrip("/")
                 for item in metadata.get("related_identifiers", [])]
        candidate_doi = f"10.5281/zenodo.{record_id}"
        doi = record.get("doi", "")
        identity_matches = doi == candidate_doi or (
            record.get("conceptdoi") == candidate_doi and re.fullmatch(r"10\.5281/zenodo\.\d+", doi))
        release_links = {release["html_url"], f"{REPOSITORY}/tree/v{version}"}
        if (identity_matches and record.get("submitted") is True and
            metadata.get("version", "").removeprefix("v") == version and
            release_links.intersection(links)):
            record_id = doi.rsplit(".", 1)[1]
            result = {"doi": doi, "url": f"https://doi.org/{doi}",
                "record": f"https://zenodo.org/records/{record_id}",
                "metadata": {key: metadata[key] for key in ("title", "creators", "version", "publication_date")},
                "bibtex": published_bibtex(record)}
            concept = record.get("conceptdoi", "")
            if re.fullmatch(r"10\.5281/zenodo\.\d+", concept):
                parent = get_json(f"https://zenodo.org/api/records/{concept.rsplit('.', 1)[1]}", missing_ok=True)
                parent_links = [item.get("identifier", "") for item in (parent or {}).get("metadata", {}).get("related_identifiers", [])]
                if (parent and parent.get("submitted") is True and parent.get("conceptdoi") == concept and
                    any(url.startswith((REPOSITORY + "/tree/", REPOSITORY + "/releases/tag/")) for url in parent_links)):
                    result.update({"concept_doi": concept, "concept_url": f"https://doi.org/{concept}"})
            return result
    return None


def release_metadata(current: dict, version: str, commit: str, package: dict,
                     release: dict, manifest: dict, zenodo: dict | None) -> dict:
    updated = copy.deepcopy(current)
    # Keep published citation snapshots with their documentation version.
    for previous in updated["docs"]["versions"]:
        if previous["version"] == current["release"]["version"] and current["release"].get("published"):
            previous.update({"tag": current["release"]["tag"], "release_url": current["links"]["releases"],
                             "citation": current["citation"], "zenodo": copy.deepcopy(current.get("zenodo"))})
    if version != current["release"]["version"]:
        updated["release"].pop("summary", None)
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    updated["release"].update({"version": version, "tag": f"v{version}", "source_commit": commit,
        "published": True, "pending_version": None, "verified_on": now,
        "note": "This public alpha is available on PyPI. Keep the exact version pin: an unpinned install can still select legacy 0.1.1.",
        "verification": {"pypi_json": f"https://pypi.org/pypi/nodus/{version}/json",
            "github_release_id": release["id"], "published_at": release["published_at"],
            "distributions": [{"filename": file["filename"], "sha256": file["digests"]["sha256"]}
                              for file in package["urls"] if not file.get("yanked")]}})
    updated["install"]["source"] = "pypi"
    updated["install"]["default"] = "pipx"
    help_text = {
        "pipx": "Recommended for general CLI use. An isolated tool; jobs keep the environment you submit from.",
        "uv": "An alternative for uv users. Installs an isolated command-line tool.",
        "pip": "For Python API users: run inside an activated virtual environment."
    }
    for method in updated["install"]["methods"]:
        method["help"] = help_text[method["id"]]
    base = manifest["base"]
    updated["docs"].update({"version": version, "base": base})
    versions = updated["docs"]["versions"]
    if not any(item["version"] == version for item in versions):
        versions.insert(0, {"version": version, "base": base, "commit": commit})
    updated["links"].update({"docs": "/nodus/docs/latest/", "install": f"{base}/install/",
        "cli": f"{base}/cli-reference/", "python": f"{base}/python-reference/",
        "examples": f"{base}/examples/", "accounting": f"{base}/how-it-works/",
        "releases": release["html_url"], "pypi": f"https://pypi.org/project/nodus/{version}/",
        "license": f"{REPOSITORY}/blob/v{version}/LICENSE",
        "demo_source": f"{REPOSITORY}/blob/v{version}/docs/demo/record.py"})
    updated["links"].pop("zenodo", None)
    updated.pop("zenodo", None)
    if zenodo:
        updated["zenodo"] = zenodo
        updated["links"]["zenodo"] = zenodo["record"]
    # Version comes from the same verified metadata as the installation widget.
    updated["citation"] = zenodo["bibtex"] if zenodo else ("@software{blanco_valentin_nodus,\n"
        "  author = {Blanco Valentin, Manuel},\n"
        "  title = {nodus: a daemonless job runner and process observer for Linux},\n"
        f"  version = {{{version}}},\n  url = {{{release['html_url']}}},\n"
        + (f"  doi = {{{zenodo['doi']}}},\n" if zenodo else "")
        + f"  year = {{{release['published_at'][:4]}}}\n" + "}\n")
    for item in versions:
        if item["version"] == version:
            item.update({"tag": f"v{version}", "release_url": release["html_url"],
                         "citation": updated["citation"], "zenodo": copy.deepcopy(zenodo)})
    if any(page["slug"] == "deploy" for page in manifest.get("pages", [])):
        updated["links"]["deploy"] = f"{base}/deploy/"
        updated["install"]["server"] = {"command": "sudo pipx install --global", "minimum_pipx": "1.5"}
    else:
        updated["links"].pop("deploy", None)
        updated["install"].pop("server", None)
    return updated


def write_version_roots(metadata: dict, root: Path = ROOT) -> None:
    """Redirect each version root without adding files to immutable exported bundles."""
    redirects = root / "_pages/nodus-docs-versions"
    redirects.mkdir(parents=True, exist_ok=True)
    for entry in metadata["docs"]["versions"]:
        version = entry["version"]
        if not re.fullmatch(r"\d+\.\d+\.\d+(?:(?:a|b|rc)\d+)?", version):
            raise ValueError("Unsafe documentation redirect version")
        text = ('---\nlayout: nodus_docs_redirect\ntitle: Nodus documentation\n'
                f'permalink: {entry["base"]}/\nnodus_target_version: {version}\n---\n')
        (redirects / f"{version}.html").write_text(text)


def run_git(checkout: Path, *arguments: str) -> str:
    result = subprocess.run(["git", *arguments], cwd=checkout, check=True, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return result.stdout.strip()


def sync(version: str, apply: bool) -> None:
    if not re.fullmatch(r"\d+\.\d+\.\d+(?:(?:a|b|rc)\d+)?", version):
        raise ValueError("Expected a concrete release version, such as 0.2.0a2")
    current = json.loads(METADATA.read_text())
    package, release = published_release(version)
    tag = f"v{version}"
    commit = release_commit(tag)
    print(f"Verified production PyPI and published GitHub Release: {tag} ({commit}).")
    if not apply:
        print("Check only: no files changed. Use --apply to validate and import the release docs.")
        return
    with tempfile.TemporaryDirectory(prefix="nodus-release-") as temporary:
        checkout = Path(temporary) / "source"
        checkout.mkdir()
        run_git(checkout, "init", "--quiet")
        run_git(checkout, "remote", "add", "origin", REPOSITORY + ".git")
        run_git(checkout, "fetch", "--quiet", "--depth=1", "origin", f"refs/tags/{tag}")
        run_git(checkout, "checkout", "--quiet", "--detach", "FETCH_HEAD")
        if run_git(checkout, "rev-parse", "HEAD") != commit:
            raise ValueError("Fetched tag commit differs from the independently verified GitHub ref")
        bundle = Path(temporary) / "bundle"
        subprocess.run([sys.executable, str(checkout / "tools/export_docs.py"),
                        "--out", str(bundle), "--base", f"/nodus/docs/{version}", "--ref", tag],
                       cwd=checkout, check=True)
        manifest = validate_bundle(bundle, version, commit)
        zenodo = verified_zenodo(version, release, checkout)
        updated = release_metadata(current, version, commit, package, release, manifest, zenodo)
        target = ROOT / "nodus/docs" / version
        if target.exists():
            existing = validate_bundle(target, version, commit)
            if existing != manifest:
                raise ValueError("Refusing to replace an existing version's documentation")
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix=".nodus-import-", dir=target.parent) as staging:
                staged = Path(staging) / version
                shutil.copytree(bundle, staged)
                validate_bundle(staged, version, commit)
                staged.rename(target)
        metadata_staging = METADATA.with_suffix(".json.tmp")
        metadata_staging.write_text(json.dumps(updated, indent=2, ensure_ascii=False) + "\n")
        write_version_roots(updated)
        metadata_staging.replace(METADATA)
    print(f"Imported {len(manifest['pages'])} original documentation pages for {tag}; all hashes verified.")
    print("Installation widget now selects the pinned PyPI distribution, with pipx as default.")
    if zenodo:
        print("Verified Zenodo DOI: " + zenodo["doi"])
    print("Local files only. Build and review before committing or publishing.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", help="Exact release; defaults to the pending or current metadata version")
    parser.add_argument("--apply", action="store_true", help="Import and update local files after verification")
    args = parser.parse_args()
    metadata = json.loads(METADATA.read_text())
    version = args.version or metadata["release"].get("pending_version") or metadata["release"]["version"]
    try:
        sync(version, args.apply)
    except PendingRelease as error:
        print("Pending: " + str(error))
        print("Current installation guidance and documentation have not changed.")
        return 2
    except (ValueError, OSError, KeyError, subprocess.CalledProcessError) as error:
        print("Release import failed: " + str(error), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
