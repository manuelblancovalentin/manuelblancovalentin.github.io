# Updating Nodus releases

The product metadata, selected installer, exact package version, public links and citation
live in `_data/nodus.json`. This file is also Jekyll's `site.data.nodus` source.

Check production publication (no writes):

```sh
python3 scripts/sync_nodus_release.py
```

Import a verified release and switch the installation widget:

```sh
python3 scripts/sync_nodus_release.py --apply
```

The importer defaults to a pending version when one is configured, or the current verified
release otherwise. For a later release, pass its exact version with `--version`.
Python 3.10+ and Git are sufficient; there are no Python
dependencies. A pending release exits 2 and leaves installation/documentation data intact.

The importer checks the version-specific **production** PyPI JSON API, downloadable
distribution metadata, and the public GitHub Releases list, including prereleases. A branch,
commit, tag by itself, draft, or TestPyPI upload cannot enable PyPI commands. It independently
resolves the published release tag, fetches that exact commit into a temporary checkout, and
runs that release's `tools/export_docs.py`.

The original bundle is retained under `nodus/docs/<version>/`. Every manifest hash, page's
version, permalink, source ref and commit is checked before metadata changes. Existing version
bundles are immutable. Jekyll applies the documentation layout through a scoped default;
generated Markdown is never edited. `/nodus/docs/latest/` and `/nodus/docs/` redirect to the
current verified overview. Older version URLs remain available.

Each documentation version also gets a root redirect to its own overview, generated under
`_pages/nodus-docs-versions/` so the exported bundle stays immutable. Verified citations are
snapshotted per version in the same metadata file; archived citation pages keep their own DOI.

Zenodo links are added only when a candidate in the released citation metadata or GitHub
Release body resolves to a public, submitted record with the exact version and related
GitHub Release or tagged-source URL. Rerun the importer after archival to add a DOI that was not ready when the
package was first published. No placeholder DOI is generated.

The version citation is Zenodo's actual BibTeX export, checked against the record's title,
creators, version and DOI. The project DOI badge uses the independently verified concept DOI.
The current documentation citation view uses these published registry metadata; the original
tagged citation notes remain byte-for-byte in the exported bundle and at the source link.
The importer may discover a new version DOI through the published concept record, but only
after verifying the exact version and tagged repository relationship.

After import, build Jekyll and verify the installation widget, all three copy buttons, badge,
documentation navigation and versioned assets in desktop/mobile layouts. The primary commands
come from the version in the same metadata file:

```text
pipx install "nodus==<verified-version>"
uv tool install "nodus==<verified-version>"
python -m pip install "nodus==<verified-version>"
```

Validate the installed package with `nodus --version` and `nodus doctor`. The latter reports
machine-specific isolation and logout-survival settings and may report warnings.

The importer does not commit, push or deploy. Publishing the website remains a separate
reviewed action. Development installations belong in the released technical documentation,
not the primary installation selector after publication.
