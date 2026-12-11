"""Release gates and immutable documentation provenance; no network or publication."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

SPEC = importlib.util.spec_from_file_location("nodus_release", Path(__file__).parents[1] / "scripts/sync_nodus_release.py")
sync = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(sync)
VERSION = "0.2.0a2"
COMMIT = "1" * 40
PACKAGE = {"info": {"name": "nodus", "version": VERSION}, "urls": [
    {"filename": "nodus-0.2.0a2-py3-none-any.whl", "digests": {"sha256": "2" * 64}, "yanked": False}]}
RELEASE = {"id": 123, "tag_name": "v" + VERSION, "draft": False, "prerelease": True,
    "published_at": "2026-12-10T20:00:00Z", "html_url": sync.REPOSITORY + "/releases/tag/v" + VERSION}


def bundle_fixture(path):
    (path / "pages").mkdir(); (path / "assets").mkdir()
    front = {"title": "Overview", "nav_order": 1, "permalink": f"/nodus/docs/{VERSION}/overview/",
             "nodus_version": VERSION, "source": [sync.REPOSITORY + f"/blob/v{VERSION}/docs/overview.md"]}
    text = "---\n" + "".join(f"{key}: {json.dumps(value)}\n" for key, value in front.items()) + "---\n\nOriginal docs.\n"
    (path / "pages/overview.md").write_text(text); (path / "assets/logo.png").write_bytes(b"synthetic fixture")
    manifest = {"name": "nodus", "version": VERSION, "commit": COMMIT, "ref": "v" + VERSION,
                "base": f"/nodus/docs/{VERSION}", "pages": [{"slug": "overview", "title": "Overview", "nav_order": 1,
                "sha256": hashlib.sha256(text.encode()).hexdigest()}], "assets": [{"name": "logo.png",
                "sha256": hashlib.sha256(b"synthetic fixture").hexdigest()}]}
    (path / "manifest.json").write_text(json.dumps(manifest))
    return manifest


class PublicationTests(unittest.TestCase):
    def test_missing_production_package_blocks_even_if_tag_exists(self):
        with patch.object(sync, "get_json", return_value=None), self.assertRaises(sync.PendingRelease):
            sync.published_release(VERSION)

    def test_published_prerelease_is_accepted(self):
        with patch.object(sync, "get_json", side_effect=[PACKAGE, [RELEASE]]) as request:
            self.assertEqual(sync.published_release(VERSION), (PACKAGE, RELEASE))
            self.assertIn("/releases?per_page=100", request.call_args.args[0])

    def test_draft_or_unpublished_release_is_rejected(self):
        for changes in ({"draft": True}, {"published_at": None}):
            release = {**RELEASE, **changes}
            with self.subTest(changes=changes), patch.object(sync, "get_json", side_effect=[PACKAGE, [release]]), self.assertRaises(sync.PendingRelease):
                sync.published_release(VERSION)

    def test_yanked_distributions_are_not_a_public_install_target(self):
        package = copy.deepcopy(PACKAGE); package["urls"][0]["yanked"] = True
        with patch.object(sync, "get_json", return_value=package), self.assertRaises(sync.PendingRelease):
            sync.published_release(VERSION)

    def test_pending_import_does_not_mutate_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            metadata = Path(directory) / "nodus.json"; metadata.write_text('{"sentinel": true}')
            with patch.object(sync, "METADATA", metadata), patch.object(sync, "published_release", side_effect=sync.PendingRelease("pending")), self.assertRaises(sync.PendingRelease):
                sync.sync(VERSION, apply=True)
            self.assertEqual(metadata.read_text(), '{"sentinel": true}')


class BundleTests(unittest.TestCase):
    def test_wrong_front_matter_is_rejected_even_with_updated_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory); manifest = bundle_fixture(path)
            page = path / "pages/overview.md"
            page.write_text(page.read_text().replace('nodus_version: "0.2.0a2"', 'nodus_version: "0.1.1"'))
            manifest["pages"][0]["sha256"] = hashlib.sha256(page.read_bytes()).hexdigest()
            (path / "manifest.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "page metadata mismatch"):
                sync.validate_bundle(path, VERSION, COMMIT)

    def test_valid_bundle_and_tampered_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory); manifest = bundle_fixture(path)
            self.assertEqual(sync.validate_bundle(path, VERSION, COMMIT), manifest)
            with (path / "pages/overview.md").open("a") as page: page.write("Changed")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                sync.validate_bundle(path, VERSION, COMMIT)

    def test_wrong_version_commit_ref_and_page_metadata_are_rejected(self):
        for key in ["version", "commit", "ref", "base"]:
            with self.subTest(key=key), tempfile.TemporaryDirectory() as directory:
                path = Path(directory); manifest = bundle_fixture(path); manifest[key] = "wrong"
                (path / "manifest.json").write_text(json.dumps(manifest))
                with self.assertRaisesRegex(ValueError, "mismatch"):
                    sync.validate_bundle(path, VERSION, COMMIT)

    def test_path_traversal_and_unlisted_files_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory); manifest = bundle_fixture(path)
            manifest["assets"][0]["name"] = "../../private"
            (path / "manifest.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "Unsafe filename"):
                sync.validate_bundle(path, VERSION, COMMIT)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory); bundle_fixture(path); (path / "unexpected").write_text("no")
            with self.assertRaisesRegex(ValueError, "Unlisted"):
                sync.validate_bundle(path, VERSION, COMMIT)

    def test_metadata_switch_uses_one_version_and_no_unverified_doi(self):
        current = json.loads(sync.METADATA.read_text())
        manifest = {"base": f"/nodus/docs/{VERSION}"}
        updated = sync.release_metadata(current, VERSION, COMMIT, PACKAGE, RELEASE, manifest, None)
        self.assertEqual(updated["install"]["source"], "pypi")
        self.assertEqual(updated["install"]["default"], "pipx")
        self.assertEqual(updated["release"]["version"], updated["docs"]["version"])
        self.assertNotIn("zenodo", updated["links"])
        self.assertNotIn("doi =", updated["citation"])
        self.assertEqual(current, json.loads(sync.METADATA.read_text()))


class CitationTests(unittest.TestCase):
    def test_concept_record_can_discover_only_the_matching_version(self):
        release = {**RELEASE, "body": "10.5281/zenodo.12344"}
        record = {"doi": "10.5281/zenodo.12345", "conceptdoi": "10.5281/zenodo.12344", "submitted": True,
                  "metadata": {"title": "nodus", "version": VERSION, "creators": [{"name": "Blanco Valentin, Manuel"}],
                  "publication_date": "2026-12-10", "related_identifiers": [{"identifier": RELEASE["html_url"]}]}}
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(sync, "get_json", return_value=record), patch.object(sync, "published_bibtex", return_value="verified export"):
                result = sync.verified_zenodo(VERSION, release, Path(directory))
                self.assertEqual(result["doi"], "10.5281/zenodo.12345")
                self.assertEqual(result["record"], "https://zenodo.org/records/12345")
            wrong = copy.deepcopy(record); wrong["metadata"]["version"] = "0.2.0a3"
            with patch.object(sync, "get_json", return_value=wrong):
                self.assertIsNone(sync.verified_zenodo(VERSION, release, Path(directory)))

    def test_doi_requires_matching_published_zenodo_record(self):
        release = {**RELEASE, "body": "Archive: https://doi.org/10.5281/zenodo.12345"}
        record = {"doi": "10.5281/zenodo.12345", "submitted": True, "metadata": {
            "version": VERSION, "title": "nodus", "creators": [{"name": "Blanco Valentin, Manuel"}],
            "publication_date": "2026-12-10", "related_identifiers": [{"identifier": RELEASE["html_url"]}]}}
        bibtex = ('@software{nodus, author = {Blanco Valentin, Manuel}, title = {nodus}, '
                  'version = {0.2.0a2}, doi = {10.5281/zenodo.12345}, url = {https://doi.org/10.5281/zenodo.12345}}\n')
        with tempfile.TemporaryDirectory() as directory:
            for changes in ({"submitted": False}, {"doi": "10.5281/zenodo.99999"},
                            {"metadata": {"version": "0.1.1"}}, {"metadata": {"version": VERSION}}):
                with self.subTest(changes=changes), patch.object(sync, "get_json", return_value={**record, **changes}):
                    self.assertIsNone(sync.verified_zenodo(VERSION, release, Path(directory)))
            with patch.object(sync, "get_json", return_value=record), patch.object(sync, "get_text", return_value=bibtex):
                self.assertEqual(sync.verified_zenodo(VERSION, release, Path(directory))["doi"], record["doi"])

    def test_published_bibtex_is_retained_and_doi_mismatch_is_rejected(self):
        record = {"doi": "10.5281/zenodo.12345", "metadata": {"title": "nodus", "version": VERSION,
                  "creators": [{"name": "Blanco Valentin, Manuel"}]}}
        text = ('@software{nodus, author = {Blanco Valentin, Manuel}, title = {nodus}, '
                'version = {v0.2.0a2}, doi = {10.5281/zenodo.12345}, url = {https://doi.org/10.5281/zenodo.12345}}\n')
        with patch.object(sync, "get_text", return_value=text):
            self.assertEqual(sync.published_bibtex(record), text)
        with patch.object(sync, "get_text", return_value=text.replace('doi = {10.5281/zenodo.12345}', 'doi = {10.5281/zenodo.99999}')):
            with self.assertRaisesRegex(ValueError, "BibTeX does not match"):
                sync.published_bibtex(record)

    def test_concept_doi_is_verified_separately_from_version_citation(self):
        release = {**RELEASE, "body": "10.5281/zenodo.12345"}
        record = {"doi": "10.5281/zenodo.12345", "conceptdoi": "10.5281/zenodo.12344", "submitted": True,
                  "metadata": {"title": "nodus", "version": VERSION, "creators": [{"name": "Blanco Valentin, Manuel"}],
                  "publication_date": "2026-12-10", "related_identifiers": [{"identifier": RELEASE["html_url"]}]}}
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(sync, "get_json", side_effect=[record, record]), patch.object(sync, "published_bibtex", return_value="published export"):
                result = sync.verified_zenodo(VERSION, release, Path(directory))
                self.assertEqual(result["doi"], "10.5281/zenodo.12345")
                self.assertEqual(result["concept_url"], "https://doi.org/10.5281/zenodo.12344")
                self.assertEqual(result["bibtex"], "published export")
            with patch.object(sync, "get_json", side_effect=[record, {**record, "conceptdoi": "10.5281/zenodo.99999"}]), patch.object(sync, "published_bibtex", return_value="published export"):
                self.assertNotIn("concept_url", sync.verified_zenodo(VERSION, release, Path(directory)))


class VersionHistoryTests(unittest.TestCase):
    def test_new_release_preserves_previous_citation_and_generates_both_roots(self):
        current = json.loads(sync.METADATA.read_text())
        current['release'].update({'version': VERSION, 'tag': 'v'+VERSION, 'published': True})
        current['docs']={'version':VERSION,'base':'/nodus/docs/'+VERSION,'versions':[{'version':VERSION,'base':'/nodus/docs/'+VERSION,'commit':COMMIT}]}
        current['citation']='previous verified citation'
        current['zenodo']={'doi':'10.5281/zenodo.12345'}
        next_version='0.2.0a3'
        package=copy.deepcopy(PACKAGE);package['info']['version']=next_version
        release={**RELEASE,'tag_name':'v'+next_version,'html_url':sync.REPOSITORY+'/releases/tag/v'+next_version}
        manifest={'base':'/nodus/docs/'+next_version,'pages':[{'slug':'deploy'}]}
        updated=sync.release_metadata(current,next_version,'3'*40,package,release,manifest,None)
        old=next(item for item in updated['docs']['versions'] if item['version']==VERSION)
        self.assertEqual(old['citation'],'previous verified citation')
        self.assertEqual(old['zenodo']['doi'],'10.5281/zenodo.12345')
        self.assertEqual(updated['install']['server']['command'],'sudo pipx install --global')
        with tempfile.TemporaryDirectory() as directory:
            sync.write_version_roots(updated,Path(directory))
            for version in [VERSION,next_version]:
                text=(Path(directory)/'_pages/nodus-docs-versions'/f'{version}.html').read_text()
                self.assertIn(f'permalink: /nodus/docs/{version}/',text)
                self.assertIn(f'nodus_target_version: {version}',text)
                self.assertNotIn('nodus_version:',text) # Root redirects must not appear in the page menu.


if __name__ == "__main__":
    unittest.main()
