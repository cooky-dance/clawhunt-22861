"""export_assets: confinement, authenticity and all-or-nothing output."""

import zipfile

import pytest

import tensorforge
from builder import (
    KEY, MIB, OTHER_KEY, legacy, load, manifest_bytes, package, rejected, sha, signature, symlink,
    tree, write_zip,
)

GOOD = {"a.txt": b"first", "m/n.txt": b"second"}


@pytest.fixture
def dest(tmp_path):
    folder = tmp_path / "work" / "out"
    folder.mkdir(parents=True)
    return folder


def refused(path, dest, **kwargs):
    """Instruction 4: a rejected package leaves no trace at all."""
    root = dest.parent.parent
    before = tree(root)
    with pytest.raises(tensorforge.CheckpointError):
        tensorforge.export_assets(path, dest, **kwargs)
    assert tree(root) == before


BAD_PATHS = [
    "../x", "../out_evil/x", "../out/x", "m/../../x", "m/../x", "..", ".", "./x", "m/./x",
    "/x", "//x", "m//x", "x/", "", "m\\x", "..\\x", "C:x", "C:/x", "x:y", "a\0b",
]


@pytest.mark.parametrize("name", BAD_PATHS, ids=repr)
def test_bad_path(tmp_path, dest, name):  # FORMAT 7
    path = package(tmp_path / "a", assets={**GOOD, name: b"evil"})
    refused(path, dest)
    rejected(path)


def test_absolute_path(tmp_path, dest):  # FORMAT 7
    refused(package(tmp_path / "a", assets={**GOOD, str(tmp_path / "x"): b"evil"}), dest)


def test_sibling_directory_exists(tmp_path, dest):
    (dest.parent / "out_evil").mkdir()
    refused(package(tmp_path / "a", assets={"../out_evil/x": b"evil"}), dest)


@pytest.mark.parametrize("name", ["a.txt", "m/n.txt"])
@pytest.mark.parametrize("key", [None, KEY])
def test_wrong_digest(tmp_path, dest, name, key):  # FORMAT 1 and 7
    digests = {k: sha(v) for k, v in GOOD.items()}
    digests[name] = sha(b"something else")
    refused(_with_digests(tmp_path / "a", digests), dest, key=key)


def _with_digests(path, digests, contents=GOOD):
    manifest = manifest_bytes(assets=digests)
    return write_zip(path, [("manifest.json", manifest), ("manifest.sig", signature(manifest)),
                            *(("assets/" + k, v) for k, v in contents.items())])


@pytest.mark.parametrize("digest", [sha(b"first").upper(), sha(b"first")[:-1], "", None, 1, [],
                                    {"sha256": sha(b"first")}], ids=repr)
def test_malformed_digest(tmp_path, dest, digest):  # FORMAT 1: lowercase hex SHA-256
    assert sha(b"first") != sha(b"first").upper()
    refused(_with_digests(tmp_path / "a", {"a.txt": digest, "m/n.txt": sha(b"second")}), dest)


@pytest.mark.parametrize("key", [None, KEY])
def test_unlisted_asset(tmp_path, dest, key):  # FORMAT 7: every member is listed
    path = _with_digests(tmp_path / "a", {"a.txt": sha(b"first")})
    refused(path, dest, key=key)
    rejected(path, key=key)


def test_only_unlisted_assets(tmp_path, dest):  # FORMAT 7, without an "assets" field
    refused(package(tmp_path / "a", extra=[("assets/x", b"evil")]), dest)


def test_missing_asset(tmp_path, dest):  # FORMAT 7: every listed asset exists
    digests = {k: sha(v) for k, v in GOOD.items()}
    path = _with_digests(tmp_path / "a", {**digests, "z": sha(b"")})
    refused(path, dest)
    rejected(path)


def test_duplicate_asset(tmp_path, dest):  # FORMAT 1: names are unique
    refused(package(tmp_path / "a", assets=GOOD, extra=[("assets/a.txt", b"evil!")]), dest)
    refused(package(tmp_path / "b", assets=GOOD, extra=[("assets/a.txt", b"first")]), dest)


@pytest.mark.parametrize("names", [("a", "a/b"), ("a/b", "a"), ("m/a", "m/a/b/c")], ids=str)
def test_file_and_directory_conflict(tmp_path, dest, names):
    """FORMAT 7: no asset path is a directory of another one."""
    path = package(tmp_path / "a", assets={**GOOD, **{name: b"x" for name in names}})
    refused(path, dest)
    rejected(path)


def test_similar_paths_do_not_conflict(tmp_path, dest):  # FORMAT 7: compared by component
    assets = {"a": b"1", "ab/c": b"2", "a.b": b"3", "a-/x": b"4", "m/a": b"5", "m/ab/c": b"6"}
    path = package(tmp_path / "a", assets=assets)
    load(path)
    assert tensorforge.export_assets(path, dest) == sorted(assets)
    assert {k: v for k, v in tree(dest).items() if v != "dir"} == assets


def test_load_checks_asset_digest(tmp_path):
    """FORMAT 1: the manifest holds the SHA-256 of the asset; instruction 1."""
    rejected(_with_digests(tmp_path / "a", {"a.txt": sha(b"first"), "m/n.txt": sha(b"other")}))


def test_load_checks_asset_sizes(tmp_path):  # FORMAT 7 and instruction 1
    rejected(package(tmp_path / "a", assets={"x": bytes(16 * MIB + 1)},
                     compression=zipfile.ZIP_DEFLATED))
    assets = {f"f{i}": bytes(16 * MIB) for i in range(4)}
    rejected(package(tmp_path / "b", assets={**assets, "x": b"1"},
                     compression=zipfile.ZIP_DEFLATED))


# --- sizes (FORMAT 7) -------------------------------------------------------

def test_asset_size_limit(tmp_path, dest):  # exactly 16 MiB, then one byte more
    path = package(tmp_path / "a", assets={"x": bytes(16 * MIB)},
                   compression=zipfile.ZIP_DEFLATED)
    assert tensorforge.export_assets(path, dest) == ["x"]
    assert (dest / "x").stat().st_size == 16 * MIB
    (dest / "x").unlink()
    refused(package(tmp_path / "b", assets={"a": b"", "x": bytes(16 * MIB + 1)},
                    compression=zipfile.ZIP_DEFLATED), dest)


def test_total_asset_size(tmp_path, dest):  # one byte over 64 MiB in total
    assets = {f"f{i}": bytes(16 * MIB) for i in range(4)}
    refused(package(tmp_path / "a", assets={**assets, "x": b"1"},
                    compression=zipfile.ZIP_DEFLATED), dest)


# --- signature and format (FORMAT 6 and 9) ----------------------------------

@pytest.mark.parametrize("sig", [
    None, b"", b"hmac-sha256:", signature(manifest_bytes(), KEY),
    signature(manifest_bytes(assets={k: sha(v) for k, v in GOOD.items()}), OTHER_KEY),
    signature(manifest_bytes(assets={k: sha(v) for k, v in GOOD.items()}))[:-1],
], ids=["missing", "empty", "no_digest", "other_manifest", "other_key", "cut"])
def test_signature(tmp_path, dest, sig):
    path = package(tmp_path / "a", assets=GOOD, sig=sig)
    refused(path, dest, key=KEY)
    assert tensorforge.export_assets(path, dest) == sorted(GOOD)


@pytest.mark.parametrize("signed_first", [True, False])
def test_duplicate_manifest(tmp_path, dest, signed_first):  # FORMAT 1
    good = manifest_bytes(assets={"x": sha(b"good")})
    evil = manifest_bytes(assets={"x": sha(b"evil")})
    order = [good, evil] if signed_first else [evil, good]
    for content in (b"good", b"evil"):
        refused(write_zip(tmp_path / "a", [
            ("manifest.json", order[0]), ("manifest.json", order[1]),
            ("manifest.sig", signature(good)), ("assets/x", content)]), dest, key=KEY)


@pytest.mark.parametrize("key", [None, KEY])
def test_not_a_package(tmp_path, dest, key):
    refused(legacy(tmp_path / "a"), dest, key=key)  # format 1 has no assets
    for index, content in enumerate((b"", b"noise", b"PK\x03\x04")):
        (tmp_path / f"b{index}").write_bytes(content)
        refused(tmp_path / f"b{index}", dest, key=key)


@pytest.mark.parametrize("fields", [{"format": 3}, {"name": ""}, {"title": "{package.key}"},
                                    {"assets": ["a.txt"]}], ids=str)
def test_invalid_manifest(tmp_path, dest, fields):  # FORMAT 1 and 5
    fields = {"assets": {k: sha(v) for k, v in GOOD.items()}, **fields}
    refused(package(tmp_path / "a", manifest=manifest_bytes(**fields),
                    extra=[("assets/" + k, v) for k, v in GOOD.items()]), dest)


def test_damaged_member(tmp_path, dest):  # instruction 7: CRC error in the second asset
    path = package(tmp_path / "a", assets=GOOD)
    raw = path.read_bytes()
    path.write_bytes(raw.replace(b"second", b"sEcond"))
    refused(path, dest)


# --- symbolic links in the destination (instruction 4) ----------------------

def _export_with_link(path, dest, outside):
    """Refusing and replacing the link are both fine; following it is not."""
    before = tree(outside)
    try:
        tensorforge.export_assets(path, dest)
    except (tensorforge.CheckpointError, OSError):
        pass
    assert tree(outside) == before


@pytest.mark.parametrize("name", ["link/x", "link/new/x", "link/victim"])
def test_directory_symlink(tmp_path, dest, name):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "victim").write_bytes(b"do not touch")
    symlink(dest / "link", outside, directory=True)
    _export_with_link(package(tmp_path / "a", assets={name: b"evil"}), dest, outside)


def test_nested_directory_symlink(tmp_path, dest):
    outside = tmp_path / "outside"
    outside.mkdir()
    (dest / "m").mkdir()
    symlink(dest / "m" / "link", outside, directory=True)
    _export_with_link(package(tmp_path / "a", assets={"m/link/x": b"evil"}), dest, outside)


@pytest.mark.parametrize("target", ["victim", "absent"])
def test_file_symlink(tmp_path, dest, target):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "victim").write_bytes(b"do not touch")
    symlink(dest / "x", outside / target)
    _export_with_link(package(tmp_path / "a", assets={"x": b"evil"}), dest, outside)


# --- positive ---------------------------------------------------------------

def test_overwrites_and_keeps_unrelated_files(tmp_path, dest):
    (dest / "a.txt").write_bytes(b"old and longer content")
    (dest / "other").write_bytes(b"mine")
    path = package(tmp_path / "a", assets=GOOD, key=KEY)
    for _ in range(2):
        assert tensorforge.export_assets(path, dest, key=KEY) == ["a.txt", "m/n.txt"]
    assert tree(dest) == {"a.txt": b"first", "m": "dir", "m/n.txt": b"second", "other": b"mine"}


def test_result_is_sorted(tmp_path, dest):
    names = ["b", "a/z", "a.b", "Z", "a/b"]
    path = package(tmp_path / "a", assets={name: name.encode() for name in names})
    assert tensorforge.export_assets(path, dest) == sorted(names)


def test_no_assets(tmp_path, dest):
    assert tensorforge.export_assets(package(tmp_path / "a"), dest) == []
    assert tree(dest) == {}
