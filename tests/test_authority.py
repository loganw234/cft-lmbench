"""Authority pin tests and planted-fault negative controls."""

from __future__ import annotations

import pytest

from cft_lmbench.authority import (
    CFT_FP256_COMMIT,
    CFT_LANG_VERSION,
    AuthorityDriftError,
    AuthorityMissingError,
    AuthorityVersionError,
    load_authority,
)


def test_load_authority_matches_pin():
    auth = load_authority()
    assert auth.commit == CFT_FP256_COMMIT
    assert auth.lang_version == CFT_LANG_VERSION


def test_authority_refuses_commit_drift():
    with pytest.raises(AuthorityDriftError) as exc:
        load_authority(expected_commit="0" * 40)
    assert exc.value.code == "authority-commit-drift"


def test_authority_refuses_lang_version_drift():
    with pytest.raises(AuthorityVersionError) as exc:
        load_authority(expected_lang_version=(9, 9))
    assert exc.value.code == "authority-lang-version-drift"


def test_authority_refuses_missing_path(tmp_path):
    with pytest.raises(AuthorityMissingError) as exc:
        load_authority(repo_root=tmp_path / "does-not-exist")
    assert exc.value.code == "authority-missing"
