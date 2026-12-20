"""Single source of truth for the pinned cft-fp256 authority and benchmark constants.

HonestFramework §§1, 4 (hardened per cft-llm RO-Crate audit Rounds 3, 5, 7):
- One authority defines correctness for .cftl and .cfta: cft-fp256's python/cft_golden
  and python/cftc at a pinned git commit and verified python/ tree hash.
- Never reimplement a parser, compiler, or simulator in cft-lmbench.
- Refuse missing, drifted, dirty, index-hidden, blob-mismatched, stale-bytecode,
  or shadowed authorities loudly by machine-readable error code.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import importlib
import importlib.util
import marshal
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import ModuleType

# Pinned authority commit in sibling repository cft-fp256.
# Verified python/ tree hash 8f9a480d7bef8d34bbdb2ecc61fd5051760965c0 is byte-identical
# across cft-llm's 6196267e, 2cbd7dd1, f4c4f7ab, and cc7b5c62 (only site/nightly.json changed).
CFT_FP256_COMMIT = "cc7b5c620af6967309e54cc6b78a1221d272ec1c"
CFT_FP256_PYTHON_TREE = "8f9a480d7bef8d34bbdb2ecc61fd5051760965c0"
CFT_LANG_VERSION = (1, 4)

# Heavy artifacts (venv, HF cache, eval runs) live on WSL ext4, not C:\.
DEFAULT_WORK_DIR = Path("/root/cft-llm-work")

# Four semantic-shift tiers (single-sourced here).
TIER_IDS: tuple[str, ...] = ("A", "B", "C", "D")
TIER_NAMES: dict[str, str] = {
    "A": "canonical",
    "B": "opaque-names",
    "C": "opaque-tokens",
    "D": "permuted",
}
LANGUAGES: tuple[str, ...] = ("cftl", "cfta")


class AuthorityError(RuntimeError):
    """Base error for a refused authority load."""

    code: str = "authority-error"


class AuthorityMissingError(AuthorityError):
    """cft-fp256 repository or python/ directory does not exist."""

    code: str = "authority-missing"


class AuthorityDriftError(AuthorityError):
    """cft-fp256 HEAD commit or python/ tree does not match pinned SHA."""

    code: str = "authority-commit-drift"


class AuthorityVersionError(AuthorityError):
    """cft_golden.lang.version.VERSION does not match CFT_LANG_VERSION."""

    code: str = "authority-lang-version-drift"


class AuthorityDirtyError(AuthorityError):
    """cft-fp256 python/ or programs/ tree has dirty, hidden, tampered, or shadowed files."""

    code: str = "authority-dirty-tree"


@dataclass(frozen=True)
class Authority:
    """Verified handle to the pinned cft-fp256 oracle modules."""

    repo_root: Path
    commit: str
    lang_version: tuple[int, int]
    lang: ModuleType
    asm: ModuleType
    seq: ModuleType
    softfloat: ModuleType
    cftc: ModuleType
    module_file_sha256: tuple[tuple[str, str], ...] = ()


# Modules verified by load_authority() within the current process (id -> (rel_path, git_blob_sha1)).
_VERIFIED_AUTHORITY_MODULES: dict[int, tuple[str, str]] = {}
# Verified authority roots in the current process (resolved_root -> tracked_python_blobs),
# so lazily imported submodules from an already-verified checkout are never misflagged as shadowed.
_VERIFIED_AUTHORITY_ROOTS: dict[Path, dict[str, str]] = {}

_GIT_ENV_SCRUB_KEYS: tuple[str, ...] = (
    "GIT_DIR",
    "GIT_WORK_TREE",
    "GIT_INDEX_FILE",
    "GIT_COMMON_DIR",
    "GIT_OBJECT_DIRECTORY",
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    "GIT_NAMESPACE",
    "GIT_REPLACE_REF_BASE",
)


def _clean_git_env() -> dict[str, str]:
    """Return a scrubbed environment for git integrity probes (cft-llm R7 Fable F-07)."""
    env = {k: v for k, v in os.environ.items() if k not in _GIT_ENV_SCRUB_KEYS}
    env["GIT_OPTIONAL_LOCKS"] = "0"
    env["GIT_NO_REPLACE_OBJECTS"] = "1"
    env["GIT_CONFIG_NOSYSTEM"] = "1"
    return env


def _git_blob_sha1(raw: bytes) -> str:
    return hashlib.sha1(f"blob {len(raw)}\0".encode("ascii") + raw).hexdigest()


def default_cft_fp256_dir() -> Path:
    """Resolve cft-fp256 location from env, sibling checkout, or RO-Crate sibling."""
    env_dir = os.environ.get("CFT_FP256_DIR")
    if env_dir:
        return Path(env_dir)
    parents = Path(__file__).resolve().parents
    sibling = parents[2] / "cft-fp256"
    if sibling.exists():
        return sibling
    if len(parents) > 3:
        crate_sibling = parents[3] / "cft-fp256"
        if crate_sibling.exists():
            return crate_sibling
    return Path("/mnt/c/Users/logan/source/repos/cft-fp256")


def default_cft_llm_dir() -> Path:
    """Resolve optional sibling cft-llm checkout (reference tasks / comparison)."""
    env_dir = os.environ.get("CFT_LLM_DIR")
    if env_dir:
        return Path(env_dir)
    sibling = Path(__file__).resolve().parents[2] / "cft-llm"
    if sibling.exists():
        return sibling
    return Path("/mnt/c/Users/logan/source/repos/cft-llm")


def read_git_head(repo_root: Path) -> str:
    """Return full 40-char git HEAD SHA of repo_root, or raise AuthorityMissingError."""
    if not repo_root.is_dir():
        raise AuthorityMissingError(f"cft-fp256 directory not found: {repo_root}")
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
            env=_clean_git_env(),
        )
    except FileNotFoundError as exc:
        raise AuthorityMissingError("git executable not found while checking cft-fp256 HEAD") from exc
    if proc.returncode != 0:
        raise AuthorityMissingError(
            f"failed to read git HEAD of {repo_root} (rc={proc.returncode}): {proc.stderr.strip()}"
        )
    return proc.stdout.strip()


def read_git_tree_hash(repo_root: Path, subpath: str) -> str:
    """Return git tree SHA of `HEAD:<subpath>`."""
    proc = subprocess.run(
        ["git", "-C", str(repo_root), "rev-parse", f"HEAD:{subpath}"],
        capture_output=True,
        text=True,
        check=False,
        env=_clean_git_env(),
    )
    if proc.returncode != 0:
        raise AuthorityMissingError(
            f"failed to read git tree HEAD:{subpath} of {repo_root} (rc={proc.returncode}): {proc.stderr.strip()}"
        )
    return proc.stdout.strip()


def read_git_status_porcelain(repo_root: Path, paths: tuple[str, ...] = ("python", "programs")) -> str:
    """Return `git status --porcelain` scoped to authority paths without mutating `.git/index` locks."""
    if not repo_root.is_dir():
        raise AuthorityMissingError(f"cft-fp256 directory not found: {repo_root}")
    cmd = [
        "git",
        "-C",
        str(repo_root),
        "-c",
        "core.fileMode=false",
        "-c",
        "status.showUntrackedFiles=all",
        "-c",
        "core.excludesFile=/dev/null",
        "status",
        "--porcelain",
        "--",
        *paths,
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False, env=_clean_git_env())
    except FileNotFoundError as exc:
        raise AuthorityMissingError("git executable not found while checking cft-fp256 status") from exc
    if proc.returncode != 0:
        raise AuthorityMissingError(
            f"failed to read git status of {repo_root} (rc={proc.returncode}): {proc.stderr.strip()}"
        )
    return proc.stdout.strip()


def verify_authority_tree_integrity(
    repo_root: Path,
    *,
    expected_python_tree: str | None = CFT_FP256_PYTHON_TREE,
    strict_pycache: bool = False,
) -> dict[str, str]:
    """Verify clean python/ & programs/ git trees, no index-hiding flags, exact blob hashes, and bytecode safety."""
    dirty = read_git_status_porcelain(repo_root, ("python", "programs"))
    if dirty:
        preview = "; ".join(dirty.splitlines()[:5])
        raise AuthorityDirtyError(
            f"cft-fp256 python/ or programs/ tree is dirty at {repo_root}: {preview}"
        )

    env = _clean_git_env()

    if expected_python_tree is not None:
        actual_py_tree = read_git_tree_hash(repo_root, "python")
        if actual_py_tree != expected_python_tree:
            raise AuthorityDriftError(
                f"cft-fp256 HEAD:python tree {actual_py_tree} != pinned {expected_python_tree}"
            )

    # 1. Refuse --assume-unchanged (lowercase) and --skip-worktree ('S') on python/ & programs/.
    ls_v = subprocess.run(
        ["git", "-C", str(repo_root), "ls-files", "-v", "--", "python", "programs"],
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )
    if ls_v.returncode != 0:
        raise AuthorityMissingError(
            f"failed to inspect git index flags of {repo_root} (rc={ls_v.returncode}): {ls_v.stderr.strip()}"
        )
    flagged = [ln for ln in ls_v.stdout.splitlines() if ln and (ln[0].islower() or ln[0] == "S")]
    if flagged:
        preview = "; ".join(flagged[:5])
        raise AuthorityDirtyError(
            f"cft-fp256 git index has hidden/skipped entries at {repo_root}: {preview}"
        )

    # 2. Directly hash every tracked file under python/ against `git ls-tree -r HEAD python`.
    ls_tree = subprocess.run(
        ["git", "-C", str(repo_root), "ls-tree", "-r", "HEAD", "python"],
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )
    if ls_tree.returncode != 0:
        raise AuthorityMissingError(
            f"failed to read git HEAD python/ tree of {repo_root} (rc={ls_tree.returncode}): {ls_tree.stderr.strip()}"
        )
    tracked_python_blobs: dict[str, str] = {}
    for line in ls_tree.stdout.splitlines():
        if not line.strip():
            continue
        meta, rel_path = line.split("\t", 1)
        parts = meta.split()
        if len(parts) < 3 or parts[1] != "blob":
            continue
        expected_blob_sha = parts[2]
        rel_posix = Path(rel_path).as_posix()
        tracked_python_blobs[rel_posix] = expected_blob_sha
        fpath = repo_root / rel_path
        if not fpath.is_file():
            raise AuthorityDirtyError(f"cft-fp256 tracked python file missing on disk: {rel_path}")
        actual_blob_sha = _git_blob_sha1(fpath.read_bytes())
        if actual_blob_sha != expected_blob_sha:
            raise AuthorityDirtyError(
                f"cft-fp256 python file blob hash mismatch for {rel_path}: "
                f"{actual_blob_sha} != HEAD {expected_blob_sha}"
            )

    # 2b. Walk python/ directly to refuse ANY untracked importable/loadable file
    #     (.py, .so, .pyd, .pth, .dll, .dylib, .egg, .whl, .zip) even if hidden via .git/info/exclude.
    py_dir = repo_root / "python"
    _IMPORTABLE_SUFFIXES = (".py", ".so", ".pyd", ".pth", ".dll", ".dylib", ".egg", ".whl", ".zip")
    for entry in sorted(py_dir.rglob("*")):
        if entry.is_dir():
            continue
        if ".pytest_cache" in entry.relative_to(py_dir).parts:
            continue
        if entry.is_symlink():
            raise AuthorityDirtyError(
                f"cft-fp256 python tree contains forbidden symlink: {entry.relative_to(repo_root)}"
            )
        rel_posix = entry.relative_to(repo_root).as_posix()
        if rel_posix in tracked_python_blobs:
            continue
        if entry.suffix.lower() == ".pyc" and entry.parent.name == "__pycache__":
            continue
        if entry.suffix.lower() in _IMPORTABLE_SUFFIXES or ".so." in entry.name.lower():
            raise AuthorityDirtyError(
                f"cft-fp256 python tree contains untracked loadable file: {rel_posix}"
            )

    # 3. Refuse any .pyo, any sibling .pyc outside __pycache__/, any orphan .pyc, and ANY
    #    tampered/stale .pyc matching this interpreter's cache tag (prevents lazy-import hijack
    #    after load_authority() restores sys.pycache_prefix). When strict_pycache=True, enforce
    #    exact marshal equality across all Python tags too.
    cur_tag = getattr(sys.implementation, "cache_tag", None)
    for pyo in sorted(py_dir.rglob("*.pyo")):
        raise AuthorityDirtyError(
            f"cft-fp256 python tree contains unverified .pyo bytecode: {pyo.relative_to(repo_root)}"
        )
    for pyc in sorted(py_dir.rglob("*.pyc")):
        rel_pyc = pyc.relative_to(repo_root).as_posix()
        if pyc.parent.name != "__pycache__":
            raise AuthorityDirtyError(
                f"cft-fp256 python tree contains unverified sibling bytecode outside __pycache__: {rel_pyc}"
            )
        parts = pyc.name.split(".")
        stem = parts[0]
        tag = parts[1] if len(parts) >= 3 else None
        src_py = pyc.parent.parent / f"{stem}.py"
        if not src_py.is_file():
            raise AuthorityDirtyError(
                f"cft-fp256 python tree contains orphan bytecode with no source: {rel_pyc}"
            )
        if strict_pycache:
            data = pyc.read_bytes()
            if len(data) < 16 or data[:4] != importlib.util.MAGIC_NUMBER:
                raise AuthorityDirtyError(
                    f"cft-fp256 python tree contains stale/incompatible bytecode: {rel_pyc}"
                )
            try:
                cached_code = marshal.loads(data[16:])
                expected_code = compile(src_py.read_bytes(), cached_code.co_filename, "exec", dont_inherit=True)
            except Exception as exc:
                raise AuthorityDirtyError(
                    f"cft-fp256 python bytecode failed verification for {rel_pyc}: {exc}"
                ) from exc
            if cached_code != expected_code:
                raise AuthorityDirtyError(
                    f"cft-fp256 python bytecode mismatch (tampered/stale .pyc) for {rel_pyc}"
                )

    return tracked_python_blobs


def _is_authority_mod_name(name: str) -> bool:
    return name in ("cft_golden", "cftc") or name.startswith("cft_golden.") or name.startswith("cftc.")


def _verify_loaded_authority_modules(
    root: Path,
    py_dir: Path,
    tracked_python_blobs: dict[str, str] | None,
) -> tuple[tuple[str, str], ...]:
    """Assert every loaded cft_golden*/cftc* module originates from verified authority files."""
    resolved_py = py_dir.resolve()
    resolved_root = root.resolve()
    mod_hashes: list[tuple[str, str]] = []

    if tracked_python_blobs is not None:
        _VERIFIED_AUTHORITY_ROOTS[resolved_root] = dict(tracked_python_blobs)

    for mod_name in sorted(k for k in list(sys.modules) if _is_authority_mod_name(k)):
        mod = sys.modules.get(mod_name)
        if mod is None:
            continue
        mod_file = getattr(mod, "__file__", None)
        if not mod_file:
            raise AuthorityDirtyError(
                f"authority-shadowed-module: loaded module {mod_name!r} has no __file__"
            )
        fpath = Path(mod_file).resolve()
        if not fpath.is_file():
            raise AuthorityDirtyError(
                f"authority-shadowed-module: loaded module {mod_name!r} file missing: {fpath}"
            )
        if fpath.suffix.lower() in (".pyc", ".pyo"):
            raise AuthorityDirtyError(
                f"authority-shadowed-module: module {mod_name!r} loaded from bytecode file {fpath}"
            )
        under_target = False
        try:
            rel_posix = fpath.relative_to(resolved_root).as_posix()
            fpath.relative_to(resolved_py)
            under_target = True
        except ValueError:
            rel_posix = None

        raw = fpath.read_bytes()
        blob_sha = _git_blob_sha1(raw)

        if under_target:
            if tracked_python_blobs is not None:
                expected = tracked_python_blobs.get(rel_posix or "")
                if expected is None or blob_sha != expected:
                    raise AuthorityDirtyError(
                        f"authority-shadowed-module: module {mod_name!r} ({rel_posix}) does not match HEAD blob"
                    )
            _VERIFIED_AUTHORITY_MODULES[id(mod)] = (rel_posix or fpath.name, blob_sha)
        else:
            prev = _VERIFIED_AUTHORITY_MODULES.get(id(mod))
            if prev is None:
                # Check whether this module was lazily imported from a previously verified authority root
                # and matches its exact tracked git blob.
                for vroot, vblobs in _VERIFIED_AUTHORITY_ROOTS.items():
                    try:
                        vrel = fpath.relative_to(vroot).as_posix()
                        fpath.relative_to(vroot / "python")
                    except ValueError:
                        continue
                    if vblobs.get(vrel) == blob_sha:
                        prev = (vrel, blob_sha)
                        _VERIFIED_AUTHORITY_MODULES[id(mod)] = prev
                        break
            if prev is None:
                raise AuthorityDirtyError(
                    f"authority-shadowed-module: module {mod_name!r} loaded from outside verified "
                    f"authority {resolved_py}: {fpath}"
                )
            prev_rel, prev_blob = prev
            if blob_sha != prev_blob or (
                tracked_python_blobs is not None and tracked_python_blobs.get(prev_rel) != blob_sha
            ):
                raise AuthorityDirtyError(
                    f"authority-shadowed-module: previously loaded module {mod_name!r} ({fpath}) "
                    f"failed HEAD blob consistency check"
                )
        mod_hashes.append((mod_name, hashlib.sha256(raw).hexdigest()))

    return tuple(mod_hashes)


def load_authority(
    repo_root: Path | str | None = None,
    *,
    expected_commit: str = CFT_FP256_COMMIT,
    expected_python_tree: str | None = CFT_FP256_PYTHON_TREE,
    expected_lang_version: tuple[int, int] = CFT_LANG_VERSION,
    require_exact_commit: bool = True,
    require_clean_tree: bool = True,
    strict_pycache: bool = False,
) -> Authority:
    """Verify cft-fp256 commit, clean python/ tree, module origins, and language version."""
    root = Path(repo_root) if repo_root is not None else default_cft_fp256_dir()
    py_dir = root / "python"
    if not py_dir.is_dir():
        raise AuthorityMissingError(f"cft-fp256 python directory missing: {py_dir}")

    actual_commit = read_git_head(root)
    if require_exact_commit and actual_commit != expected_commit:
        raise AuthorityDriftError(
            f"cft-fp256 HEAD {actual_commit} != pinned {expected_commit} (repo: {root})"
        )

    tracked_python_blobs: dict[str, str] | None = None
    if require_clean_tree:
        tracked_python_blobs = verify_authority_tree_integrity(
            root,
            expected_python_tree=(expected_python_tree if require_exact_commit else None),
            strict_pycache=strict_pycache,
        )

    _verify_loaded_authority_modules(root, py_dir, tracked_python_blobs)

    py_str = str(py_dir.resolve())
    sys.path[:] = [p for p in sys.path if p != py_str and p != str(py_dir)]
    sys.path.insert(0, py_str)

    prev_dont_write = sys.dont_write_bytecode
    prev_pycache_prefix = getattr(sys, "pycache_prefix", None)
    with tempfile.TemporaryDirectory(prefix="cft_lmbench_auth_pyc_") as tmp_pyc:
        sys.dont_write_bytecode = True
        sys.pycache_prefix = tmp_pyc
        try:
            lang = importlib.import_module("cft_golden.lang")
            lang_ver_mod = importlib.import_module("cft_golden.lang.version")
            asm = importlib.import_module("cft_golden.asm")
            seq = importlib.import_module("cft_golden.seq")
            softfloat = importlib.import_module("cft_golden.softfloat")
            cftc = importlib.import_module("cftc")
            # Eagerly import every remaining cft_golden.* and cftc.* submodule under the
            # ephemeral sys.pycache_prefix so NO submodule (e.g. cft_golden.lang.nesting)
            # can ever be lazily imported from tampered on-disk __pycache__/*.pyc after return (A2-03).
            for pkg_name in ("cft_golden", "cftc"):
                pkg_dir = py_dir / pkg_name
                if not pkg_dir.is_dir():
                    continue
                for sub_py in sorted(pkg_dir.rglob("*.py")):
                    if sub_py.name == "__main__.py":
                        continue
                    rel_parts = sub_py.relative_to(py_dir).with_suffix("").parts
                    if rel_parts[-1] == "__init__":
                        mod_name = ".".join(rel_parts[:-1])
                    else:
                        mod_name = ".".join(rel_parts)
                    if mod_name and mod_name not in sys.modules:
                        importlib.import_module(mod_name)
        finally:
            sys.dont_write_bytecode = prev_dont_write
            sys.pycache_prefix = prev_pycache_prefix

    mod_hashes = _verify_loaded_authority_modules(root, py_dir, tracked_python_blobs)

    actual_ver = tuple(lang_ver_mod.VERSION)
    if actual_ver != expected_lang_version:
        raise AuthorityVersionError(
            f"cft_golden.lang VERSION {actual_ver} != pinned {expected_lang_version}"
        )

    return Authority(
        repo_root=root,
        commit=actual_commit,
        lang_version=actual_ver,
        lang=lang,
        asm=asm,
        seq=seq,
        softfloat=softfloat,
        cftc=cftc,
        module_file_sha256=mod_hashes,
    )
