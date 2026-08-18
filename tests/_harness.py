"""Test mechanics, with no dependency on pytest.

Kept separate from conftest.py for two reasons: the fixtures become three-line
wrappers, and the machinery itself can be exercised on a machine with nothing
but the standard library:

    python3 tests/_harness.py     # self-check of the harness

The suite proper still needs pytest (`pip install -r tests/requirements.txt`).

Why a stub instead of mocking: entrypoint.sh is a shell script, and the thing
worth testing is the argv it hands to `vllm serve`. Putting a fake `vllm` earlier
on PATH captures exactly that, with the real script doing the real work.
"""

from __future__ import annotations

import shlex
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

#: gfx_target_version is encoded as MAJ*10000 + MIN*100 + STEP.
GFX1201 = "120001"  # Radeon AI PRO R9700 — the card we want
GFX1150 = "110500"  # Strix Halo 890M iGPU — the card we must never pick


def parse_dotenv(path: Path) -> dict[str, str]:
    """Minimal .env parser matching what docker compose accepts.

    Deliberately strict: no `export`, no interpolation, no multi-line values. If
    a real .env ever needs one of those, the contract has changed and a test
    should fail rather than quietly paper over it.
    """
    out: dict[str, str] = {}
    for lineno, raw in enumerate(path.read_text().splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            raise AssertionError(f"{path.name}:{lineno}: not a KEY=VALUE line: {raw!r}")
        key, value = line.split("=", 1)
        # Strip an inline comment, but only when it is unambiguously one:
        # `0.0.0.0    # note` yes, `{"method":"x"}` no.
        if "#" in value and not value.lstrip().startswith(("{", "[", '"', "'")):
            head, _, _tail = value.partition("#")
            if head != head.rstrip():  # there was whitespace before the '#'
                value = head
        out[key.strip()] = value.strip()
    return out


@dataclass
class Run:
    """The outcome of a dry run of entrypoint.sh."""

    rc: int
    stdout: str
    argv: list[str] = field(default_factory=list)

    @property
    def flags(self) -> str:
        """argv joined, for substring assertions."""
        return " ".join(self.argv)

    def value_of(self, flag: str) -> str | None:
        """The argument following `flag`, or None when the flag is absent."""
        if flag not in self.argv:
            return None
        i = self.argv.index(flag)
        return self.argv[i + 1] if i + 1 < len(self.argv) else ""

    def count(self, flag: str) -> int:
        return self.argv.count(flag)


def write_stub(path: Path, argv_out: Path) -> None:
    """A fake `vllm` that records its argv and exits 0."""
    path.write_text(
        "#!/usr/bin/env bash\n"
        '# Stub used by the test suite: records argv instead of serving.\n'
        'if [ "${1:-}" = "--version" ]; then echo "0.27.1 (stub)"; exit 0; fi\n'
        f'printf "%s\\n" "$@" > {shlex.quote(str(argv_out))}\n'
        "exit 0\n"
    )
    path.chmod(0o755)


def fake_kfd(root: Path, arches: list[str]) -> Path:
    """Build a fake KFD topology; `arches` is ordered by HIP device index.

    Node directories are named node0, node1, node10, ... on purpose: a
    lexicographic sort puts node10 before node2, a version sort does not. The
    entrypoint must use the version sort, and this catches it if it stops.

    node0 is a CPU node (simd_count 0), which KFD lists and HIP does not count —
    so the index arithmetic is genuinely exercised.
    """
    nodes = root / "nodes"
    names = ["node0", "node1", "node2", "node10", "node11"]
    (nodes / "node0").mkdir(parents=True)
    (nodes / "node0" / "properties").write_text("simd_count 0\ngfx_target_version 0\n")
    for i, arch in enumerate(arches):
        d = nodes / names[i + 1]
        d.mkdir(parents=True)
        simd = 128 if arch == GFX1201 else 32
        d.joinpath("properties").write_text(
            f"cpu_cores_count 0\nsimd_count {simd}\ngfx_target_version {arch}\n"
        )
    return nodes


def run_entrypoint(
    tmp_path: Path,
    kfd: list[str] | None = None,
    model_exists: bool = True,
    repo: Path = REPO,
    **env: str,
) -> Run:
    """Run entrypoint.sh against a stubbed `vllm` and report what it would exec.

    Keyword arguments become environment variables. The defaults keep the run
    hermetic: an existing (empty) model directory, because the entrypoint checks
    for one, and a numeric GPU_ARCH so KFD probing is skipped unless a test asks
    for it by passing `kfd=[...]`.
    """
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True, parents=True)
    argv_out = tmp_path / "argv.txt"
    argv_out.unlink(missing_ok=True)
    write_stub(bin_dir / "vllm", argv_out)

    model_dir = tmp_path / "models" / "fake-checkpoint"
    if model_exists:
        model_dir.mkdir(parents=True, exist_ok=True)
        (model_dir / "config.json").write_text("{}")

    full_env: dict[str, str] = {
        "PATH": f"{bin_dir}:/usr/local/bin:/usr/bin:/bin",
        "HOME": str(tmp_path),
        "MODEL": str(model_dir),
        "GPU_ARCH": "0",
    }
    if kfd is not None:
        full_env["KFD_NODES"] = str(fake_kfd(tmp_path / "kfd", kfd))
        full_env.pop("GPU_ARCH")
    full_env.update({k: str(v) for k, v in env.items()})

    proc = subprocess.run(
        ["bash", str(repo / "entrypoint.sh")],
        env=full_env,
        capture_output=True,
        text=True,
        timeout=120,
        cwd=str(tmp_path),
    )
    argv = argv_out.read_text().splitlines() if argv_out.exists() else []
    return Run(rc=proc.returncode, stdout=proc.stdout + proc.stderr, argv=argv)


# --------------------------------------------------------------------- self-check


def selfcheck() -> int:
    """Verify the harness itself works. Standard library only."""
    checks: list[tuple[str, bool, str]] = []

    def check(name: str, cond: bool, detail: str = "") -> None:
        checks.append((name, bool(cond), detail))

    env = parse_dotenv(REPO / ".env.example")
    check("parses .env.example", len(env) > 10, f"{len(env)} keys")
    check(
        "keeps JSON values intact",
        env.get("SPEC_CONFIG", "").endswith("}") or env.get("SPEC_CONFIG") == "",
        env.get("SPEC_CONFIG", "<absent>"),
    )
    check(
        "strips inline comments",
        env.get("BIND_ADDR") == "0.0.0.0",
        repr(env.get("BIND_ADDR")),
    )

    with tempfile.TemporaryDirectory() as td:
        r = run_entrypoint(Path(td))
        check("entrypoint runs", r.rc == 0, r.stdout[-400:] if r.rc else "")
        check("captures argv", r.argv[:1] == ["serve"], r.flags[:120])
        check("reads env", r.value_of("--served-model-name") is not None, r.flags[:120])

    with tempfile.TemporaryDirectory() as td:
        r = run_entrypoint(Path(td), kfd=[GFX1150, GFX1201], GPU_ARCH="gfx1201")
        check("skips the iGPU", "HIP dev:   1" in r.stdout, r.stdout[-400:])

    with tempfile.TemporaryDirectory() as td:
        r = run_entrypoint(Path(td), model_exists=False)
        check("fails without weights", r.rc != 0 and not r.argv, f"rc={r.rc}")

    width = max(len(n) for n, _, _ in checks)
    failed = 0
    for name, ok, detail in checks:
        mark = "\033[1;32mok\033[0m  " if ok else "\033[1;31mFAIL\033[0m"
        print(f"  {mark} {name.ljust(width)}  {detail if not ok else ''}".rstrip())
        failed += not ok
    print(f"\n  {len(checks) - failed}/{len(checks)} harness checks passed")
    if failed:
        return 1
    print("  run the full suite with: python3 -m pytest tests -v")
    return 0


if __name__ == "__main__":
    raise SystemExit(selfcheck())
