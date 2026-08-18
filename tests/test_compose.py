"""docker-compose.yml invariants.

ROCm passthrough is easy to get subtly wrong: forget one device node, one GID or
the seccomp exception and the container starts, sees no GPU, and either falls
back to CPU or dies with an unrelated-looking error. Each assertion below maps
to a failure that costs an hour to diagnose from logs.
"""

from __future__ import annotations

from pathlib import Path


def service(compose: dict) -> dict:
    services = compose["services"]
    assert len(services) == 1, "one model per container; the port is shared"
    return next(iter(services.values()))


# ------------------------------------------------------------- GPU passthrough


def test_rocm_device_nodes_are_passed(compose):
    devices = service(compose)["devices"]
    assert "/dev/kfd" in devices, "the ROCm compute driver node"
    assert "/dev/dri" in devices, "the render nodes"


def test_render_and_video_groups_are_added(compose):
    """Inside ROCm images the `render` group name is unreliable; GIDs are not."""
    group_add = [str(g) for g in service(compose)["group_add"]]
    assert any("VIDEO_GID" in g for g in group_add)
    assert any("RENDER_GID" in g for g in group_add)


def test_seccomp_is_unconfined(compose):
    """ROCm issues ioctls on /dev/kfd that the default seccomp profile blocks."""
    assert "seccomp:unconfined" in service(compose)["security_opt"]


def test_no_nvidia_runtime_reservation(compose):
    """A copy-paste from the CUDA sibling would silently do nothing here."""
    assert "deploy" not in service(compose), "nvidia device reservations are for the CUDA setup"


# ------------------------------------------------------------------- volumes


def test_weights_are_mounted_read_only(compose):
    mounts = service(compose)["volumes"]
    models = [m for m in mounts if m.startswith("./models:")]
    assert models, "no ./models mount"
    assert models[0].endswith(":ro"), "model weights must be read-only"


def test_entrypoint_is_mounted_not_baked(compose):
    """Editing the entrypoint must not require rebuilding a 16 GB image."""
    mounts = service(compose)["volumes"]
    assert any(m.startswith("./entrypoint.sh:") for m in mounts)
    assert service(compose)["entrypoint"] == ["/entrypoint.sh"]


def test_caches_are_persisted(compose):
    """Triton compiles the DeltaNet and MoE kernels at runtime: minutes per start."""
    mounts = " ".join(service(compose)["volumes"])
    for cache in ("triton", "vllm"):
        assert cache in mounts, f"{cache} cache is not persisted across restarts"


def test_every_bind_mount_source_exists(repo, compose):
    """A missing source makes Docker create a DIRECTORY with that name.

    That is exactly how a `chat_template_compat.jinja` directory appeared in the
    original setup: the mount referenced a file that did not exist.
    """
    for mount in service(compose)["volumes"]:
        src = mount.split(":")[0]
        if not src.startswith("./"):
            continue
        path = repo / src[2:]
        if path.suffix in {".sh", ".jinja", ".yml", ".json"}:
            assert path.is_file(), (
                f"{src} is mounted but is not a file in the repo — Docker would "
                "create a directory at that path"
            )


# ---------------------------------------------------------------- operability


def test_healthcheck_allows_a_slow_first_load(compose):
    """24 GB over PCIe x4 plus Triton JIT: a short start_period kills the container."""
    hc = service(compose)["healthcheck"]
    assert hc["start_period"].endswith("s")
    assert int(hc["start_period"].rstrip("s")) >= 900


def test_healthcheck_does_not_depend_on_curl(compose):
    """The vLLM ROCm images do not all ship curl."""
    test = " ".join(service(compose)["healthcheck"]["test"])
    assert "curl" not in test
    assert "urllib" in test


def test_logs_are_capped(compose):
    opts = service(compose)["logging"]["options"]
    assert opts["max-size"], "an uncapped json-file driver will fill the disk"
    assert int(opts["max-file"]) >= 2


def test_ipc_host_and_unlimited_memlock(compose):
    svc = service(compose)
    assert svc["ipc"] == "host", "vLLM workers share memory; the default /dev/shm is tiny"
    assert svc["ulimits"]["memlock"] == -1


def test_port_mapping_is_configurable(compose):
    ports = service(compose)["ports"]
    assert any("BIND_ADDR" in p and "HOST_PORT" in p for p in ports), (
        "BIND_ADDR must stay overridable so the endpoint can be bound to localhost"
    )


def test_container_and_project_names_match_the_repo(compose):
    """The original MoE setup shipped scripts pointing at the dense container."""
    assert compose["name"] == "qwen36-moe"
    assert service(compose)["container_name"] == "qwen36-moe"


def test_hub_is_offline(compose):
    """Weights are on disk; a start-time hub call is a needless failure mode."""
    assert service(compose)["environment"]["HF_HUB_OFFLINE"] == "1"


# --------------------------------------------------------------- repo hygiene


def test_gitignore_excludes_secrets_and_weights(repo):
    text = (repo / ".gitignore").read_text()
    for pattern in (".env", "models/*", "cache/"):
        assert pattern in text, f"{pattern} is not gitignored"
    assert "!.env.example" in text


def test_no_env_file_committed(repo):
    assert not (repo / ".env").exists() or ".env" in (repo / ".gitignore").read_text()


def test_scripts_are_executable(repo):
    for script in Path(repo / "scripts").glob("*.sh"):
        assert script.stat().st_mode & 0o111, f"{script.name} is not executable"
    assert (repo / "entrypoint.sh").stat().st_mode & 0o111
