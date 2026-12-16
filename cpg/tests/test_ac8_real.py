"""Docker-free tests of the AC-8 real-run additions (CO-10): `facts.py confine`, the component image's tag, the real-run option conflicts of `run.sh`,
the store rows file and the manifest of a real run. Nothing here starts a container."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from ac8_helpers import AC8

import facts as F  # noqa: E402  (ac8_helpers put AC8 on sys.path)

INSPECT = [{"Name": "/ccg-ac8-x-answer", "Config": {"User": "1000:1000", "Image": "img:1"},
            "HostConfig": {"NetworkMode": "net", "Privileged": False, "CapDrop": ["ALL"], "CapAdd": None, "ReadonlyRootfs": True,
                           "SecurityOpt": ["no-new-privileges"], "PidMode": "", "PortBindings": {}, "Tmpfs": {"/tmp": "rw"}},
            "NetworkSettings": {"Networks": {"net": {}}},
            "Mounts": [{"Destination": "/run/ccg-broker", "RW": False, "Type": "bind", "Source": "/s/broker"},
                       {"Destination": "/ccg-creds", "RW": False, "Type": "bind", "Source": "/s/creds"}]}]


def test_confinement_record_keeps_what_p_h_judges_and_nothing_secret():
    rec = F.confinement(json.dumps(INSPECT), "component", "1000:1000", "net")
    assert rec["role"] == "component" and rec["container"] == "ccg-ac8-x-answer" and rec["user"] == "1000:1000" and rec["capDrop"] == ["ALL"]
    assert rec["capAdd"] == [] and rec["readonlyRootfs"] is True and rec["networks"] == ["net"] and rec["publishedPorts"] == []
    assert [m["dest"] for m in rec["mounts"]] == ["/ccg-creds", "/run/ccg-broker"] and rec["tmpfs"] == ["/tmp"]
    assert "Env" not in json.dumps(rec)            # the inspect environment (credentials directory names, proxy URLs) is not copied


def test_confinement_record_reports_a_missing_cap_drop_a_writable_root_and_added_capabilities_as_they_are():
    weak = json.loads(json.dumps(INSPECT))
    weak[0]["HostConfig"].update(CapDrop=None, ReadonlyRootfs=False, CapAdd=["NET_RAW"], Privileged=True, SecurityOpt=None, PortBindings={"6390/tcp": [{}]})
    rec = F.confinement(json.dumps(weak), "store", "1000:1000", "net")
    assert rec["capDrop"] == [] and rec["readonlyRootfs"] is False and rec["capAdd"] == ["NET_RAW"] and rec["privileged"] is True
    assert rec["securityOpt"] == [] and rec["publishedPorts"] == ["6390/tcp"]


def test_confine_cli_appends_and_a_bad_inspect_is_exit_70(tmp_path):
    f = tmp_path / "facts.json"
    f.write_text("{}")
    run = lambda text: subprocess.run(["/usr/bin/python3", "-I", str(AC8 / "facts.py"), "confine", str(f), "component", "1000:1000", "net"],
                                      input=text, capture_output=True, text=True)
    assert run(json.dumps(INSPECT)).returncode == 0 and len(json.loads(f.read_text())["confinement"]) == 1
    assert run("not json").returncode == 70 and len(json.loads(f.read_text())["confinement"]) == 1


def run_sh(*args):
    env = {"PATH": "/usr/bin:/bin", "HOME": os.environ["HOME"]}
    return subprocess.run([str(AC8 / "run.sh"), *args], capture_output=True, text=True, env=env, timeout=60)


@pytest.mark.parametrize("args", [["--store-standin", "--real-store"], ["--real-store", "--store-standin"], ["--store-standin", "--real"], ["--real", "--store-standin"]])
def test_the_stand_in_store_and_the_real_store_are_alternatives(args):
    cp = run_sh("run", *args)
    assert cp.returncode == 64 and ("alternatives" in cp.stderr or "replaces" in cp.stderr)


def test_help_documents_the_real_options():
    out = run_sh("--help").stdout
    for flag in ("--real-store", "--real-components", "--fixed-probe", "--real-build", "--drive", "--real"):
        assert flag in out


def test_component_image_tag_is_a_deterministic_content_hash():
    b = AC8 / "component" / "build.sh"
    t1 = subprocess.run([str(b), "--print-tag"], capture_output=True, text=True).stdout.strip()
    t2 = subprocess.run([str(b), "--print-tag"], capture_output=True, text=True).stdout.strip()
    assert t1 == t2 and t1.startswith("ccg-ac8-component:") and len(t1.split(":")[1]) == 12


def test_the_real_manifest_is_the_proving_systems_with_a_mixed_policy_and_only_invalid_non_local_hosts():
    from ccg import manifest
    m = manifest.load_manifest(AC8 / "real-system.yaml")
    assert m.system == "graphmind-ai-lab" and {r.policy.egress for r in m.repos} == {"local-only", "hosted"}
    eg = m.egress
    assert [e["endpoint"] for e in eg["local"]] == ["http://127.0.0.1:1234"]
    assert all(e["endpoint"].split("//")[1].split(":")[0].endswith(".invalid") for sec in ("outbound", "hosted") for e in eg[sec])
    for r in m.repos:
        assert any((AC8 / "real-repos" / r.path).iterdir())


def test_the_store_rows_file_is_one_repository_of_the_components_default_system(tmp_path):
    out = tmp_path / "rows.json"
    cp = subprocess.run([sys.executable, str(Path(__file__).resolve().parent.parent / "sandbox" / "ac8" / "component" / "make_rows.py"), str(out)], capture_output=True, text=True)
    assert cp.returncode == 0, cp.stderr
    doc = json.loads(out.read_text())
    repos = {n["repoId"] for ns in doc["nodes"].values() for n in ns if "repoId" in n}
    assert repos == {"graphmind-ai-lab"} and doc["edges"]


def test_a_store_image_that_is_not_an_image_reference_is_refused_before_anything_runs():
    env = {"PATH": "/usr/bin:/bin", "HOME": os.environ["HOME"], "CCG_STORE_IMAGE": 'x", "kind": "evil'}
    cp = subprocess.run([str(AC8 / "run.sh"), "--help"], capture_output=True, text=True, env=env, timeout=60)
    assert cp.returncode == 64 and "CCG_STORE_IMAGE" in cp.stderr


def test_the_fixture_stager_keeps_symlinks_as_links_and_drops_a_nested_dot_git(tmp_path):
    import build_witness as B
    src, secret = tmp_path / "src", tmp_path / "secret.txt"
    (src / ".git").mkdir(parents=True)
    (src / ".git" / "config").write_text("[core]\n\tfsmonitor = touch /tmp/x\n")
    (src / "a.py").write_text("x = 1\n")
    secret.write_text("host content\n")
    (src / "link").symlink_to(secret)
    dest = tmp_path / "dest"
    B.stage_repo(src, dest)
    assert (dest / "link").is_symlink() and os.readlink(dest / "link") == str(secret)
    assert "fsmonitor" not in (dest / ".git" / "config").read_text()
