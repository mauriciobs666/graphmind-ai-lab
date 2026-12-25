from __future__ import annotations

from pathlib import Path

import pytest

from dashboard import config, model
from dashboard.config import ConfigError, load


def test_defaults_are_the_documented_budget():
    cfg = load({})
    assert (cfg.cycle_s, cfg.check_timeout_s) == (15.0, 12.0)
    assert cfg.worst_age_s == 38.0  # 15 + 12 + 10 + 1
    assert cfg.bind == "0.0.0.0"
    assert cfg.port == 8300
    assert cfg.coord_key == "coordination"
    assert cfg.test_seams is False
    assert cfg.cypher_command is None


def test_default_repo_root_is_the_repo(tmp_path):
    root = load({}).repo_root
    assert (root / "dashboard" / "dashboard" / "config.py").is_file()
    assert load({}).mcp_config == root / ".mcp.json"


@pytest.mark.parametrize(
    ("cycle", "timeout", "ok"),
    [
        ("15", "12", True),  # 38
        ("32", "12", True),  # 32 + 12 + 10 + 1 = 55: the boundary is allowed
        ("33", "12", False),  # 56
        ("15", "29", True),  # 55
        ("15", "30", False),  # 56
    ],
)
def test_budget_boundary(cycle, timeout, ok):
    env = {"DASHBOARD_CYCLE_S": cycle, "DASHBOARD_CHECK_TIMEOUT_S": timeout}
    if ok:
        assert load(env).worst_age_s <= 55
    else:
        with pytest.raises(ConfigError, match="budget"):
            load(env)


@pytest.mark.parametrize("value", ["abc", "0", "-3", "nan", "inf", "0.5", "56", "1e308"])
def test_bad_numbers_refused(value):
    with pytest.raises(ConfigError, match="DASHBOARD_CYCLE_S"):
        load({"DASHBOARD_CYCLE_S": value})


@pytest.mark.parametrize("value", ["0", "65536", "x", "-1"])
def test_bad_port_refused(value):
    with pytest.raises(ConfigError, match="DASHBOARD_PORT"):
        load({"DASHBOARD_PORT": value})


@pytest.mark.parametrize("key", ["DASHBOARD_CYPHER_COMMAND", "DASHBOARD_CYPHER_ENV"])
def test_seams_refused_without_flag(key):
    with pytest.raises(ConfigError, match="TEST_SEAMS"):
        load({key: "x=1" if key.endswith("ENV") else "/bin/true"})


@pytest.mark.parametrize("flag", ["0", "", "true", "yes"])
def test_seams_flag_must_be_exactly_one(flag):
    with pytest.raises(ConfigError, match="TEST_SEAMS"):
        load({"DASHBOARD_TEST_SEAMS": flag, "DASHBOARD_CYPHER_COMMAND": "/bin/true"})


def test_seams_accepted_with_flag():
    cfg = load(
        {
            "DASHBOARD_TEST_SEAMS": "1",
            "DASHBOARD_CYPHER_COMMAND": "/bin/stub --x",
            "DASHBOARD_CYPHER_ENV": "FALKORDB_PORT=1 A=b",
        }
    )
    assert cfg.test_seams is True
    assert cfg.cypher_command == ("/bin/stub", "--x")
    assert cfg.cypher_env == {"FALKORDB_PORT": "1", "A": "b"}


def test_malformed_cypher_env_refused():
    with pytest.raises(ConfigError, match="KEY=VALUE"):
        load({"DASHBOARD_TEST_SEAMS": "1", "DASHBOARD_CYPHER_ENV": "novalue"})


@pytest.mark.parametrize(
    "name", ["COORDGRAPH_WI_ROOT", "COORDGRAPH_SHARED_CONFIRM", "COORDGRAPH_ANYTHING"]
)
def test_coordgraph_variables_refused(name):
    with pytest.raises(ConfigError, match="COORDGRAPH_"):
        load({name: "1"})


def test_planted_wilib_is_refused_and_never_executed(tmp_path):
    marker = tmp_path / "marker"
    pkg = tmp_path / "wilib"
    pkg.mkdir()
    (pkg / "__init__.py").write_text(f"open({str(marker)!r}, 'w').write('ran')\n")
    with pytest.raises(ConfigError, match="COORDGRAPH_WI_ROOT"):
        load({"COORDGRAPH_WI_ROOT": str(tmp_path)})
    assert not marker.exists()


def test_load_reads_process_environment_by_default(monkeypatch):
    monkeypatch.setenv("COORDGRAPH_WI_ROOT", "/x")
    with pytest.raises(ConfigError):
        load()


def test_allowed_hosts_are_normalised():
    cfg = load({"DASHBOARD_ALLOWED_HOSTS": " G15.lan, ,Other.Lan "})
    assert cfg.allowed_hosts == ("g15.lan", "other.lan")


def test_docker_settings_only_when_set():
    assert load({}).docker_host is None
    cfg = load({"DASHBOARD_DOCKER_HOST": "unix:///x", "DASHBOARD_DOCKER_CONTEXT": "c"})
    assert (cfg.docker_host, cfg.docker_context) == ("unix:///x", "c")


def test_module_does_not_import_repo_code():
    imports = [
        ln for ln in Path(config.__file__).read_text().splitlines()
        if ln.startswith(("import ", "from "))
    ]  # fmt: skip
    assert not [ln for ln in imports if "coordgraph" in ln or "wilib" in ln or "falkordb" in ln]


@pytest.mark.parametrize("key", ["MAX_CONNECTIONS", "PORT", "COORD_PORT", "CCG_PORT"])
@pytest.mark.parametrize(
    "value", ["0", "0.5", "3.9", "1e308", "1_0", "\u0663", "-1", "+5", " 5", "", "99999999999999"]
)
def test_integer_settings_are_strict(key, value):
    with pytest.raises(ConfigError, match=f"DASHBOARD_{key}"):
        load({f"DASHBOARD_{key}": value})


def test_max_connections_bounds():
    assert load({"DASHBOARD_MAX_CONNECTIONS": "1"}).max_connections == 1
    assert load({"DASHBOARD_MAX_CONNECTIONS": "1024"}).max_connections == 1024
    with pytest.raises(ConfigError):
        load({"DASHBOARD_MAX_CONNECTIONS": "1025"})


@pytest.mark.parametrize(
    "key", ["REPO_ROOT", "BIND", "COORD_KEY", "CCG_HOST", "FALKOR_CHAT_URL", "MCP_CONFIG",
            "FALKORDB_DEV_HOST", "COORD_HOST", "DOCKER_HOST", "DOCKER_CONTEXT", "PATH",
            "SHOP_SPEND_DB"],
)  # fmt: skip
@pytest.mark.parametrize("value", ["", "   ", "\t"])
def test_blank_text_settings_refused(key, value):
    with pytest.raises(ConfigError, match=f"DASHBOARD_{key}"):
        load({f"DASHBOARD_{key}": value})


def test_seconds_bounds():
    assert load({"DASHBOARD_CYCLE_S": "1"}).cycle_s == 1.0
    for key in ("CYCLE_S", "CHECK_TIMEOUT_S"):
        with pytest.raises(ConfigError, match=key):
            load({f"DASHBOARD_{key}": "0.9"})


def test_budget_formula_has_one_source():
    assert config.worst_age_s(15, 12) == 38
    assert load({}).worst_age_s == config.worst_age_s(15.0, 12.0)


def test_every_default_is_pinned():
    root = Path(__file__).resolve().parents[2]  # tests/ -> dashboard/ -> repo, independent
    assert load({}) == config.Config(
        bind="0.0.0.0", port=8300, repo_root=root, cycle_s=15.0, check_timeout_s=12.0,
        allowed_hosts=(), max_connections=32, falkordb_dev_host="127.0.0.1",
        falkordb_dev_port=6379, ccg_host="127.0.0.1", ccg_port=6390,
        falkor_chat_url="http://127.0.0.1:8200", coord_host="127.0.0.1", coord_port=6379,
        coord_key="coordination", mcp_config=root / ".mcp.json",
        shop_spend_db=Path.home() / ".local/state/graphmind-ai-lab/spend.sqlite3",
        shop_spend_db_is_set=False, docker_host=None,
        docker_context=None, path="/usr/local/bin:/usr/bin:/bin", test_seams=False,
        cypher_command=None, cypher_env=None,
    )  # fmt: skip
    pinned = (model.POLL_S, model.MAX_AGE_S, model.DETAIL_CLIP, model.SCHEMA_VERSION)
    assert pinned == (10, 45.0, 600, 1)
    assert config.BUDGET_LIMIT_S == 55.0
    assert model.CheckResult("s", 0.0, (), None).coverage == ()


def test_path_default_and_accepted_directories(tmp_path):
    assert load({}).path == "/usr/local/bin:/usr/bin:/bin"
    other = tmp_path / "bin"
    other.mkdir()
    assert load({"DASHBOARD_PATH": f"{other}:/usr/bin"}).path == f"{other}:/usr/bin"


@pytest.mark.parametrize(
    "value",
    ["bin", ".", "/usr/bin:.", "/usr/bin::/bin", ":/usr/bin", "/usr/bin:", "/no/such/dir-xyz",
     "/etc/hostname", "~/bin", "/usr/bin:relative/dir", "/proc/self/cwd", "/proc/self/root"],
)  # fmt: skip
def test_path_refuses_relative_empty_dot_missing_and_non_directory_entries(value):
    with pytest.raises(ConfigError, match="DASHBOARD_PATH"):
        load({"DASHBOARD_PATH": value})


@pytest.mark.parametrize("value", ["", "  "])
def test_a_blank_path_is_refused_as_empty_not_as_a_bad_entry(value):
    with pytest.raises(ConfigError, match="set but empty"):
        load({"DASHBOARD_PATH": value})


def test_the_spending_record_path_is_absolute_and_known_to_be_set():
    cfg = load({"DASHBOARD_SHOP_SPEND_DB": "/x y/#1/spend.sqlite3"})
    assert (cfg.shop_spend_db, cfg.shop_spend_db_is_set) == (Path("/x y/#1/spend.sqlite3"), True)
    default = str(load({}).shop_spend_db)  # the default written out is still an explicit setting
    assert load({"DASHBOARD_SHOP_SPEND_DB": default}).shop_spend_db_is_set is True
    for value in ("spend.sqlite3", "./x", "~/spend.sqlite3", "file:///x"):
        with pytest.raises(ConfigError, match="DASHBOARD_SHOP_SPEND_DB must be an absolute path"):
            load({"DASHBOARD_SHOP_SPEND_DB": value})
