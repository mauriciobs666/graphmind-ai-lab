"""The suite-wide block on the real private folder, in this process and in a child."""

import os
import pathlib
import pwd
import shutil
import sqlite3
import subprocess
import sys

import private_dir_block
import pytest

HERE = pathlib.Path(__file__).resolve().parent
REAL = pathlib.Path(pwd.getpwuid(os.getuid()).pw_dir) / ".config" / "llmgateway"


def test_opening_the_real_folder_raises_and_is_recorded(tmp_path):
    (tmp_path / "link").symlink_to(REAL)
    for touch in (
        lambda: open(REAL / "simple" / "no-such-file"),
        lambda: os.listdir(REAL),
        lambda: open(tmp_path / "link" / "no-such-file"),
        lambda: os.symlink(tmp_path, REAL / "x"),
        lambda: os.chown(REAL / "x", -1, -1),
        lambda: os.utime(REAL / "x"),
        lambda: sqlite3.connect(f"file:{REAL}/x.db?mode=ro", uri=True),
    ):
        with pytest.raises(PermissionError, match="real private folder"):
            touch()
        assert len(private_dir_block.violations) == 1
        private_dir_block.violations.clear()


def test_a_folder_of_the_same_name_elsewhere_is_untouched(tmp_path):
    folder = tmp_path / ".config" / "llmgateway"
    folder.mkdir(parents=True)
    (folder / "x").write_text("ok")
    assert (folder / "x").read_text() == "ok"
    assert os.listdir(folder) == ["x"]
    os.utime(folder / "x")
    os.chown(folder / "x", -1, -1)
    os.symlink(folder / "x", folder / "y")
    os.symlink(REAL, folder / "z")  # a link to the folder does not touch it
    sqlite3.connect(f"file:{folder}/x.db?mode=rwc", uri=True).close()


@pytest.mark.parametrize("path, passes", [(REAL / "nothing", False), ("/nonexistent/x", True)])
def test_a_test_that_swallows_the_error_still_fails(tmp_path, path, passes):
    for name in ("conftest.py", "private_dir_block.py"):
        shutil.copy(HERE / name, tmp_path)
    (tmp_path / "test_x.py").write_text(
        f"def test_x():\n    try:\n        open({str(path)!r})\n    except OSError:\n        pass\n"
    )
    done = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--rootdir", tmp_path],
        cwd=tmp_path, capture_output=True, text=True,
    )  # fmt: skip
    assert (done.returncode == 0) is passes, done.stdout
    assert ("real private folder" in done.stdout) is not passes


PLACES = {
    "import": "{open}\ndef test_x(): pass\n",
    "import, no test": "{open}\n",
    "setup": "import pytest\n@pytest.fixture(scope='module')\ndef wide():\n    {open}\n    yield\n"
    "def test_x(wide): pass\n",
    "teardown": "import pytest\n@pytest.fixture(scope='module')\ndef wide():\n    yield\n"
    "    {open}\ndef test_x(wide): pass\n",
}


@pytest.mark.parametrize("place", PLACES)
@pytest.mark.parametrize("path, seen", [(REAL / "nothing", True), ("/nonexistent/x", False)])
def test_a_violation_outside_a_test_function_fails_the_run(tmp_path, place, path, seen):
    for name in ("conftest.py", "private_dir_block.py"):
        shutil.copy(HERE / name, tmp_path)
    (tmp_path / "quiet.py").write_text(
        "def touch(path):\n    try:\n        open(path)\n    except OSError:\n        pass\n"
    )
    text = PLACES[place].replace("{open}", f"__import__('quiet').touch({str(path)!r})")
    (tmp_path / "test_x.py").write_text(text)
    done = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--rootdir", tmp_path],
        cwd=tmp_path, capture_output=True, text=True,
    )  # fmt: skip
    clean = 5 if place == "import, no test" else 0  # 5: no tests collected
    assert done.returncode == (1 if seen else clean), done.stdout
    assert ("real private folder" in done.stdout) is seen


@pytest.mark.parametrize("path, status", [(REAL / "nothing", 97), ("/etc/hostname", 0)])
def test_the_block_reaches_a_child_started_by_the_guard_launcher(tmp_path, path, status):
    script = tmp_path / "guard.py"
    script.write_text(f"try:\n    open({str(path)!r}).close()\nexcept Exception:\n    pass\n")
    done = subprocess.run(
        ["/usr/bin/python3", "-I", HERE / "guard_launcher.py", tmp_path, script],
        capture_output=True, text=True,
    )  # fmt: skip
    assert done.returncode == status, done.stderr
