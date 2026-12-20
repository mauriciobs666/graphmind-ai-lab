import os
import subprocess

from tests.helpers import PY, SCRUBBED, script, start_launcher


def test_terminated_launcher():
    p = start_launcher("toylib.service")
    p.terminate()
    p.wait(timeout=20)


def test_killed_launcher():
    p = start_launcher("toylib.killed")
    p.kill()
    p.wait(timeout=20)


def test_bash_runs_venv_python():
    subprocess.run(["bash", "-c", f"{PY} {script('oneshot.py')} toylib.bashwork; true"], env=SCRUBBED, check=True)


def test_bash_in_bash_runs_venv_python():
    inner = f"{PY} {script('oneshot.py')} toylib.deepwork; true"
    subprocess.run(["bash", "-c", f"bash -c '{inner}'; true"], env=SCRUBBED, check=True)


def test_bash_runs_system_python_isolated():
    subprocess.run(["bash", "-c", f"/usr/bin/python3 -I {script('isolated.py')}; true"], env=SCRUBBED, check=True)


def test_os_system_runs_venv_python():
    assert os.system(f"{PY} {script('oneshot.py')} toylib.sysmod") == 0


def test_launcher_with_pytest_cov_environment_intact():
    env = dict(SCRUBBED, COV_CORE_SOURCE="x", COV_CORE_CONFIG="y", COV_CORE_DATAFILE="z")
    p = start_launcher("toylib.covcore", env)
    p.terminate()
    _, err = p.communicate(timeout=20)
    assert err == ""


def test_git_is_not_a_python_launch():
    subprocess.run(["git", "--version"], env=SCRUBBED, check=True, capture_output=True)


def test_main_process_is_the_exec_ed_pytest():
    out = os.environ["CHILDCOV_OUT"]
    assert os.environ["CCG_COV_MAIN"] == str(os.getpid())
    with open(os.path.join(out, "main.pid"), "w") as fh:
        fh.write(str(os.getpid()))


def test_fixtureinfo_surface(request):
    info = request.node._fixtureinfo
    assert isinstance(info.name2fixturedefs, dict)


def test_multiprocessing_spawn_child_runs_toylib():
    import multiprocessing
    from toylib import mpwork
    with multiprocessing.get_context("spawn").Pool(1) as pool:
        assert pool.apply(mpwork.work) == 7


def test_multiprocessing_spawn_pool_of_two_runs_toylib():
    import multiprocessing
    from toylib import mpwork
    with multiprocessing.get_context("spawn").Pool(2) as pool:
        assert pool.map(mpwork.square, [1, 2, 3]) == [1, 4, 9]
