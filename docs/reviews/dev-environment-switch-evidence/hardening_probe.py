#!/usr/bin/python3 -I
"""Prints, as JSON, what the calling process may still do. argv[1] is a file in the host's /tmp."""

import ctypes
import json
import os
import signal
import socket
import sys

libc = ctypes.CDLL(None, use_errno=True)


def in_child(fn):
    """fn() in a forked child: 'ok', the errno name, or the signal that ended it."""
    r, w = os.pipe()
    pid = os.fork()
    if pid == 0:
        try:
            res = fn()
            e = ctypes.get_errno()
            msg = "ok" if res is None or res >= 0 else os.strerror(e)
        except OSError as exc:
            msg = os.strerror(exc.errno)
        os.write(w, msg.encode())
        os._exit(0)
    os.close(w)
    msg = os.read(r, 200).decode()
    _, st = os.waitpid(pid, 0)
    return signal.Signals(os.WTERMSIG(st)).name if os.WIFSIGNALED(st) else msg


def mount_flag(point):
    hits = [ln.split()[5].split(",")[0] for ln in open("/proc/self/mountinfo") if ln.split()[4] == point]
    return hits[-1] if hits else "no own mount"


st = dict(ln.rstrip("\n").split(":\t", 1) for ln in open("/proc/self/status") if ":\t" in ln)
cg = "/sys/fs/cgroup" + open("/proc/self/cgroup").read().strip().split("::", 1)[1]


def limit(name):
    try:
        return open(f"{cg}/{name}").read().strip()
    except OSError as exc:
        return exc.strerror


mask = os.umask(0o022)
print(json.dumps({
    "no_new_privs": st["NoNewPrivs"],
    "cap_bounding": st["CapBnd"],
    "seccomp_filters": int(st.get("Seccomp_filters", "0")),
    "mount_namespace": os.readlink("/proc/self/ns/mnt"),
    "user_namespace": os.readlink("/proc/self/ns/user"),
    "sees_host_tmp_file": os.path.exists(sys.argv[1]),
    "netlink_socket": in_child(lambda: socket.socket(socket.AF_NETLINK, socket.SOCK_RAW).close()),
    "personality_change": in_child(lambda: libc.personality(8)),
    "unshare_user_ns": in_child(lambda: libc.unshare(0x10000000)),
    "mount_syscall": in_child(lambda: libc.mount(None, None, None, 0, None)),
    "load_kernel_module": in_child(lambda: libc.syscall(313, -1, 0, 0)),  # finit_module, x86_64
    "apparmor": open("/proc/self/attr/current").read().strip(),
    "proc_sys": mount_flag("/proc/sys"),
    "sys_fs_cgroup": mount_flag("/sys/fs/cgroup"),
    "modules_readable": os.access("/usr/lib/modules", os.R_OK),
    "umask": oct(mask),
    "pids_max": limit("pids.max"),
    "memory_max": limit("memory.max"),
}))
