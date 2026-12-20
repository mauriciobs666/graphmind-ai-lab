"""Persistent scratch stack for iterating:  stack_cli.py up <tag> | down <tag> | show.  State in $QA/<tag>.json."""
import json, sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from qalib import *
import tp_trees
cmd, tag = sys.argv[1], sys.argv[2]
f = QA / f"{tag}.json"
if cmd == "up":
    st = Stack(tag, getattr(tp_trees, sys.argv[3]) if len(sys.argv) > 3 else None).up()
    json.dump({"dash": st.dash_port, "dev": st.p_dev, "coord": st.p_coord, "ccg": st.p_ccg, "chat": st.p_chat, "dir": str(st.dir),
               "n_dev": st.n_dev, "n_coord": st.n_coord, "pid": st.proc.pid, "chatpid": st.chat.pid}, open(f, "w"))
    print(f.read_text())
elif cmd == "down":
    d = json.load(open(f)); import os, signal
    for p in (d["pid"], d["chatpid"]):
        try: os.kill(p, signal.SIGTERM)
        except OSError: pass
    for n in (d["n_dev"], d["n_coord"]): stop_c(n)
    env = dict(os.environ, CCG_FALKORDB_PORT=str(d["ccg"]))
    subprocess.run([str(REPO / "cpg/infra/ccg-falkordb.sh"), "--throwaway", "down"], env=env, capture_output=True)
