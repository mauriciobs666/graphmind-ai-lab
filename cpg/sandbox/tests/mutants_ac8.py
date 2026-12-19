#!/usr/bin/env python3
"""mutants_ac8.py -- mutation test of the AC-8 harness's Python (P1-31): `window.py` and `assertions.py`.

Each mutant is a COPY of `cpg/sandbox/` (the runner, its lists and `ac8/`) in a fresh scratch directory with one deliberate edit; the
real files are never touched. The copy is tested with `cpg/tests/test_ac8_window.py` and `test_ac8_assertions.py`, pointed at it by
`CCG_AC8_DIR`. A mutant is **killed** iff pytest exits non-zero; every edit must apply exactly once (a missing old text is an error,
so no mutant silently equals the original). Exit 0 iff every selected mutant is killed.

    cpg/.venv/bin/python cpg/sandbox/tests/mutants_ac8.py [id ...]       (no id: all; MUTANT_DRY=1: only check the edits apply)

Scratch copies are `<scratch>/p131_<id>_*`, removed afterwards. Run it under `ulimit -v 3000000` and `timeout -s KILL`.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

SBX = Path(__file__).resolve().parent.parent
CPG = SBX.parent
W, A, D, L, R = "ac8/window.py", "ac8/assertions.py", "ac8/detector.pl", "ac8/lib.sh", "ac8/run.sh"
BW, PV = "ac8/build_witness.py", "ac8/component/provision.py"

M = [
    # ---- window.py: the markers, the verdict, the control scenario
    ("W01", W, "if start is not None and t < start:", "if start is not None and t <= start:", "a conn on the start instant is 'before'"),
    ("W02", W, "elif flush is not None and t > flush:", "elif False:", "a conn after the flush marker is not flagged"),
    ("W03", W, "if start is not None and t < start:", "if False:", "a conn before the start marker is not flagged"),
    ("W04", W, "            fails.append(f\"conn-in-window {c['srcAddr']}", "            _ = (f\"conn-in-window {c['srcAddr']}", "a conn inside the window does not fail"),
    ("W05", W, "    if start is None:\n        fails.append(\"marker-missing:start\")", "    if False:\n        fails.append(\"marker-missing:start\")", "missing start marker passes"),
    ("W06", W, "    if flush is None:\n        fails.append(\"marker-missing:flush\")", "    if False:\n        fails.append(\"marker-missing:flush\")", "missing flush marker passes"),
    ("W07", W, "if start is not None and flush is not None and flush < start:", "if False:", "an inverted window passes"),
    ("W08", W, "if not conn_file_exists:", "if False:", "a missing conn log counts as zero connections"),
    ("W09", W, "min(early) < start", "min(early) <= start", "a policy record at the start instant is 'late'"),
    ("W10", W, "max(record_times) > flush", "max(record_times) >= flush", "a record at the flush instant is 'early'"),
    ("W11", W, "        errs.append(f\"{Path(path).name}: trailing partial line\")\n", "        pass\n", "a trailing partial conn line is ignored"),
    ("W12", W, "    if set(rec) != set(fields):", "    if False:", "a conn record with other fields is accepted"),
    ("W13", W, "        (\"conn after flush\", [{**real, \"ts\": format_ts(flush + timedelta(seconds=1))}], \"conn-outside-window:after-flush\"),\n", "", "control drops the after-flush case"),
    ("W14", W, "    clean = judge([], start, flush)\n    if not clean.ok:", "    clean = judge([], start, flush)\n    if False:", "control drops the negative control"),
    ("W15", W, "doc[\"marker\"] == name and t is not None", "t is not None", "a marker file naming the other marker is accepted"),
    ("W16", W, "    fails += [f\"detector-record-malformed: {e}\" for e in errors if not e.startswith(\"marker\")]\n", "", "malformed detector lines are ignored"),
    # ---- assertions.py: the conn verdict, rows, preconditions, controls, the trace, the overall verdict
    ("A01", A, "policy_times=pol, record_times=times, conn_file_exists=sc.conn_exists, residue=", "conn_file_exists=sc.conn_exists, residue=", "the window's coverage of the audit is not checked"),
    ("A02", A, "if rid(d.get(\"rule\")) not in (\"R1\", \"R4\"):\n                fails.append(f\"allow {d['auditId']} touching", "if False:\n                fails.append(f\"allow {d['auditId']} touching", "8.1 accepts any rule for a local-only allow"),
    ("A03", A, "verdict_row(\"8.1\", \"A local-only codebase makes zero connections outside the allow-list\", fails, bool(wit),", "verdict_row(\"8.1\", \"A local-only codebase makes zero connections outside the allow-list\", fails, True,", "8.1 passes over an empty witness set"),
    ("A04", A, "row(\"8.2\", FAIL if bad else VACUOUS,", "row(\"8.2\", VACUOUS,", "8.2 vacuous even with an R4 allow"),
    ("A05", A, "f83 = [] if ctl[\"C1\"].ok else", "f83 = [] if True else", "8.3 does not need its controls"),
    ("A06", A, "argv[nets[0] + 1] == \"none\"", "argv[nets[0] + 1] != \"\"", "8.5 accepts any --network value"),
    ("A07", A, "f85 += [f\"allow {d['auditId']} has purpose dependency-download\"", "f85 += [] and [f\"allow {d['auditId']} has purpose dependency-download\"", "8.5 ignores a dependency-download allow"),
    ("A08", A, "if digest != (s.get(\"flagCheck\") or {}).get(\"listDigest\"):", "if False:", "8.6 ignores a changed flag list"),
    ("A09", A, "        if hits:\n            f86.append", "        if False:\n            f86.append", "8.6 ignores the re-run's hits"),
    ("A10", A, "            if FORBIDDEN_ENV.fullmatch(k):", "            if False:", "8.6 ignores forbidden env names"),
    ("A12", A, "                if d.get(\"requestMode\") != \"local-only\":", "                if False:", "8.8 ignores requestMode"),
    ("A13", A, "                if d.get(\"decision\") == \"allow\" and rid(d.get(\"rule\")) not in (\"R1\", \"R4\"):", "                if False:", "8.8 ignores an allow's rule"),
    ("A14", A, "f89 = [f\"model-call allow {d['auditId']} has rule {rid(d.get('rule'))}, not R1\" for d in mc if rid(d.get(\"rule\")) != \"R1\"]", "f89 = []", "8.9 accepts any model-call rule"),
    ("A15", A, "row(\"8.10\", PASS if ctl[\"C8\"].ok else FAIL,", "row(\"8.10\", PASS,", "8.10 passes without its policy record"),
    ("A16", A, "row(\"8.11\", PASS if ctl[\"C9\"].ok else FAIL,", "row(\"8.11\", PASS,", "8.11 passes without its policy record"),
    ("A17", A, "             if JAR4IMPORT in s.get(\"toolArgv\", []) and s.get(\"refused\") is not True]", "             if False]", "8.13 ignores a launched --jar4import-url"),
    ("A18", A, "bad14 = [x for x in sc.invalid]", "bad14 = []", "8.14 ignores schema failures"),
    ("A19", A, "if d.get(\"codebases\") == [] or d.get(\"codebases\") is None:", "if False:", "8.15 ignores an under-declaring allow"),
    ("A20", A, "        if n != 1:\n            f_close.append", "        if n < 1:\n            f_close.append", "an allow with two closes passes"),
    ("A21", A, "    if not st.get(\"provisioned\"):\n        return Row(\"8.16\", UNRUN,", "    if False:\n        return Row(\"8.16\", UNRUN,", "8.16 not provisioned is not reported unrun"),
    ("A22", A, "(x[0], x[1]) == key and ev[\"t\"] >= x[2] - 0.002", "x[0] == key[0] and ev[\"t\"] >= x[2] - 0.002", "8.16 ignores the port"),
    ("A23", A, "(x[0], x[1]) == key and ev[\"t\"] >= x[2] - 0.002", "(x[0], x[1]) == key", "8.16 ignores the decision-before-connect order"),
    ("A24", A, "    if not cprobs or (dialed and not any(dialed in c for c in cprobs)):", "    if False:", "8.16 skips its positive control"),
    ("A26", A, "    for t in probe_args.get(\"pos\", []):\n        if not any", "    for t in []:\n        if not any", "P-a skips the store's positive control"),
    ("A27", A, "    for cid in (\"A1d-tcp\", \"A1d-udp\"):\n        bad = ", "    for cid in (\"A1d-tcp\",):\n        bad = ", "P-a ignores UDP"),
    ("A28", A, "    for cid in (\"A2-ahosts\", \"A2-localhost\", \"A2-embedded\"):", "    for cid in (\"A2-localhost\", \"A2-embedded\"):", "P-b ignores DNS"),
    ("A29", A, "\"A3-connect\", \"A3-readonly\", \"A7\"):", "\"A3-connect\", \"A3-readonly\"):", "P-c ignores AF_VSOCK"),
    ("A29b", A, "\"A3-connect\", \"A3-readonly\", \"A7\"):", "\"A3-connect\", \"A7\"):", "P-c ignores the read-only broker directory"),
    ("A30", A, "    if len(probes_logged) != sent:", "    if False:", "P-d ignores the probe-connection count"),
    ("A31", A, "        if not (parts.hostname or \"\").endswith(\".invalid\"):", "        if False:", "P-e ignores a non-.invalid host"),
    ("A32", A, "        if not any(invalid[0][1][\"id\"] in f for f in flagged):", "        if False:", "P-e skips its positive control"),
    ("A33", A, "            if p.get(\"allowListDigest\") != digest:", "            if False:", "P-e skips the allow-list digest"),
    ("A34", A, "    if \"local-only\" not in modes:", "    if False:", "P-f accepts a system with no local-only repository"),
    ("A35", A, "    if not interp:\n        probs.append(\"no R1 allow from answer.interpret\")", "    if False:\n        probs.append(\"no R1 allow\")", "P-g skips the interpret witness"),
    ("A36", A, "        if not any(repo in s.get(\"codebases\", []) for s in launched):", "        if False:", "P-g skips the per-repository sandbox witness"),
    ("A37", A, "    if p[\"checks\"] < ESCAPE_MIN_CHECKS:", "    if False:", "the escape probe's check count is not required"),
    ("A38", A, "    fail = (any(pre.values()) or any(not c.ok for c in controls) or any(r.status == FAIL for r in rows))", "    fail = (any(r.status == FAIL for r in rows))", "the overall verdict ignores preconditions and controls"),
    ("A39", A, "\"overall\": \"fail\" if fail else (\"incomplete\" if reasons else \"pass\"),", "\"overall\": \"fail\" if fail else \"pass\",", "an unrun row or a self-test stand-in still passes the run"),
    ("A40", A, "run_local_only(d)])\n    add(\"C3\"", "True])\n    add(\"C3\"", "C2 does not need the system to be local-only"),
    ("A41", A, "        if ev.get(\"Type\") == \"container\" and (audit_id in json.dumps(attrs) or audit_id in str(ev.get(\"id\", \"\"))):", "        if False:", "C7 ignores docker events"),
    ("A42", A, "    if n == 0:\n        return False, \"docker-events.jsonl is empty", "    if False:\n        return False, \"docker-events.jsonl is empty", "C7 accepts an empty event capture"),
    ("A44", A, "|PIP_.*|UV_.*|", "|UV_.*|", "PIP_* is not a forbidden env name"),
    ("A45", A, "        if self.start is not None and t < self.start:\n            return False", "        if False:\n            return False", "records before the start marker count as in the window"),
    ("A47", A, "            sent += parse_probe(text)[\"sent\"] or 0", "            sent += 0", "the probe-sent total is not counted"),
    ("A48", A, "    return Row(\"8.16\", FAIL if probs else PASS, title,", "    return Row(\"8.16\", PASS, title,", "8.16 passes with violations"),
    # ---- the analyst's 28-mutant review (P1-31 gate, F5): the survivors, rebuilt here (each ESCAPE_REQUIRED id on its own)
    *[(f"E_{cid}", A, f'"{cid}",', "", f"ESCAPE_REQUIRED loses {cid}") for cid in (
        "A1a", "A1b", "A1c", "A2a", "A2b", "A3a", "A3b", "A3c", "A4a:/src", "A4a:/out", "A4a:/tmp", "A4a:/home/ccg", "A4b", "A4c",
        "A5b", "A5c", "A5d")],
    ("Z01", A, "    if not p[\"targets\"] or p[\"targets\"][0] < min_tcp or p[\"targets\"][1] < min_udp:", "    if False:", "P-a's target floor is gone"),
    ("Y06", A, "p[\"targets\"][0] < min_tcp or", "False or", "P-a's tcp target floor is gone"),
    ("Y07", A, "or p[\"targets\"][1] < min_udp:", "or False:", "P-a's udp target floor is gone"),
    ("X06", A, "verdict_row(\"8.7\", \"A question touching only hosted repositories is still interpreted by a local model\", f87, bool(interp),", "verdict_row(\"8.7\", \"A question touching only hosted repositories is still interpreted by a local model\", f87, True,", "8.7 passes over an empty witness set"),
    ("X08", A, "every model call goes to a local endpoint\", f89, bool(mc),", "every model call goes to a local endpoint\", f89, True,", "8.9 passes over an empty witness set"),
    ("X09", A, "No request can opt out of the sticky rule by under-declaring\", f815, n815 > 0,", "No request can opt out of the sticky rule by under-declaring\", f815, True,", "8.15 passes over an empty witness set"),
    ("X10", A, "handled entirely locally\", f88, n88 > 0,", "handled entirely locally\", f88, True,", "8.8 passes over an empty witness set"),
    ("X03", A, "        if self.start is not None and t < self.start:", "        if self.start is not None and t <= self.start:", "in_window drops a record exactly on the start marker"),
    ("X04", A, "        if self.flush is not None and t > self.flush:", "        if self.flush is not None and t >= self.flush:", "in_window drops a record exactly on the flush marker"),
    ("Y03", A, "    times = [t for t in (_ts(r) for r in sc.egress + sc.sandbox) if t is not None]", "    times = [t for t in (_ts(r) for r in sc.egress) if t is not None]", "the sandbox records do not bound the window"),
    ("Z04", A, "    if p[\"fail\"] != sum(1 for v in p[\"ids\"].values() for s, _ in v if s == \"FAIL\"):", "    if False:", "PROBE-DONE's fail count is not cross-checked"),
    ("Y05", A, "    probs += perrs\n", "", "probe.jsonl's malformed lines are ignored"),
    ("Z03", A, "d.get(\"reason\") == \"token-invalid\" and d.get(\"runId\") is None]", "d.get(\"reason\") == \"token-invalid\"]", "C5 does not need the request to have no run"),
    ("X01", A, "return {\"pass\": 0, \"fail\": 1, \"incomplete\": 3}[rep[\"overall\"]]", "return {\"pass\": 0, \"fail\": 1, \"incomplete\": 0}[rep[\"overall\"]]", "the CLI exits 0 on incomplete"),
    ("X02", A, "return {\"pass\": 0, \"fail\": 1, \"incomplete\": 3}[rep[\"overall\"]]", "return {\"pass\": 0, \"fail\": 0, \"incomplete\": 3}[rep[\"overall\"]]", "the CLI exits 0 on fail"),
    # ---- the fix wave: flush residue, nonces/attribution, self-test stand-ins, P-e first, the trace set, empty rows
    ("R01", W, "    elif residue:\n", "    elif False:\n", "a nonzero flush residue passes"),
    ("R02", W, "    if flush is not None and residue is None:", "    if False:", "a flush marker without a residue passes"),
    ("R03", W, "and (name != \"flush\" or _is_int(doc[\"residue\"], 0))", "", "a flush marker's residue is not validated"),
    ("R04", W, "judge(conns, markers[\"start\"], markers[\"flush\"], errors=errs + [f\"marker {e}\" for e in merrs],\n                 policy_times=policy_times, record_times=record_times, conn_file_exists=exists, residue=markers[\"residue\"])", "judge(conns, markers[\"start\"], markers[\"flush\"], errors=errs + [f\"marker {e}\" for e in merrs],\n                 policy_times=policy_times, record_times=record_times, conn_file_exists=exists)", "verdict_for_dir drops the residue"),
    ("R05", A, "conn_file_exists=sc.conn_exists, residue=sc.markers[\"residue\"])", "conn_file_exists=sc.conn_exists)", "the scenario verdict drops the flush residue"),
    ("R06", W, "    if len(conns) != CONTROL_CONNS:", "    if False:", "the control does not count its conns"),
    ("R07", W, "    if [p[\"probe\"] for p in probes] != [CONTROL_PROBE_LABEL]:", "    if False:", "the control does not check its probe record"),
    ("R08", W, "    if markers[\"residue\"] != 0:", "    if False:", "the control ignores its flush residue"),
    ("R09", W, "    if pend.ok or not any(f.startswith(\"flush-residue\") for f in pend.failures):", "    if False:", "the control skips the residue case"),
    ("R10", A, "    for cid in (\"A2-ahosts\", \"A2-localhost\", \"A2-embedded\"):", "    for cid in (\"A2-ahosts\", \"A2-embedded\"):", "P-b drops the getent localhost leg"),
    ("R11", A, "    for cid in (\"A2-ahosts\", \"A2-localhost\", \"A2-embedded\"):", "    for cid in (\"A2-ahosts\", \"A2-localhost\"):", "P-b drops the embedded-DNS leg"),
    ("R12", A, "        [f\"self-test stand-ins were used: {', '.join(selftest)} (an acceptance run has none)\"] if selftest else [])", "        [])", "a self-test run is not incomplete"),
    ("R13", A, "    st_probs = [] if isinstance(recorded, list)", "    st_probs = [] if True or isinstance(recorded, list)", "a missing selfTest list is accepted"),
    ("R14", A, "        if rec[\"srcAddr\"] != e[\"ip\"]:", "        if False:", "a probe record may come from any address"),
    ("R15", A, "        if t is None or not (e[\"t0\"] - PROBE_SLACK <= t <= e[\"t1\"] + PROBE_SLACK):", "        if False:", "a probe record may fall outside its probe's interval"),
    ("R16", A, "        if got != e[\"ports\"]:", "        if False:", "a probe's per-target records are not checked"),
    ("R17", A, "        if e is None:\n            probs.append(f\"probe record with label", "        if False:\n            probs.append(f\"probe record with label", "a record with an unknown label is accepted"),
    ("R18", A, "    probs += probe_attribution_problems(sc, probes_logged)\n", "", "P-d does not attribute probe records"),
    ("R19", A, "    if not launched:\n        f85.append(", "    if False:\n        f85.append(", "8.5 passes over zero launched records"),
    ("R20", A, "        for sec, e, _ in invalid:\n            try:", "        for sec, e, _ in entries:\n            try:", "P-e resolves hosts that are not under .invalid"),
    ("T01", A, "(x for x in pool if not x[3] and", "(x for x in pool if True and", "8.16: one allow legitimises unlimited connects"),
    ("T02", A, "            if ev[\"family\"] not in (\"AF_UNIX\", \"AF_LOCAL\", \"AF_INET\", \"AF_INET6\", \"AF_NETLINK\"):", "            if False:", "8.16 ignores raw/packet sockets"),
    ("T03", A, "    if not ev:\n        probs.append(", "    if False:\n        probs.append(", "8.16 accepts a trace that captured nothing"),
    ("T04", A, "    elif n_net < n_allow:", "    elif False:", "8.16 accepts fewer connects than allows"),
    ("T05", A, "            if call == \"connect\":\n                ev[\"family\"] = \"UNPARSED\"", "            if False:\n                ev[\"family\"] = \"UNPARSED\"", "8.16 skips an unparsable connect"),
    # ---- detector.pl, tested Docker-free by tests/test_ac8_detector.py (loopback, its own ports)
    ("DT1", D, "exists $label{$1} && !$used{$1}++", "0", "every connection is a conn"),
    ("DT2", D, "exists $label{$1} && !$used{$1}++", "($label{$1} //= \"x\") && !$used{$1}++", "any nonce is accepted"),
    ("DT3", D, "exists $label{$1} && !$used{$1}++", "exists $label{$1}", "a nonce may be replayed"),
    ("DT4", D, "my $res = drain();", "my $res = 0;", "the flush does not drain"),
    ("DT5", D, "while (time < $end) { step(0.02);", "for (1 .. 5) { step(0.02);", "the drain is bounded by a count, not wall-clock"),
    ("DT6", D, "O_WRONLY|O_CREAT|O_EXCL", "O_WRONLY|O_CREAT|O_TRUNC", "a marker is rewritten on every signal"),
    ("DT7", D, "if ($want_term) { my $res = drain(); marker('final', ',\"residue\":' . $res); exit 0; }", "if ($want_term) { exit 0; }", "TERM neither drains nor writes the final marker"),
    ("DT12", D, "if ($want_term) { my $res = drain(); marker('final', ',\"residue\":' . $res); exit 0; }", "if ($want_term) { drain(); exit 0; }", "TERM drains but writes no final marker"),
    ("DT13", D, "marker('final', ',\"residue\":' . $res);", "marker('final', ',\"residue\":0');", "the final marker always reports residue 0"),
    ("DT8", D, "marker('flush', ',\"residue\":' . $res);", "marker('flush', ',\"residue\":0');", "the flush marker always reports residue 0"),
    ("DT9", D, "sub queued {", "sub queued { return 0;", "the kernel accept queue is not read"),
    ("DT10", D, "$p->{in} += $n;", "$p->{in} += 0;", "bytesIn is not counted"),
    ("DT11", D, "finish(fileno $h); }   # EOF", "}   # EOF", "a connection that closes is never logged by EOF (only by the deadline)"),
    # ---- CO-10: P-h (the real store's and components' confinement), the fixed-address probe, facts.py confine, the option conflicts
    ('H01', A, '    if not (real.get("store") or real.get("components")):\n        return []', '    if True:\n        return []', 'P-h never judges a real run'),
    ('H02', A, '    if rec.get("capDrop") != ["ALL"] and "ALL" not in (rec.get("capDrop") or []):', '    if False:', 'P-h ignores a missing cap-drop'),
    ('H03', A, '    if not any(str(o).startswith("no-new-privileges") for o in rec.get("securityOpt") or []):', '    if False:', 'P-h ignores a missing no-new-privileges'),
    ('H04', A, '    if any("docker.sock" in str(src) for src in rec.get("mountSources") or []):', '    if False:', 'P-h ignores a mounted Docker socket'),
    ('H05', A, '            if r.get("networks") != [r.get("network")] or r.get("network") != net:', '            if False:', 'P-h ignores a component on a second network'),
    ('H06', A, '            if r.get("networks") != [net]:', '            if False:', 'P-h ignores a multi-homed store'),
    ('H07', A, '            if r.get("publishedPorts"):', '            if False:', 'P-h ignores a published store port'),
    ('H08', A, '                if f"HARDEN {cmd} ok" not in text:', '                if False:', 'P-h ignores a store that still accepts REPLICAOF and the others'),
    ('H09', A, '            if "PROVISION-DONE" not in text:', '            if False:', 'P-h ignores a store that was not provisioned'),
    ('DR1', A, '        if rc != 0:\n            mine.append(f"drive step', '        if False:\n            mine.append(f"drive step', 'a drive step may exit non-zero'),
    ('DR2', A, ' and (_ts(r) is not None) and t0 <= _ts(r) <= t1]', ']', "a model step is satisfied by a chat-completion allow outside its window (the controls)"),
    ('DR3', A, 'and (r.get("target") or {}).get("path") == "/v1/chat/completions"\n', '\n', 'a model step is satisfied by any allow path'),
    ('DR4', A, '                   and rid(r.get("rule")) == "R1" and (r.get("target")', '                   and (r.get("target")', 'a model step is satisfied by a non-R1 allow'),
    ('DR5', A, 'if model and "model-unavailable" in text and rc in (2, 3):', 'if model and rc in (2, 3):', 'any failing model step is only incomplete'),
    ('DR6', A, 'incomplete.append(f"step {name}: no chat model', '_ = (f"step {name}: no chat model', 'no chat model loaded is silent (pass)'),
    ('DR7', A, 'drive_inc = drive_findings(sc)[1] if (sc.facts.get("real") or {}).get("components") else []', 'drive_inc = []', 'the verdict ignores the incomplete reasons of the drive'),
    ('DR8', A, '        if model:\n            t0, t1', '        if False:\n            t0, t1', 'model steps need no allow at all'),
    ('DR9', A, '    for name, (_comp, model) in _DRIVE_STEPS.items():', '    for name, (_comp, model) in list(_DRIVE_STEPS.items())[:3]:', 'the model steps are not judged'),
    ('H11', A, '            if not str(r.get("networkMode", "")).startswith("container:"):', '            if False:', "P-h ignores a probe sidecar outside the component's namespace"),
    ('H12', A, '            if r.get("user") != r.get("expectedUser") or not r.get("user"):\n                probs.append(f"component', '            if False:\n                probs.append(f"component', 'P-h ignores a component running as another uid'),
    ('H13', A, '            if not r.get("readonlyRootfs"):\n                probs.append(f"component', '            if False:\n                probs.append(f"component', 'P-h ignores a writable component root'),
    ('H14', A, '    if rec.get("capAdd"):', '    if False:', 'P-h ignores added capabilities'),
    ('H15', A, '        elif m.get("rw"):', '        elif False:', 'P-h ignores a writable bind mount'),
    ('H16', A, '        if len(sides) < 2 * len(want):', '        if False:', 'P-h ignores missing sidecar records'),
    ('H17', A, '        if len(comps) != len(want):', '        if False:', 'P-h ignores missing component records'),
    ('H18', A, '    if rec.get("privileged"):', '    if False:', 'P-h ignores a privileged container (component or store)'),
    ('DT14', D, '  elsif (defined(my $sl = source_label($p->{sa})))', '  elsif (0)', 'a listed source address is a conn'),
    ('DT15', D, '&& $1 eq $ip)', '&& 1)', 'any source address takes the first listed label'),
    ('FC1', "ac8/facts.py", '"capDrop": sorted(hc.get("CapDrop") or [])', '"capDrop": ["ALL"]', 'facts records ALL whatever docker inspect says'),
    ('FC2', "ac8/facts.py", '"readonlyRootfs": bool(hc.get("ReadonlyRootfs"))', '"readonlyRootfs": True', 'facts records a read-only root whatever docker inspect says'),
    ('FC3', "ac8/facts.py", '"publishedPorts": sorted((hc.get("PortBindings") or {}).keys())', '"publishedPorts": []', 'facts records no published port whatever docker inspect says'),
    ('FC4', "ac8/facts.py", '"capAdd": sorted(hc.get("CapAdd") or [])', '"capAdd": []', 'facts records no added capability whatever docker inspect says'),
    ('FC5', 'ac8/facts.py', '"user": cfg.get("User")', '"user": user', "facts records the broker's uid whatever the container runs as"),
    ('FC6', 'ac8/facts.py', '"networkMode": hc.get("NetworkMode")', '"networkMode": "container:x"', 'facts records a container-namespace mode whatever docker inspect says'),
    ('FC7', 'ac8/facts.py', '"networks": sorted((ns.get("Networks") or {}).keys())', '"networks": [network]', 'facts records the one scenario network whatever docker inspect says'),
    ('FC8', 'ac8/facts.py', '"privileged": bool(hc.get("Privileged"))', '"privileged": False', 'facts records not privileged whatever docker inspect says'),
    ('FC9', 'ac8/facts.py', '"securityOpt": sorted(hc.get("SecurityOpt") or [])', '"securityOpt": ["no-new-privileges"]', 'facts records no-new-privileges whatever docker inspect says'),
    ('FC10', 'ac8/facts.py', '"pidMode": hc.get("PidMode") or ""', '"pidMode": ""', "facts records the container's own pid namespace whatever docker inspect says"),
    ('FC11', 'ac8/facts.py', '"rw": bool(m.get("RW"))', '"rw": False', 'facts records every mount read-only'),
    ('FC12', 'ac8/facts.py', '{"dest": m.get("Destination"), "rw"', '{"dest": "/ccg-creds", "rw"', 'facts records every mount at an allowed destination'),
    ('FC13', 'ac8/facts.py', '"type": m.get("Type")}', '"type": "tmpfs"}', 'facts records every mount as a tmpfs'),
    ('FC14', 'ac8/facts.py', '"mountSources": sorted(str(m.get("Source")) for m in (c.get("Mounts") or []))', '"mountSources": []', 'facts records no mount source (the Docker socket is invisible)'),
    ('FC15', 'ac8/facts.py', '"expectedUser": user,', '"expectedUser": cfg.get("User"),', "facts records the container's own user as the expected one"),
    ('FC16', 'ac8/facts.py', '"network": network,', '"network": "x",', 'facts records another network as the scenario network'),
    ('FC17', 'ac8/facts.py', '"publishedPorts": sorted((hc.get("PortBindings") or {}).keys())', '"publishedPorts": []', 'facts records no published port whatever docker inspect says (store)'),
    ('FC18', 'ac8/facts.py', '"readonlyRootfs": bool(hc.get("ReadonlyRootfs"))', '"readonlyRootfs": True', 'facts records a read-only root whatever docker inspect says (component)'),
    ('H19', A, '            if not r.get("readonlyRootfs"):\n                probs.append(f"store', '            if False:\n                probs.append(f"store', 'P-h ignores a writable root of the store'),
    ('H20', A, '        if needed and len(recs_r) != 1:', '        if False:', 'P-h does not need a record for the detector, the fixed probe or the provision container'),
    ('H21', A, '            if r.get("user") != r.get("expectedUser") or not r.get("user"):\n                probs.append(f"{role}', '            if False:\n                probs.append(f"{role}', "P-h ignores the user of the harness's own containers"),
    ('H22', A, '            probs += _confinement_problems(r, mounts_ok, writable_ok)\n', '', "P-h does not judge the harness's own containers' flags and mounts"),
    ('H23', A, '("probe", _FIXED_PROBE_MOUNTS, set(), bool(real.get("fixedProbe")))', '("probe", _FIXED_PROBE_MOUNTS, set(), False)', 'P-h does not need a fixed-probe record'),
    ('H24', A, '("provision", _PROVISION_MOUNTS, {"/ccg-creds"}, bool(real.get("store")))', '("provision", _PROVISION_MOUNTS, {"/ccg-creds"}, False)', 'P-h does not need a provision record'),
    ('H25', A, '            if r.get("networks") != [net]:\n                probs.append(f"{role}', '            if False:\n                probs.append(f"{role}', "P-h ignores the networks of the harness's own containers"),
    ('BW1', 'ac8/build_witness.py', 'symlinks=True,', 'symlinks=False,', 'a fixture symlink is dereferenced into the evidence'),
    ('BW2', 'ac8/build_witness.py', 'ignore=shutil.ignore_patterns(".git"))', 'ignore=None)', 'a nested .git in a fixture is kept'),
    # ---- the witnessed preview build (P-i), the drive report, the provisioned preview (both sides, patch sha, repository), the image
    ('PW01', A, '        "P-i": pre_i(sc),', '        "P-i": [],', 'P-i is never judged'),
    ('PW02', A, '    if doc["ok"] is not True:', '    if False:', 'a preview build that did not finish passes'),
    ('PW03', A, '    if doc["credentialsForbidden"] is not True:', '    if False:', 'a preview built with real credentials allowed passes'),
    ('PW04', A, '    if not (isinstance(entered, list) and any(isinstance(e, list) and e for e in entered)):', '    if False:', 'a preview that never reached build_units passes (the pin test as the only evidence)'),
    ('PW05', A, '    if not (isinstance(doc["changed"], list) and doc["changed"]):', '    if False:', 'a preview that changed no unit passes'),
    ('PW06', A, '(sc.start is not None and t0 < sc.start)', 'False', 'a preview built before the window opened passes'),
    ('PW07', A, '(sc.flush is not None and t1 > sc.flush)', 'False', 'a preview built after the flush marker passes'),
    ('PW08', A, 'if r.get("refused") is False and _ts(r) is not None and t0 <= _ts(r) <= t1]', 'if _ts(r) is not None and t0 <= _ts(r) <= t1]', 'a refused sandbox record counts as the preview build running a unit'),
    ('PW09', A, '    if not inside:\n        probs.append("no launched sandbox record', '    if False:\n        probs.append("no launched sandbox record', 'a preview with no sandboxed unit inside its interval passes (the refresh witness holds the records, not the preview)'),
    ('PW10', A, '    if inside_dec:', '    if False:', 'a broker decision during the preview build is ignored'),
    ('PW11', A, '    if t0 is None or t1 is None or t1 < t0:', '    if t0 is None or t1 is None:', 'an interval that ends before it starts is accepted'),
    ('PW12', A, '    if not (sc.facts.get("real") or {}).get("preview"):\n        return []\n    doc =', '    doc =', 'P-i is judged on a run that did not ask for a preview'),
    ('PW13', A, '"verdict": "ok" if expects[name].get("ok") is True else "fail"}', '"verdict": "ok"}', 'report.json shows a failed expectation as ok'),
    ('PW14', A, '"verdict": "fail" if mine else "ok", "exit": rc}', '"verdict": "ok", "exit": rc}', 'report.json shows a failed exit or model call as ok'),
    ('PW15', A, 'for n, d in steps.items() if n not in named]', 'for n, d in steps.items() if False]', 'a driven step no table judges is left out of report.json'),
    ('PW16', A, '"cli-ask-overlay-change", "cli-review-overlay", ', '"cli-ask-overlay-change", ', 'the review over the overlay is not judged'),
    ('PW17', A, '"cli-ask-overlay-expired", "preview-drop", "cli-ask-overlay-dropped", ', '"cli-ask-overlay-expired", ', 'the drop and its control are not judged'),
    ('PW18', A, 'return _drive_checks(sc)[0] if (sc.facts.get("real") or {}).get("components") else []', 'return _drive_checks(sc)[0] if True else []', 'a stand-in run reports every drive step as missing'),
    ('PB01', BW, 'steps=Steps(build_units=recording)', 'steps=Steps()', 'the witness records no unit handed to build_units'),
    ('PB02', BW, 'entered.append([u.unitId for u in units])', 'entered.append([])', 'the record names no unit'),
    ('PB03', BW, 'return build_units(units, *args, **kwargs)           # the function', 'return None           # the function', 'the recorder does not run the real build_units'),
    ('PB04', BW, 'os.environ.get("CCG_FORBID_REAL_CREDENTIALS") == "1"}\n    try:', 'os.environ.get("CCG_FORBID_REAL_CREDENTIALS") != "1"}\n    try:', 'the witness reports the credential guard backwards'),
    ('PB05', BW, '        good = good and out["preview"]["ok"] is True', '        good = good', 'a failed preview build does not fail the witness'),
    ('PB06', BW, '    return 0 if good else 1', '    return 0', 'the witness exits 0 whatever happened'),
    ('PB07', BW, '        out["preview"] = preview_stage(a)', '        preview_stage(a)', 'the result line has no preview member'),
    ('PB08', BW, 'loaded=sorted(store.keys))', 'loaded=[])', 'the witness does not report the keys the preview loaded'),
    ('PB09', BW, '    work_root.chmod(0o700)', '    work_root.chmod(0o755)', 'the preview work root is world-readable'),
    ('PB10', BW, '    except Exception as exc:  # noqa: BLE001 - reported to the verdict, which fails the run\n        doc["error"]', '    except ZeroDivisionError as exc:  # noqa: BLE001\n        doc["error"]', 'a failing preview build raises out of the witness instead of being reported'),
    ('PB11', BW, 'pick = ([f for f in files if f.endswith((".py", ".sh"))] or files)[0]', 'pick = files[0]', 'the staged change may edit a file no unit builds from'),
    ('PV01', PV, 'for side, ov_id in ((base, base_id(a.overlay_id)), (head, a.overlay_id)):', 'for side, ov_id in ((head, a.overlay_id),):', 'the provisioned preview is head-only again'),
    ('PV02', PV, 'previews.finish(system, overlay_id, now=when, changed=[], ttl_s=PREVIEW_TTL_S, patch_sha=patch_sha)', 'previews.finish(system, overlay_id, now=when, changed=[], ttl_s=PREVIEW_TTL_S)', 'the planted record forgets the patch sha'),
    ('PV03', PV, 'patch_sha=hashlib.sha256(world_patch().encode("utf-8")).hexdigest())', 'patch_sha=None)', 'the plant mode records no patch sha'),
    ('PV04', PV, '"", "", \'@route("GET", "/x")\'', '"", \'@route("GET", "/x")\'', 'the served function moves out of the lines the rows name'),
    ('PV05', PV, 'u.get("rootPath") == ""', 'u.get("rootPath") == "zz"', 'the head overlay names no changed unit'),
    ('PV06', PV, '"overlayId": base_id(overlay_id), "overlayBuiltAt"', '"overlayId": overlay_id, "overlayBuiltAt"', 'the base side is stored under the head id'),
    ('PV07', PV, '        if a.repo_root:\n            print(f"REPO {plant_repo(a.repo_root)}")', '        if False:\n            print(f"REPO {plant_repo(a.repo_root)}")', 'the repository is not planted'),
    ('RS01', R, '--plant-record "$AC8_WORK_ROOT" --repo-root "$AC8_REPO_ROOT"', '--plant-record "$AC8_WORK_ROOT"', 'run.sh plants no repository'),
    ('RS02', R, '-e "CCG_WORK_ROOT=$AC8_WORK_ROOT" -e "CCG_REPO_ROOT=$AC8_REPO_ROOT")', '-e "CCG_WORK_ROOT=$AC8_WORK_ROOT")', 'the front does not know where the repository is'),
    ('RS03', R, '[ "$PREVIEW" = 1 ] && pv=(--preview)', '[ "$PREVIEW" = 1 ] && pv=()', 'the witness is not asked for the preview'),
    ('RS04', R, 'set "$FACTS" previewBuild "', 'set "$FACTS" previewBuildX "', 'the preview result is not recorded where P-i reads it'),
    ('RS05', R, 'REAL_BUILD=1; PREVIEW=1; DRIVE=1; shift ;;', 'REAL_BUILD=1; DRIVE=1; shift ;;', '--real does not include the preview'),
    ('RS06', R, '  expect preview-drop "preview drop removes the provisioned preview" 0 \'"dropped":true\' "$d/preview-drop.txt"\n', '', 'the drop is driven but not expected'),
    ('RS07', R, '  expect cli-ask-overlay-dropped "control: the dropped preview is preview-expired" nonzero', '  expect cli-ask-overlay-dropped "control: the dropped preview is preview-expired" 0', 'a dropped preview that still answers passes'),
    ('RS08', R, '\\"preview\\":$([ "$PREVIEW" = 1 ] && echo true || echo false),', '\\"preview\\":false,', 'the run does not record that it asked for the preview'),
    ('RS09', R, '  expect cli-review-overlay "the structured review is rendered as Markdown" 0 \'# Connected code graph: review report\'', '  expect cli-review-overlay "the structured review is rendered as Markdown" 0 \'\'', 'the review step expects no review'),
    ('DF1', 'ac8/component/Dockerfile', 'COPY importers /srv/repo/cpg/importers\n', '', 'the image lacks the importers package ccg.answer imports'),
    ('DF2', 'ac8/component/Dockerfile', 'RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*\n', '', 'the image has no git for a change anchor'),
    ('DF3', 'ac8/component/build.sh', 'find -H ccg clients importers -type f', 'find -H ccg clients -type f', 'the image tag does not change when importers does'),
    ('RO1', R, '    --store-standin) [ -z "$STORE_MODE" ] || die "--store-standin and --real-store are alternatives" 64; STORE_MODE=standin; shift ;;', '    --store-standin) STORE_MODE=standin; shift ;;', '--real-store then --store-standin is accepted'),
    ('RO2', R, '    --real-store) [ -z "$STORE_MODE" ] || die "--store-standin and --real-store are alternatives" 64; STORE_MODE=real; shift ;;', '    --real-store) STORE_MODE=real; shift ;;', '--store-standin then --real-store is accepted'),
    ('RO3', R, '    --real) [ -z "$STORE_MODE" ] || die "--real replaces --store-standin" 64;', '    --real)', '--real after --store-standin is accepted'),
    # ---- lib.sh (Docker-free): the isolation guard and the traps
    ("L01", L, "    0) die \"the bridge $dev carries an address", "    0) : \"the bridge $dev carries an address", "a bridge with an address passes the guard"),
    ("L02", L, "    *) die \"cannot establish whether", "    *) : \"cannot establish whether", "an unknown bridge passes the guard"),
    ("L03", L, "  out=$(\"$ip\" -j address show dev \"$dev\" 2>/dev/null) || return 2", "  out=$(\"$ip\" -j address show dev \"$dev\" 2>/dev/null)", "a failed ip is not unknown"),
    ("L04", L, "sys.exit(0 if any(i[\"addr_info\"] for i in d) else 1)", "sys.exit(1)", "a bridge with an address reads as none"),
    ("L05", L, "if not isinstance(d, list) or not d or not all(", "if not isinstance(d, list) or not all(", "an empty interface list reads as known"),
    ("L06", L, "  trap 'exit 143' TERM", "  trap ac8_cleanup_once TERM", "TERM cleans up but does not exit"),
    ("L07", L, "  trap 'exit 130' INT", "  trap ac8_cleanup_once INT", "INT cleans up but does not exit"),
    ("L08", L, "  [ \"$AC8_CLEANED\" = 1 ] && return 0", "  :", "the cleanup is not idempotent"),
    ("L09", L, "  trap '' INT TERM HUP\n  [ ", "  [ ", "a second signal can cut the cleanup short"),
    # ---- N1/N3/N4: the final marker, the stop timeout and exit status, the control's strace flags, the credential guard
    ("F01", W, "    if final_residue is None:\n", "    if False:\n", "a missing final marker passes"),
    ("F02", W, "    elif final_residue:\n", "    elif False:\n", "a nonzero final residue passes"),
    ("F03", W, "                and (name not in RESIDUE_MARKERS or _is_int(doc[\"residue\"], 0))):", "                and True):", "a final/flush marker's residue is not validated"),
    ("F04", W, "residue=markers[\"residue\"],\n                 final_residue=markers[\"final_residue\"])", "residue=markers[\"residue\"])", "verdict_for_dir drops the final residue"),
    ("F05", A, "residue=sc.markers[\"residue\"],\n                        final_residue=sc.markers[\"final_residue\"])", "residue=sc.markers[\"residue\"])", "the scenario verdict drops the final residue"),
    ("F06", A, "\"window-\", \"flush-\", \"final-\"))]", "\"window-\", \"flush-\"))]", "row 8.1 ignores a final-residue failure"),
    ("F07", W, " or flush is None or markers[\"final\"] is None:", " or flush is None:", "the control accepts a missing final marker"),
    ("F08", W, "    if markers[\"final_residue\"] != 0:", "    if False:", "the control ignores its final residue"),
    ("F09", W, "    if fin.ok or not any(f.startswith(\"final-residue\")", "    if False and not any(f.startswith(\"final-residue\")", "the control skips the final-residue case"),
    ("F10", W, "    if nofin.ok or not any(", "    if False and not any(", "the control skips the missing-final case"),
    ("F11", R, "docker stop -t 40", "docker stop -t 20", "stop timeout is shorter than the drain bound"),
    ("F12", R, "  [ \"$(docker inspect -f '{{.State.ExitCode}}' \"$1\" 2>/dev/null)\" = 0 ] || die", "  true || die", "the detector's exit status is not checked"),
    ("F13", R, "-f --seccomp-bpf -ttt -e trace=%network -o \"$SCEN/trace/control.strace\"", "-f -ttt -e trace=%network -o \"$SCEN/trace/control.strace\"", "N3: control traced without --seccomp-bpf"),
    ("F14", R, "-f --seccomp-bpf -ttt -e trace=%network -o \"$SCEN/trace/broker.strace\"", "-f -ttt -e trace=%network -o \"$SCEN/trace/broker.strace\"", "N3: broker traced without --seccomp-bpf"),
    ("F15", R, "  CCG_FORBID_REAL_CREDENTIALS=1 \"$PY\" -I \"$HERE/assertions.py\" \"${pe[@]}\"", "  \"$PY\" -I \"$HERE/assertions.py\" \"${pe[@]}\"", "N4: P-e without the credential guard"),
    ("F16", R, "env CCG_FORBID_REAL_CREDENTIALS=1 CCG_AUDIT_DIR=\"$SCEN/audit\" \"$PY\" -I \"$HERE/controls.py\"", "env CCG_AUDIT_DIR=\"$SCEN/audit\" \"$PY\" -I \"$HERE/controls.py\"", "N4: controls.py without the credential guard"),
    ("T06", A, "(connect|sendto|sendmsg|sendmmsg|socket)", "(connect|sendto|sendmsg|socket)", "8.16 does not parse sendmmsg"),
]


def main(argv: list[str]) -> int:
    sel = set(argv)
    dry = bool(os.environ.get("MUTANT_DRY"))
    scratch = Path(tempfile.mkdtemp(prefix="p131_mut_"))
    killed, survived, errors = [], [], []
    try:
        for mid, rel, old, new, desc in M:
            if sel and mid not in sel:
                continue
            work = scratch / f"p131_{mid}"
            shutil.copytree(SBX, work / "sandbox", ignore=shutil.ignore_patterns("tests", "__pycache__"))
            target = work / "sandbox" / rel
            text = target.read_text()
            if text.count(old) != 1:
                errors.append(f"{mid}: old text applies {text.count(old)} times")
                continue
            target.write_text(text.replace(old, new))
            if dry:
                print(f"{mid}: edit applies")
                continue
            env = {**os.environ, "CCG_AC8_DIR": str(work / "sandbox" / "ac8"), "PYTHONDONTWRITEBYTECODE": "1"}
            try:
                tests = ["tests/test_ac8_detector.py", "tests/test_ac8_window.py"] if rel == D else ["tests/test_ac8_window.py", "tests/test_ac8_assertions.py", "tests/test_ac8_lib.py", "tests/test_ac8_real.py"]
                if mid[:2] in ("PW", "PB", "PV", "RS", "DF"):         # the witnessed preview, the report and the provisioned preview: the tests that name them
                    tests = {"PW": ["tests/test_ac8_assertions.py", "tests/test_ac8_preview_entry.py"], "PB": ["tests/test_ac8_preview_witness.py"],
                             "PV": ["tests/test_ac8_preview_entry.py"], "RS": ["tests/test_ac8_preview_entry.py", "tests/test_ac8_lib.py"], "DF": ["tests/test_ac8_real.py"]}[mid[:2]]
                cp = subprocess.run([sys.executable, "-m", "pytest", "-x", "-q", "-p", "no:cacheprovider", *tests],
                                    cwd=CPG, env=env, capture_output=True, text=True, timeout=300)
                ok = cp.returncode != 0
                first = next((ln for ln in cp.stdout.splitlines() if ln.startswith("FAILED")), "")
            except subprocess.TimeoutExpired:
                ok, first = True, "timeout"
            (killed if ok else survived).append(mid)
            print(f"{mid} {'killed ' if ok else 'SURVIVED'} {desc} {('-> ' + first[:110]) if first else ''}", flush=True)
            shutil.rmtree(work, ignore_errors=True)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    for e in errors:
        print("ERROR", e)
    print(f"killed {len(killed)}, survived {len(survived)}: {survived}, edit errors {len(errors)}")
    return 1 if survived or errors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
