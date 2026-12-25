# Change History — dev-env

> Dated log of actual changes to the `dev-env` component. Most recent first.

## 2026-12-25 — `start` and `status` built, not yet in use (GAL-F0080, U4)

**What:** one command starts the main database, both falkor-chat servers, ccg's database and the
dashboard, each server in its own systemd user unit with an explicit environment, and says per
service whether it is ready. `status` shows what runs, how a service ended, a leftover drain file and
ccg's rebuild; `start --rebuild-ccg` launches one. Nothing of the caller's environment reaches a service,
and a Docker that is not on this machine is refused. Plan `docs/plans/dev-environment-switch.md` §3.1 to
§3.3 and §3.6; reviews `docs/reviews/dev-environment-switch-impl.md`,
`docs/reviews/dev-environment-switch-security.md`; cold start times
`docs/reviews/dev-environment-switch-evidence/README.md`.

**Open:** `stop`, the broker, the agents' hooks, and the activation on the live environment.
