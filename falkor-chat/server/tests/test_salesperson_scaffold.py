"""Regression coverage for the shared `salesperson` `WorkflowDef` scaffold (K-052
M6, `docs/plans/workflow-catalog-lookup.md` §2.4/§3.3/§5).

Three properties, per the plan's own "Additional coverage" list:

  1. `SALESPERSON_DEF` publishes clean — `_validate_def_spec`'s invariants (exactly
     one start step, ≥ 1 transition, a structurally-sound `cmp` guard) all pass for
     the real shipped constant, exercised through the real `publish_workflow_def`.
  2. A republish of the byte-identical spec is a clean structural no-op — the
     version-bump discipline §2.5 depends on (each sibling capability bumps the
     def's version rather than re-publishing `v1`) only works if a same-version
     republish is provably harmless, not merely assumed so.
  3. **The safety-critical one**: `ctx.endConversation` never becomes truthy across
     an ordinary, arbitrarily-long multi-turn conversation, so the `assistant ->
     ended` transition never fires and silently ends the demo run mid-conversation.
     Nothing in this def's tool set (`post_message`, `lookup_product_fact`,
     `filter_products`) ever writes to `ctx`, and the ordinary chat-resume path
     (`services.resume_workflow_run` -> `executor.resume` with **no** `run_ctx_json`)
     never merges anything into it either — unlike `submit_workflow_input`'s
     human/API input path. A companion test proves the guard mechanism itself is
     real (not vacuously never-firing because it's broken) by driving the one path
     that *does* set `ctx.endConversation` explicitly.

All three run offline against `ws:test` — no LLM, no network. The `assistant` step's
agent loop is driven by a scripted stub `chat()` (never a real model), mirroring
`test_executor_agent.py`'s stub collaborators.
"""

from __future__ import annotations

import itertools
import json
import re
from pathlib import Path

from falkorchat import proof_defs, shop_turn
from falkorchat.config import CallContext
from falkorchat.executor import WorkflowExecutor
from falkorchat.llm import ChatResult, ToolCall
from falkorchat.proof_defs import SALESPERSON_DEF, SALESPERSON_MAX_STEPS
from falkorchat.services import Services

CTX = CallContext(ws="test", actor="u1")

KEY = SALESPERSON_DEF["key"]
#: Published under a **test-only version** (mirrors `test_process_flow.py`'s
#: `v1-test` convention) — `conftest.wf_repo` wipes `reference` at fixture setup,
#: so a finished pytest session leaves the last workflow test's defs behind;
#: publishing the production `salesperson@v1` from here would make
#: `seed_salesperson.sh`'s "already present — no-op" line untrustworthy.
VERSION = "v1-test"
TEST_DEF = {**SALESPERSON_DEF, "version": VERSION}


# ── stubs (mirrors test_executor_agent.py's collaborators) ────────────────────

_SCHEMAS = {
    "post_message": {
        "type": "function",
        "function": {
            "name": "post_message",
            "description": "Post a message to the customer.",
            "parameters": {
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
            },
        },
    },
    "lookup_product_fact": {
        "type": "function",
        "function": {
            "name": "lookup_product_fact",
            "description": "Look up one product's category/price by name.",
            "parameters": {
                "type": "object",
                "properties": {"name": {"type": "string"}},
                "required": ["name"],
            },
        },
    },
    "filter_products": {
        "type": "function",
        "function": {
            "name": "filter_products",
            "description": "List products by category and/or price range.",
            "parameters": {
                "type": "object",
                "properties": {
                    "category": {"type": "string"},
                    "minPrice": {"type": "number"},
                    "maxPrice": {"type": "number"},
                },
                "required": [],
            },
        },
    },
    # K-053 M6: the five cart/order tools v2 grants — never dispatched by either
    # guard-safety test below (the def's own tools never write `ctx`), only
    # offered. Present so `_run_agent_node`'s `[self._tools.schema(name) for
    # name in granted]` offering loop has a schema for every v2-granted name.
    "view_cart": {
        "type": "function",
        "function": {
            "name": "view_cart",
            "description": "View the customer's current cart.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    "add_to_cart": {
        "type": "function",
        "function": {
            "name": "add_to_cart",
            "description": "Add a quantity of a product to the cart.",
            "parameters": {
                "type": "object",
                "properties": {
                    "productId": {"type": "string"},
                    "quantity": {"type": "integer"},
                },
                "required": ["productId"],
            },
        },
    },
    "remove_from_cart": {
        "type": "function",
        "function": {
            "name": "remove_from_cart",
            "description": "Remove a quantity of a product from the cart.",
            "parameters": {
                "type": "object",
                "properties": {
                    "productId": {"type": "string"},
                    "quantity": {"type": "integer"},
                },
                "required": ["productId"],
            },
        },
    },
    "clear_cart": {
        "type": "function",
        "function": {
            "name": "clear_cart",
            "description": "Remove every item from the cart.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    "place_order": {
        "type": "function",
        "function": {
            "name": "place_order",
            "description": "Place an order for everything currently in the cart.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    "view_order": {
        "type": "function",
        "function": {
            "name": "view_order",
            "description": "Show the customer's latest order.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    # K-054 M6: the two durable-profile tools v3 grants — same "present so the
    # offering loop has a schema, never dispatched by either guard-safety test
    # below" posture as the cart tools above.
    "get_profile": {
        "type": "function",
        "function": {
            "name": "get_profile",
            "description": "Look up the customer's stored name/delivery address.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    "save_profile": {
        "type": "function",
        "function": {
            "name": "save_profile",
            "description": "Save (or update) the customer's name/delivery address.",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "deliveryAddress": {"type": "string"},
                },
                "required": [],
            },
        },
    },
    # K-055 M6: the NL-query tool v4 grants — same "present so the offering
    # loop has a schema, never dispatched by either guard-safety test below"
    # posture as the cart/profile tools above.
    "query_graph_data": {
        "type": "function",
        "function": {
            "name": "query_graph_data",
            "description": (
                "Answer an arbitrarily-phrased question against structured "
                "graph data."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {"type": "string"},
                    "dataset": {"type": "string"},
                },
                "required": ["question", "dataset"],
            },
        },
    },
}


class StubRegistry:
    """Records dispatches; returns a canned success string per tool. Never called
    by the guard-safety tests below (nothing in this def's tools writes `ctx`) —
    this only makes the agent loop's tool-calling machinery itself runnable."""

    def __init__(self):
        self.dispatched: list[tuple[str, dict]] = []

    def schema(self, name):
        return _SCHEMAS[name]

    def dispatch(self, name, arguments, *, ctx, run):
        self.dispatched.append((name, arguments))
        return json.dumps({"ok": True})


class ScriptedTurnLLM:
    """One simulated customer turn = one `post_message` tool call, then a final
    text — replayed forever so it can drive an arbitrary number of turns. Never
    emits anything that could be mistaken for a `ctx` write: the agent loop itself
    has no mechanism to write `ctx` from a `ChatResult` at all (§2.4 — only
    `submit_workflow_input`'s explicit input-merge path can)."""

    def __init__(self, reply_text: str = "Sure, here you go."):
        self._reply_text = reply_text
        self.calls = 0

    def chat(self, messages, tools):
        self.calls += 1
        if self.calls % 2 == 1:
            return ChatResult(
                text="",
                tool_calls=[ToolCall(
                    id=f"call{self.calls}", name="post_message",
                    arguments={"text": self._reply_text},
                )],
            )
        return ChatResult(text=self._reply_text)


def _make_services(repo, *, llm):
    """Real service + real engine, deterministic ids/clocks — mirrors
    `test_process_flow.py`'s `_make_services`."""
    ids = (f"id{n}" for n in itertools.count(1))
    services = Services(repo, clock=lambda: 1000, id_gen=lambda: next(ids))
    sr_ids = (f"sr{n}" for n in itertools.count(1))
    sr_clock = itertools.count(2000)
    services.set_executor(WorkflowExecutor(
        services, repo, llm=llm, tool_registry=StubRegistry(), guard_judge=None,
        id_gen=lambda: next(sr_ids), clock=lambda: next(sr_clock),
    ))
    return services


def _seed_thread(repo, *, channel_id, thread_id, user_id, msg_id, text):
    repo.create_channel(CTX.ws, channel_id=channel_id, name=channel_id, created_at=100)
    repo.create_thread(
        CTX.ws, channel_id=channel_id, thread_id=thread_id, title="chat",
        created_at=110,
    )
    repo.ensure_user(CTX.ws, user_id=user_id, display_name="Customer")
    repo.post_first_message(
        CTX.ws, thread_id=thread_id, msg_id=msg_id, author_id=user_id,
        text=text, role="user", created_at=120,
    )


# ── 1. the def itself publishes clean ──────────────────────────────────────────


def test_salesperson_def_publishes_clean_through_validate_def_spec(wf_repo):
    """`_validate_def_spec`'s invariants all pass for the real shipped constant:
    exactly one start step (`assistant`), >= 1 transition, and a structurally-sound
    `cmp` guard (`guards.validate_cmp`) — exercised through the real
    `publish_workflow_def`, not a copy of the spec."""
    services = _make_services(wf_repo, llm=None)

    pub = services.publish_workflow_def(CTX, **TEST_DEF)

    assert (pub["key"], pub["version"]) == (KEY, VERSION)
    assert pub["stepCount"] == 2       # `assistant` + `ended`
    assert pub["transitionCount"] == 1  # the one `ctx.endConversation` guard

    mat = services.materialize_def(CTX, key=KEY, version=VERSION)
    snap = services.get_snapshot(CTX, key=KEY, version=VERSION)
    assert mat["stepCount"] == 2
    assert snap["start_key"] == "assistant"
    assert {s["key"]: s["type"] for s in snap["steps"]} == {
        "assistant": "agent", "ended": "decision",
    }
    assert len(snap["transitions"]) == 1
    # `guard` (like `config`) is an OPAQUE SERIALIZED STRING on read-back
    # (`falkor-chat/AGENTS.md` rule 8 — "ctx, input, output ... are serialised
    # strings"; the same holds for a step's `config` / a transition's `guard`).
    guard = json.loads(snap["transitions"][0]["guard"])
    assert guard == {
        "kind": "cmp", "path": "ctx.endConversation", "op": "truthy",
    }
    # The whole config survives the publish/materialize round trip through the graph's
    # opaque-string storage.
    stored = json.loads(next(s for s in snap["steps"] if s["key"] == "assistant")["config"])
    assert stored == SALESPERSON_DEF["steps"][0]["config"]


#: The tools granted since `v4`, and `view_order` since `v10`. Written out, so that a bump which
#: drops one fails here: `config.tools` is create-only, and nothing complains about a missing
#: one at run time.
TOOLS = [
    "post_message", "lookup_product_fact", "filter_products",
    "view_cart", "add_to_cart", "remove_from_cart", "clear_cart",
    "place_order", "view_order", "get_profile", "save_profile", "query_graph_data",
]


def _config():
    return next(s for s in SALESPERSON_DEF["steps"] if s["key"] == "assistant")["config"]


def test_v10_changes_the_prompt_drops_the_model_and_grants_view_order_and_nothing_else():
    """The model is chosen per deployment (`docs/plans/cyber-storefront.md` §3.8), so the def
    names none. The topology stays that of v9: another topology under a new version is
    fine for the graph, but nothing in the plan asks for it."""
    assert SALESPERSON_DEF["version"] == "v10"
    config = _config()
    assert config == {
        "waitsForHuman": True, "systemPrompt": config["systemPrompt"], "tools": TOOLS,
        "requiredTools": ["post_message"], "maxIterations": 8,
    }
    assert [(s["key"], s["type"]) for s in SALESPERSON_DEF["steps"]] == [
        ("assistant", "agent"), ("ended", "decision"),
    ]
    assert SALESPERSON_DEF["transitions"] == [{
        "from": "assistant", "to": "ended", "on": "ended", "order": 0,
        "guard": {"kind": "cmp", "path": "ctx.endConversation", "op": "truthy"},
    }]


def _sentences(text: str) -> list[str]:
    """`text` cut after each period that white space follows."""
    return [s.strip() for s in re.split(r"(?<=\.)\s+", text) if s.strip()]


def _sentence(*words: str) -> str:
    """The one sentence of the prompt with all of `words`."""
    [found] = [s for s in _sentences(_config()["systemPrompt"]) if all(w in s for w in words)]
    return found


def test_the_prompt_keeps_the_language_rules():
    assert "English" in _sentence("Reply in the language named by `language`", "CONTEXT")
    assert "no drifting into a different language" in _sentence("governs your entire reply")


def test_the_prompt_names_the_id_sources_the_guard_accepts():
    """K-078: an add takes its ID from a lookup of this turn, a remove also from the cart. The
    sources must be those of `executor._GROUNDING_SOURCES`, or the guard holds what the prompt
    asked for."""
    add = _sentence("To add an item")
    for part in ("`lookup_product_fact`", "`filter_products`", "same turn", "copied exactly"):
        assert part in add
    assert "view_cart" not in add
    assert "not enough for an add" in _sentence("you only saw in `view_cart`")
    assert "`view_cart`" in _sentence("To remove an item")
    assert "never translate it" in _sentence("is an identifier")
    asked = _sentence("Only add or remove what")
    assert "in their current message" in asked and "agreed to when the shop asked" in asked
    assert "lists the catalog" in _sentence("finds no exact match")
    assert "rather than adding anything" in _sentence("nothing in the list matches")


def test_the_prompt_says_what_the_shop_already_shows():
    shown = _sentence("The shop itself shows", "above your words")
    for part in ("names", "prices"):
        assert part in shown
    said = _sentence("do not repeat")
    assert "\"it\"" in said and "\"these\"" in said
    # Only where the agent says what there is, everyday words are wrong (FR-16).
    assert said.endswith(
        "unless you say which products there are or were found: then use their exact names.")


def test_the_prompt_leaves_cart_order_and_address_to_the_shop():
    """`shop_turn._alone`: the agent's words are not shown there, so it calls the tool that lets
    the shop answer, and says nothing."""
    alone = _sentence("The shop answers everything about")
    for part in ("cart", "total", "free shipping", "order", "address", "not shown"):
        assert part in alone
    call = _sentence("call the tool that fits")
    assert all(tool in call for tool in ("`view_cart`", "`view_order`", "`get_profile`"))
    assert _sentence("Then end your turn without a message.")
    other = _sentence("In any other answer")
    assert "do not mention" in other and "do not call the cart tools" in other
    assert "CONTEXT names what is in the cart" in other
    assert "`view_order`" in _sentence("To cancel an order")
    assert "never `place_order`" in _sentence("about an earlier order")


def test_the_prompt_answers_returns_and_the_warranty_in_words_also_about_an_order():
    """They are rules of the shop. An agent that only calls `view_order` leaves the reply to the
    shop (`shop_turn._alone`), which then shows the order and never the rule."""
    paragraph = next(p for p in _config()["systemPrompt"].split("\n\n") if "To cancel an order" in p)
    rule = _sentence("Returns and the warranty are shop rules")
    assert rule in paragraph                    # beside the rule it is the exception to
    for part in ("\"my order\"", "\"my purchase\"", "answer in words", "`about` `shop`",
                 "and call no tool for that"):
        assert part in rule
    # The other sentence that sends questions about an order to `view_order` agrees with it.
    assert "except about returns or the warranty" in _sentence("about an earlier order")


def test_the_prompt_names_every_question_the_shop_asks_for_the_agent():
    """Those of `post_message`'s `ask` (`shop_turn._DECLARATIONS`), and what goes in `about`."""
    paragraph = next(p for p in _config()["systemPrompt"].split("\n\n") if "`ask`" in p)
    for value in shop_turn._DECLARATIONS["ask"]["enum"]:
        assert f"`{value}`" in paragraph
    assert "`product`" in _sentence("does not sell") and "does not have it" in _sentence(
        "does not sell")
    assert "`shop`" in _sentence("thanks", "greeting") and "one short sentence" in _sentence(
        "thanks", "greeting")
    assert set(re.findall(r"`about` `(\w+)`", paragraph)) <= set(
        shop_turn._DECLARATIONS["about"]["enum"])


def test_the_prompt_gives_a_rating_or_figure_as_it_is_written():
    rule = _sentence("a rating or a figure")
    assert "as it is written" in rule and "what it means or allows" in rule


def test_the_prompt_says_what_the_shop_does_not_show():
    """The agent has to say it then (`shop_turn._facts`)."""
    assert "`query_graph_data`" in _sentence("It does not show")
    alone = _sentence("sentence of its own")        # or the check ties it to the product (V-11)
    assert all(w in alone for w in ("average", "highest", "lowest", "without a product name"))


def test_the_prompt_answers_from_the_product_page_and_admits_what_is_not_there():
    """It replaces v9's "Never claim not to know", which left a small model no honest answer."""
    prompt = _config()["systemPrompt"]
    assert "Never claim not to know" not in prompt
    assert "`lookup_product_fact`" in _sentence("question about a product")
    assert "say that the shop does not have that information" in _sentence(
        "do not contain the answer")


def test_the_prompt_admits_that_older_messages_are_out_of_sight():
    assert "cannot see" in _sentence("`earlierMessagesNotShown`")


def test_the_prompt_says_what_the_note_about_the_customers_own_changes_is():
    note = _sentence("`cartChangedByCustomer`")
    assert "what the customer changed in the cart on the page since your last reply" in note
    after = _sentence("also while you answer")
    assert ("do not correct or apologise for what you said about the cart before because of "
            "such a change") in after
    assert _sentence("If what you said was wrong when you said it, correct it.")
    assert _sentence("It is no request.")


def test_the_prompt_does_not_add_with_an_id_of_the_cart_or_an_order():
    """`executor._ADD_GROUNDING` holds such a call, and it costs one of the eight."""
    rule = _sentence("is not enough for an add")
    assert "`view_cart`" in rule and "`view_order`" in rule


def test_the_prompt_reads_the_profile_for_the_address_only():
    """The shop answers `get_profile` with the address, so it is no answer to "What is my
    name?"."""
    assert "address" in _sentence("Call `get_profile`")
    name = _sentence("If they ask for their name")
    assert "do not call `get_profile`" in name and "cannot see" in name


def test_the_prompt_reads_the_shop_rules_from_the_constants():
    rules = next(p for p in _config()["systemPrompt"].split("\n\n") if "Shop rules" in p)
    for part in ("$150", "$15 ", "within 7 days of delivery", "2 years"):
        assert part in rules
    source = Path(proof_defs.__file__).read_text("utf-8")
    for constant in ("FREE_SHIPPING_FROM", "SHIPPING_CHARGE", "RETURN_DAYS", "WARRANTY_YEARS"):
        assert f"{{pricing.{constant}}}" in source


def test_the_prompt_sends_every_order_through_the_shops_question():
    """The shop asks, not the agent (`shop_turn`), so the agent must call `place_order` at the
    first request too."""
    order = _sentence("call `place_order`", "wants to order")
    assert "agrees" in order
    assert "`save_profile` first" in _sentence("delivery address in the same message")
    assert "Never invent a delivery address." in _config()["systemPrompt"]


def test_the_prompt_asks_for_one_message_at_most():
    """Seen in the paid trials: a second message that corrected or repeated the first, and a
    retelling of what the shop shows and asks."""
    one = _sentence("at most one message")
    assert "end your turn" in one and "never send a second one" in one
    assert "asks" in _sentence("Do not tell the customer what the shop shows")


def test_the_prompt_says_what_a_placed_order_does_not_tell():
    """`place_order` answers with the status "placed" and nothing about shipping. In the paid
    trials the agent said of a new order that it was already travelling."""
    rule = _sentence("A placed order is only recorded")
    assert "do not know whether or when it is sent or arrives" in rule
    assert "never say that it has been sent or is moving" in rule


def test_the_prompt_keeps_the_delivery_rule():
    last = _config()["systemPrompt"].split("\n\n")[-1]
    assert "calling the `post_message` tool" in last and "Never pass `mentions`" in last


def test_the_prompt_names_no_product_and_no_model():
    """It is not tuned to one catalogue or one model, and gives away no answer of the tests."""
    catalog = Path(__file__).resolve().parents[2] / "scripts" / "data" / "catalog.json"
    prompt = _config()["systemPrompt"].lower()
    words = [p["name"].lower() for p in json.loads(catalog.read_text("utf-8"))["products"]]
    words += ["haiku", "claude", "ministral", "qwen"]
    assert not [word for word in words if word in prompt]


# ── 2. a same-version republish is a clean structural no-op ───────────────────


def test_republish_of_a_byte_identical_topology_is_a_clean_no_op(wf_repo):
    """The version-bump discipline (§2.5) three sibling capabilities depend on:
    K-053/K-054/K-055 each republish the FULL cumulative step config at a bumped
    version, relying on the *unchanged* topology across versions never hitting the
    K-034 409 conflict path. Proven here at the more basic level first — republishing
    the exact same (key, version) with byte-identical content must be a harmless,
    structurally-identical no-op, not merely assumed safe."""
    services = _make_services(wf_repo, llm=None)

    first = services.publish_workflow_def(CTX, **TEST_DEF)
    second = services.publish_workflow_def(CTX, **TEST_DEF)

    assert second == first


def test_v1_and_v2_coexist_in_the_same_workspace_without_conflict(wf_repo):
    """The version-bump discipline itself (§2.5, K-053), one level up from the
    same-version no-op above: `(key, version)` is the composite identity, so
    `salesperson@v1` and `salesperson@v2` are two distinct `WorkflowDef`/
    `WorkflowDefSnapshot` pairs sharing one `key`. Publishing/materializing
    BOTH into the same workspace — the shared dev instance's real state once
    K-053's live seed runs, since K-052's `salesperson@v1` was seeded first —
    must not corrupt either: this is the concrete proof that a version bump
    never hits the K-034 409 topology-conflict path, not merely an assumption
    resting on "the topology text looks the same." `old_v1`'s topology is
    reconstructed from the *live* `SALESPERSON_DEF` (steps/transitions/start
    are unchanged by the v2 bump — only `config.tools`/`systemPrompt`
    differ, §2.5's own rule) with the pre-K-053 tools/prompt substituted in.
    """
    services = _make_services(wf_repo, llm=None)
    assistant_v1 = next(s for s in SALESPERSON_DEF["steps"] if s["key"] == "assistant")
    old_v1 = {
        **SALESPERSON_DEF,
        "version": "v1-test-old",
        "steps": [
            {
                **assistant_v1,
                "config": {
                    **assistant_v1["config"],
                    "tools": ["post_message", "lookup_product_fact", "filter_products"],
                    "systemPrompt": "You are a helpful electronics-store assistant (v1).",
                },
            },
            next(s for s in SALESPERSON_DEF["steps"] if s["key"] == "ended"),
        ],
    }

    pub_v1 = services.publish_workflow_def(CTX, **old_v1)
    services.materialize_def(CTX, key=KEY, version="v1-test-old")
    pub_v2 = services.publish_workflow_def(CTX, **TEST_DEF)
    services.materialize_def(CTX, key=KEY, version=VERSION)

    assert pub_v1["stepCount"] == pub_v2["stepCount"] == 2
    assert pub_v1["transitionCount"] == pub_v2["transitionCount"] == 1

    snap_v1 = services.get_snapshot(CTX, key=KEY, version="v1-test-old")
    snap_v2 = services.get_snapshot(CTX, key=KEY, version=VERSION)
    v1_tools = json.loads(
        next(s for s in snap_v1["steps"] if s["key"] == "assistant")["config"]
    )["tools"]
    v2_tools = json.loads(
        next(s for s in snap_v2["steps"] if s["key"] == "assistant")["config"]
    )["tools"]
    # neither publish corrupted the other's stored config
    assert v1_tools == ["post_message", "lookup_product_fact", "filter_products"]
    assert "add_to_cart" in v2_tools and "add_to_cart" not in v1_tools
    assert "get_profile" in v2_tools and "get_profile" not in v1_tools
    assert "query_graph_data" in v2_tools and "query_graph_data" not in v1_tools
    assert len(v2_tools) == len(v1_tools) + 9


# ── 3. the safety-critical property: ordinary conversation never ends itself ──


def test_ordinary_multi_turn_conversation_never_fires_the_end_transition(wf_repo):
    """The single most safety-critical property of this scaffold (§2.4/§5): a
    false-positive fire of the `assistant -> ended` transition would silently end
    the demo run mid-conversation. Simulates 10 ordinary customer turns (an
    arbitrary "many" — `SALESPERSON_MAX_STEPS` leaves plenty of headroom) via the
    real chat-resume path (`resume_workflow_run`, no ctx merge) and asserts the run
    never leaves `assistant`."""
    llm = ScriptedTurnLLM()
    services = _make_services(wf_repo, llm=llm)
    services.publish_workflow_def(CTX, **TEST_DEF)
    services.materialize_def(CTX, key=KEY, version=VERSION)
    _seed_thread(
        wf_repo, channel_id="c-multi", thread_id="t-multi", user_id="u-multi",
        msg_id="m-multi", text="hi, do you have wireless mice?",
    )

    started = services.start_workflow_run(
        CTX, def_key=KEY, version=VERSION, trigger_msg_id="m-multi",
        max_steps=SALESPERSON_MAX_STEPS,
    )
    run_id = started["runId"]
    assert started["status"] == "waiting"
    assert wf_repo.get_run(CTX.ws, run_id=run_id)["atStepKey"] == "assistant"

    for turn in range(10):
        out = services.resume_workflow_run(CTX, run_id=run_id)
        assert out["status"] == "waiting", f"ended prematurely on turn {turn}"
        run = wf_repo.get_run(CTX.ws, run_id=run_id)
        assert run["status"] == "waiting"
        assert run["atStepKey"] == "assistant"
        assert json.loads(run["ctx"]).get("endConversation") is None

    # the agent loop really did run every turn (proves the loop wasn't a no-op
    # that trivially "never fires" because nothing executed)
    assert llm.calls == 22  # 1 (start) + 10 (resumes) turns x 2 LLM calls each


def test_ctx_end_conversation_truthy_does_fire_the_end_transition(wf_repo):
    """Sanity companion to the test above: proves the guard mechanism itself is
    real (the demo's own toolset just never triggers it, per the test above) —
    explicitly setting `ctx.endConversation` via the one path that can
    (`submit_workflow_input`'s human/API input merge) does fire the transition to
    the terminal `ended` step."""
    llm = ScriptedTurnLLM()
    services = _make_services(wf_repo, llm=llm)
    services.publish_workflow_def(CTX, **TEST_DEF)
    services.materialize_def(CTX, key=KEY, version=VERSION)
    _seed_thread(
        wf_repo, channel_id="c-end", thread_id="t-end", user_id="u-end",
        msg_id="m-end", text="bye",
    )

    started = services.start_workflow_run(
        CTX, def_key=KEY, version=VERSION, trigger_msg_id="m-end",
        max_steps=SALESPERSON_MAX_STEPS,
    )
    run_id = started["runId"]

    out = services.submit_workflow_input(
        CTX, run_id=run_id, input={"endConversation": True},
    )

    assert out["status"] == "done"
    run = wf_repo.get_run(CTX.ws, run_id=run_id)
    assert run["status"] == "done"
    assert run["atStepKey"] is None
    trail = [sr["stepKey"] for sr in wf_repo.read_step_runs(CTX.ws, run_id=run_id)]
    assert trail[-1] == "ended"
