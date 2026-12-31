"""Which messages are a clear no to the shop's question for the order
(`docs/plans/cyber-storefront.md` §3.6 c)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from falkorchat.shop_refusals import is_clear_refusal

SCRIPTS = Path(__file__).resolve().parents[3] / "salesperson" / "scripts"

REFUSALS = {
    "en": [
        "No.", "no", "NO!", "Nope", "No, thanks.", "no thank you", "No, not yet.", "No not yet",
        "Not yet, please.", "Not now.", "No... not right now, sorry.", "Actually, no.",
        "Please don't.", "No, don't.", "Don\u2019t place the order.", "Don't order it yet.",
        "No, do not place this order", "I don't want it.", "No, I don't want to order yet.",
        "I'd rather not.", "No, wait.", "No, maybe later.", "Cancel it.", "No, cancel the order.",
        "**No**, thanks", "No, no, no!", "Of course not.",
    ],
    "pt-BR": [
        "Não.", "nao", "Não, obrigado.", "Não, obrigada!", "Não, ainda não.", "Ainda não",
        "Agora não.", "Não, agora não, por favor.", "Por enquanto não.", "Não quero.",
        "Não, não quero finalizar o pedido.", "Eu não quero este pedido.", "Não, espere.",
        "Não, mais tarde.", "Cancele o pedido.", "Não, cancela.", "Melhor não.", "Claro que não.",
    ],
    "es": [
        "No, gracias.", "No, todavía no.", "Aún no.", "Ahora no", "Por ahora no.", "No quiero.",
        "No lo confirmes.", "No, no confirmes el pedido.", "No hagas el pedido todavía.",
        "Ya no lo quiero.", "No, espera.", "No, más tarde.", "Cancélalo.", "Mejor no.",
        "No quiero hacer el pedido.", "Claro que no.",
    ],
}
#: A yes with a word of no in it …
AGREEMENTS = {
    "en": [
        "Yes.", "Yes, please do.", "No problem, go ahead.", "No problem.", "Not a problem!",
        "No, that's all, place the order.", "No, that's all.", "No, nothing else.", "Why not?",
        "Why not", "No doubt, place it.", "No, go ahead.", "No, please do.", "No need to wait.",
        "Can't wait!", "I can't say no.", "Don't wait, place it.", "No, don't wait.",
        "Don't cancel it.", "No, don't cancel the order.", "Do not cancel.", "Not yet? Do it now!",
        "No more questions, order it.", "No. Yes, do it.", "No changes.", "Now.", "No, order it.",
        "Yes, no need to ask.", "I don't want anything else.", "I don't want to wait.",
        "No, order now", "Nothing more, thanks.", "Know what? Do it.", "No \U0001f44d",
    ],
    "pt-BR": [
        "Sim.", "Sim, pode finalizar.", "Não, só isso, pode finalizar.", "Não, só isso.",
        "Não, pode finalizar.", "não pode finalizar", "Não, finalize o pedido.",
        "Não finalize o pedido", "Não, faça o pedido.", "Não, quero finalizar.", "Não, quero sim.",
        "Não cancele.", "Não, não cancele o pedido.", "Não cancela", "Não espere.",
        "Não, não espere.", "Por que não?", "Por que não", "Não, agora.", "Não agora",
        "Não tem problema, pode fazer.", "Não quero mais nada.", "Não quero mais, pode fechar.",
        "Não quero mais.", "Não vejo problema.", "Não, nada mais.", "Pois não.",
    ],
    "es": [
        "Sí.", "Sí, adelante.", "¿Por qué no? Adelante.", "¿Por qué no?", "Por qué no",
        "No hay problema, adelante.", "No, eso es todo.", "No, nada más, confirma.",
        "No, confirma el pedido.", "No, confirme el pedido.", "No confirme el pedido",
        "No, quiero confirmarlo.", "No lo canceles.", "No canceles el pedido.",
        "No, no lo canceles.", "No esperes.", "No espere", "No, ahora.", "No ahora",
        "Ya no quiero nada más, adelante.", "Ya no quiero nada más.", "Ya no quiero más.",
        "Ya no.", "Ya no tengo dudas.", "No quiero más.", "No tengo dudas, hazlo.", "Ya.",
        "Cómo no.", "¡Cómo no!",
    ],
}
#: … and what is no plain no: another wish beside it, a question, a request.
UNCLEAR = [
    "", "  ", "...", "?", "No?", "Not yet?", "¿No?", "Take one of them out.", "Tire um deles.",
    "Quita uno de ellos.", "No, take one of them out.", "No, send it to 5 Oak Road.",
    "No, add a mouse first.", "Maybe.", "Hm.", "Thanks.", "Please.", "Wait.", "Later.", "Sorry.",
    "Obrigado.", "Gracias, por favor.", "No, the other address.", "Not the mouse.",
    "I don't know.", "No sé.", "Não sei.", "No 5 Elm Street", "Can I return it?",
    "I want it sent to another address.", "Yes and no.", "Never mind.",
]


def _each(table):
    return [sentence for sentences in table.values() for sentence in sentences]


@pytest.mark.parametrize("message", _each(REFUSALS))
def test_a_clear_no(message):
    assert is_clear_refusal(message)


@pytest.mark.parametrize("message", _each(AGREEMENTS))
def test_an_agreement_with_a_no_in_it_is_none(message):
    assert not is_clear_refusal(message)


@pytest.mark.parametrize("message", UNCLEAR)
def test_what_is_not_clear_is_none(message):
    assert not is_clear_refusal(message)


@pytest.mark.parametrize("no", ["No", "Não", "No, not yet", "Not now", "Ainda não", "Todavía no"])
@pytest.mark.parametrize("yes", ["go ahead", "place it", "yes", "pode finalizar", "sim", "sí",
                                 "confirma", "that's all", "só isso", "eso es todo"])
@pytest.mark.parametrize("form", ["{no}, {yes}.", "{yes}, {no}.", "{no}. {yes}!", "{no} {yes}"])
def test_a_no_beside_a_yes_is_left_to_the_agent(form, no, yes):
    assert not is_clear_refusal(form.format(no=no, yes=yes))


def _texts(value):
    if isinstance(value, dict):
        value = list(value.values())
    if isinstance(value, list):
        return [text for part in value for text in _texts(part)]
    return [value] if isinstance(value, str) else []


@pytest.mark.parametrize(("name", "held"), [
    ("shop_agent_scripts.json", set()),
    ("shop_alone_trial.json", {
        "No, not yet.", "Não, ainda não.", "No, todavía no.",
        "Cancel my order.", "Cancele o meu pedido.", "Cancela mi pedido."}),
    ("shop_prompt_trials.json", set())])
def test_of_the_messages_of_the_measured_runs_only_these_are_held(name, held):
    """Every text of the file is tried, so that none is missed for the place it stands at."""
    texts = _texts(json.loads((SCRIPTS / name).read_text("utf-8")))
    assert len(texts) > 100
    assert {text for text in texts if is_clear_refusal(text)} == held


def test_a_long_message_is_read_quickly():
    """No message makes the pattern try again and again."""
    import time
    began = time.perf_counter()
    for part in ("no ", "no, ", "not yet ", "please ", "don't order it ", "não quero "):
        assert not is_clear_refusal(part * 5000 + "x")
    assert time.perf_counter() - began < 1
