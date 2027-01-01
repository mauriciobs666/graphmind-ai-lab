"""Which messages are a clear no to the shop's question for the order, and which a clear yes to its
question whether to add something (`docs/plans/cyber-storefront.md` §3.6 b and c)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from falkorchat.shop_refusals import (
    is_clear_refusal,
    is_clear_yes,
    leaves_all_in,
    wants_more,
    wants_something_out,
)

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


YESES = [
    *json.loads((SCRIPTS / "shop_agent_scripts.json").read_text("utf-8"))["extraMessage"].values(),
    "Yes", "yes!", "Yes please", "Yes, please do.", "Yeah, sure.", "Sure, thanks!", "OK",
    "Okay.", "**Yes**",
    "Yes, add it.", "Yes add it please", "Yes, add them", "Please add it to my cart.",
    "Go ahead.", "Yes, go ahead!",
    "Of course.", "Exactly.", "Yes, that's right.", "Oh yes, do it",
    "Sim", "sim!", "Sim, por favor.", "Sim, pode adicionar.", "Pode adicionar, obrigada.",
    "Claro!", "Claro que sim.",
    "Isso mesmo.", "Sim, isso.", "Com certeza", "Sim, adicione.", "Adiciona, por favor",
    "Sim, quero.", "Pode sim.",
    "Sí", "si", "¡Sí!", "Sí, por favor.", "Claro que sí.", "Por supuesto.", "Dale.",
    "Sí, agrégalo.",
    "Agrégalos, gracias", "Exacto.", "De acuerdo", "Sí, lo quiero.", "Sí, añádelo a mi carrito.",
    "Hazlo.",
]
NO_CLEAR_YES = [
    "That's it.", "Yes, both", "both",
    "", "...", "Please.", "Thanks!", "No", "No, yes", "Yes?", "Yes, but 2.", "Yes, 2 please",
    "Yes, but the black one.",
    "Yes, and the hub too.", "Yes, is it wireless?", "Yes, what does it cost?",
    "Yes, to both, and a pad",
    "Yes, place the order.", "Yes, that is my address.", "Yes and no", "Not yet, yes",
    "Yesterday", "I said yes",
    "Hmm, ok, maybe", "Great, what else do you have?", "Add 2", "Add the mouse", "Yes, not now",
    "Wait, yes",
    "Sim, mas só um.", "Sim, dois.", "Sim, mas o preto", "Não, sim", "Sim, pode finalizar.",
    "Isso não.", "Se quiser",
    "Sí, pero dos.", "Sí, y el teclado.", "Si es barato", "Sí, ¿cuánto cuesta?", "Claro que no.",
    "Dale, haz el pedido",
    "yes " * 60,
]


@pytest.mark.parametrize("message", YESES)
def test_a_clear_yes(message):
    assert is_clear_yes(message)
    assert not is_clear_refusal(message)


@pytest.mark.parametrize("message", NO_CLEAR_YES)
def test_what_is_more_or_less_than_a_yes_is_none(message):
    assert not is_clear_yes(message)


@pytest.mark.parametrize("language", REFUSALS)
def test_no_refusal_is_a_yes(language):
    assert not any(map(is_clear_yes, REFUSALS[language]))


@pytest.mark.parametrize("message", [
    "Take one of them out.", "Remove one, please", "take the cheap one off", "Delete that",
    "I don't want one of them any more", "Actually, remove it", "Tire um deles.", "Pode tirar um?",
    "Remova o mais caro", "N\u00e3o quero mais um deles", "Quita uno de ellos.", "Qu\u00edtalo",
    "Saca el m\u00e1s caro", "Ya no quiero uno", "Elimina ese",
    "Leave the mouse, remove the other"])
def test_a_wish_to_take_something_out(message):
    assert wants_something_out(message)


OBJECTS = {
    "en": ["it", "one", "one of them", "the mouse", "one of the smart home hubs",
           "the 27-inch 4K monitor", "the cheaper one of the two"],
    "pt-BR": ["um", "um deles", "o mouse", "o hub de 7 portas", "esse"],
    "es": ["uno", "uno de ellos", "el mouse", "el hub de 7 puertos", "ese"]}
WISHES = {
    "en": ["Remove {}", "Please delete {}.", "Can you take {} out?", "take {} off", "Take {} away",
           "Drop {}", "I don't want {}", "I do not need {} any more", "I no longer want {}"],
    "pt-BR": ["Tire {}", "Tira {} pra mim", "Pode tirar {}?", "Remova {}",
              "Voc\u00ea pode me tirar {}?", "Retire {}", "Exclua {}", "N\u00e3o quero {}",
              "N\u00e3o quero mais {}", "N\u00e3o preciso de {}"],
    "es": ["Ya no quiero {}", "No quiero {}", "No necesito {}", "Quiero quitar {}",
           *(f"{stem}{ending} {{}}" for stem in ("Quita", "Saca", "Borra", "Elimina", "Retira")
             for ending in ("", "me", "r", "rme", "nos"))]}


@pytest.mark.parametrize("language", WISHES)
def test_each_way_to_say_it_with_each_object(language):
    missed = [text for wish in WISHES[language] for thing in OBJECTS[language]
              if not wants_something_out(text := wish.format(thing))]
    assert missed == []


@pytest.mark.parametrize("stem", ["quita", "saca", "borra", "elimina", "retira"])
def test_each_ending_of_the_spanish_verbs(stem):
    endings = [f"{r}{me}{lo}" for r in ("", "r") for me in ("", "me", "te", "nos")
               for lo in ("lo", "la", "los", "las")]
    assert [e for e in endings if not wants_something_out(f"\u00bfPuedes {stem}{e}?")] == []


@pytest.mark.parametrize("message", ["I want one less.", "Quero um a menos", "Quiero uno menos"])
def test_one_less(message):
    assert wants_something_out(message)


@pytest.mark.parametrize("message", [
    "Add one more", "I want another", "Mais um, por favor", "Adicione um deles", "Coloca mais um",
    "Agrega uno", "Quiero uno m\u00e1s", "Ponme otro m\u00e1s", "2 more"])
def test_a_wish_for_more(message):
    assert wants_more(message)


@pytest.mark.parametrize("message", [
    "Take one of them out.", "Me sobra uno", "I need only one", "Um deles sobrou",
    "o mais caro", ""])
def test_no_wish_for_more(message):
    assert not wants_more(message)


@pytest.mark.parametrize("message", [
    "Add one of them.", "Which one is better?", "Don't remove anything", "I want to check out",
    "N\u00e3o tire nada", "No quites nada", "I take both", "Yes, please do.", "Quiero uno",
    "Take a look at my cart", "What is the retail price?", "",
    "Me tira uma d\u00favida: esse mouse \u00e9 sem fio?", "Tira uma d\u00favida",
    "S\u00e1came de una duda",
    "D\u00e1 para tirar fotos com ela?", "I'll take the mouse, then check out", "It is quite good",
    "Take the mouse to check out", "I don't want to order yet", "N\u00e3o quero finalizar",
    "No me quites nada", "I don't want the order yet"])
def test_no_wish_to_take_something_out(message):
    assert not wants_something_out(message)


@pytest.mark.parametrize("message", [
    "Yes, please do.", "Sim, pode finalizar.",
    "S\u00ed, adelante.", "All right, place it", "Tudo bem",
    "Tudo certo, pode finalizar", "Todo bien, adelante", "the first one", "Leave one out",
    "Keep everything except the pad", "Keep only the mouse", "Deixe s\u00f3 um", "Deja solo uno",
    "Deixa tudo, menos o mousepad", "Remove all", "Place the order", "yes", "both", "",
    "Keep the mouse", "Forget the pad", "Leave the cheap ones", "Deja el pad", "deixa o mouse",
    "All of them", "Todos", "tudo", "Yes, all", "Show me everything in \"Accessories\".",
    "Mostre tudo em \"Acess\u00f3rios\".", "Mu\u00e9strame todo en \"Accesorios\".",
    "Is that all I ordered?", "Deixa eu ver o carrinho", "D\u00e9jame ver el carrito",
    "no confirme", "What is the order total of all?"])
def test_a_message_that_does_not_leave_all_in(message):
    """The question then stays open: a yes to the order does not answer it."""
    assert not leaves_all_in(message)


@pytest.mark.parametrize("message", [
    "I leave it, just order", "Keep them all", "Don't remove anything", "Never mind", "Deixe tudo",
    "N\u00e3o tire nada", "Mant\u00e9m como est\u00e1", "D\u00e9jalo como est\u00e1",
    "No quites nada", "Todos, finaliza", "Order it as it is",
    "Neither, order it", "None of them", "Nenhum, pode finalizar", "Ninguno, confirma",
    "No, order it", "N\u00e3o, pode finalizar", "No, confirma el pedido", "Order everything",
    "Keep the two", "Leave the cart as it is", "Keep the order as is", "Deixa o carrinho assim",
    "Never mind, show me the cart", "Yes, keep all of them"])
def test_a_message_that_leaves_all_in(message):
    assert leaves_all_in(message)
