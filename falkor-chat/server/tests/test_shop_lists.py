"""The lines of a list of the shop's products, `falkorchat/shop_selections.py`, and translated names
anywhere, through `ShopChecks` (`docs/plans/cyber-storefront.md` §3.6 d). Pure."""

from __future__ import annotations

import time

import pytest
from test_shop_shipping import CATALOG

from falkorchat.shop_checks import ShopChecks, TurnFacts

HEADERS = {
    "en": ["We sell electronics, among them:", "We have these products:", "Here are our products:",
           "Our shop has:", "These are the products under your budget:", "I found these options:"],
    "pt-BR": ["Vendemos eletrônicos, entre eles:", "Temos estes produtos:", "Encontrei:",
              "Estes são os produtos da loja:", "Na nossa loja você encontra:"],
    "es": ["¡Hola! Vendemos productos electrónicos, entre ellos:", "Tenemos estos productos:",
           "Estos son los productos de la tienda:", "En nuestra tienda encontrarás:",
           "Estos productos cuestan poco:"],
}
SPECS = {
    "en": ["Specifications:", "We found these features:",
           "The Smartwatch Series 5 has:", "Here are the details:",
           "We have the 27-inch 4K Monitor with these features:", "Follow these steps:"],
    "pt-BR": ["Especificações:", "Este produto tem estas características:",
           "Principais características:", "O Smartwatch Series 5 tem:",
              "Temos o 27-inch 4K Monitor, com:", "Siga estes passos:"],
    "es": ["Especificaciones:", "Este producto tiene estas características:",
           "Características principales:", "El Smartwatch Series 5 tiene:",
           "Tenemos el 27-inch 4K Monitor, con:", "Sigue estos pasos:"],
}


@pytest.fixture(scope="module")
def checks():
    return ShopChecks.from_catalog(CATALOG, free_shipping_from=150, shipping=15)


def faults(checks, text, language, **facts):
    return [f.check for s in checks.check_reply(text, TurnFacts(language, **facts))
            for f in s.faults]


WRONG = [
    ("es", "- Periféricos: ratones, teclados, webcams y alfombrillas para ratón"),      # recorded
    ("es", "- Audio: altavoces Bluetooth y auriculares con cancelación de ruido"),
    ("es", "- Relojes y pulseras: pulseras de actividad y smartwatches"),
    ("es", "- Accesorios: cargador inalámbrico, soporte para portátil y hub USB-C"),
    ("es", "- Almacenamiento: SSD portátil"),
    ("es", "- Cámaras: cámara de acción 4K"),
    ("es", "- Hogar inteligente y monitores (monitor 4K de 27 pulgadas)"),
    ("es", "- **Audio:** altavoz bluetooth, auriculares"),
    ("es", "- Audio – un altavoz pequeño"),
    ("es", "- monitor 4K de 27 pulgadas"), ("es", "- Un ratón inalámbrico: $29.99"),
    ("es", "- Cámaras: Action Camera 4K y webcam"), ("es", "- teclados"),
    ("es", "- Teclado mecánico"),
    ("en", "- Cameras: 4K action camera"), ("en", "- Accessories: laptop stand and USB-C hub"),
    ("en", "- a wireless mouse ($29.99)"), ("en", "- mice, keyboards and webcams"),
    ("en", "- Audio (headphones, speakers)"), ("en", "- Smart Home Hub, webcam and mouse"),
    ("en", "- Peripherals: Wireless Mouse Pro, keyboard, webcam"),
    ("pt-BR", "- Câmeras: câmera de ação 4K"), ("pt-BR", "- Acessórios: carregador sem fio"),
    ("pt-BR", "- Periféricos: mouse, teclado e webcam"), ("pt-BR", "- um mouse sem fio"),
    ("pt-BR", "- Áudio: caixa de som Bluetooth e fones de ouvido"),
    ("pt-BR", "- suporte de alumínio para notebook"),
]
RIGHT = [
    ("es", "- Wireless Mouse Pro"), ("es", "- Wireless Mouse Pro: $29.99"),
    ("es", "- Cámaras: Action Camera 4K"), ("es", "- **Pantallas:** 27-inch 4K Monitor."),
    ("es", "- **Cámaras:** Action Camera 4K y Webcam HD 1080p (esta última está en la categoría "
           "de periféricos)."),
    ("es", "- Action Camera 4K (Cámaras): $179.99"), ("es", "- 27-inch 4K Monitor (Pantallas)"),
    ("es", "- Wireless Mouse Pro: ratón inalámbrico con 3 botones"),
    ("es", "- Wireless Mouse Pro, un ratón inalámbrico"),
    ("es", "- Wireless Mouse Pro (ratón inalámbrico), $29.99"),
    ("es", "- Bluetooth Speaker Mini – altavoz pequeño, con batería"),
    ("es", "- Cámaras"), ("es", "- Pantallas"), ("es", "- Relojes y pulseras (2)"),
    ("es", "- relojes"), ("es", "- Hogar inteligente y monitores"),
    ("es", "- Smart Home (hogar inteligente)"), ("es", "- Wearables (dispositivos portátiles)"),
    ("es", "- Audio (2 productos)"), ("es", "- Teclados: Mechanical Keyboard K200, $89.99"),
    ("es", "- Accesorios: USB-C Hub 7-in-1, Laptop Stand Aluminum y Wireless Charging Pad"),
    ("en", "- Cameras"), ("en", "- Displays (1)"), ("en", "- Action Camera 4K (Cameras)"),
    ("en", "- Mice: Wireless Mouse Pro"), ("en", "- Wireless Mouse Pro – a mouse with 3 buttons"),
    ("en", "- Smart Home Hub, a hub for Zigbee devices"), ("en", "- Audio: 2 products"),
    ("en", "- Smart home"), ("en", "- Free shipping from $150"),
    ("pt-BR", "- Câmeras (1 produto)"), ("pt-BR", "- Monitores e telas (1 produto)"),
    ("pt-BR", "- Câmeras: Action Camera 4K"), ("pt-BR", "- Relógios e pulseiras"),
    ("pt-BR", "- Webcam HD 1080p: webcam para videochamadas"),
]


@pytest.mark.parametrize("language, line", WRONG)
def test_a_product_in_other_words_in_a_list_of_the_shops_products(checks, language, line):
    for header in HEADERS[language]:
        for selection in (True, False):
            text = f"{header}\n- Portable SSD 1TB\n{line}\nAnything else?"
            assert "name" in faults(checks, text, language, selection=selection), header


@pytest.mark.parametrize("language, line", RIGHT)
def test_exact_names_sections_and_facts_in_such_a_list(checks, language, line):
    prices = [{"name": n, "price": p} for n, p in (("Wireless Mouse Pro", 29.99),
              ("Action Camera 4K", 179.99), ("Mechanical Keyboard K200", 89.99))]
    for header in HEADERS[language]:
        text = f"{header}\n\n- Portable SSD 1TB\n{line}"
        assert faults(checks, text, language, prices=prices) == [], header


@pytest.mark.parametrize("language, line", [
    ("es", "- pantalla AMOLED de 1.1 pulgadas"), ("es", "- soporte ajustable y base estable"),
    ("es", "- cargador incluido"), ("en", "- a stand and a hub for cables"),
    ("en", "- charger included"), ("en", "- screens up to 4K"),
    ("pt-BR", "- adaptador incluído"), ("pt-BR", "- tela de 27 polegadas, suporte ajustável")])
def test_lists_of_specifications_and_steps(checks, language, line):
    for header in SPECS[language]:
        text = f"{header}\n- 8 h de bateria\n{line}"
        assert [f for s in checks.check_reply(text, TurnFacts(language)) for f in s.faults
                if "exact names" in f.message] == [], header


@pytest.mark.parametrize("language, header, line", [
    ("en", "Welcome! We sell electronics in these categories:", "- Keyboards"),
    ("en", "We have these sections:", "- mice and keyboards"),
    ("pt-BR", "Temos produtos nestas categorias:", "- teclados"),
    ("es", "Tenemos estas secciones:", "- Teclados y ratones")])
def test_sections_of_the_shop_in_other_words(checks, language, header, line):
    assert faults(checks, f"{header}\n{line}", language) == []


def test_the_list_ends_with_the_next_sentence(checks):
    text = "We have:\n- Portable SSD 1TB\nWhat are you after?\n- a mouse\n- a keyboard"
    assert faults(checks, text, "en") == []


def test_the_message(checks):
    text = "Tenemos:\n- Cámaras: cámara de acción 4K"
    (fault,) = (f for s in checks.check_reply(text, TurnFacts("es")) for f in s.faults)
    assert fault.found == "cámara de acción 4K"
    assert "exact names" in fault.message


# A whole product name in the visitor's language, anywhere in a sentence.
TRANSLATED = {
    "Wireless Mouse Pro": [("es", "ratón inalámbrico pro"), ("pt-BR", "mouse sem fio pro"),
                           ("es", "Ratón Inalámbrico Pro"), ("pt-BR", "Mouse Sem Fio Pro"),
                           ("en", "pro wireless mouse")],
    "Mechanical Keyboard K200": [("es", "teclado mecánico K200"),
                                 ("pt-BR", "teclado mecânico k200"),
                                 ("en", "K200 mechanical keyboard")],
    "Gaming Mouse Pad XL": [("es", "alfombrilla gaming XL"), ("pt-BR", "mousepad gamer XL"),
                            ("en", "XL gaming mousepad")],
    "Webcam HD 1080p": [("es", "cámara web HD de 1080p"), ("pt-BR", "webcam hd de 1080p"),
                        ("en", "1080p HD webcam")],
    "USB-C Hub 7-in-1": [("es", "hub USB-C 7 en 1"), ("pt-BR", "hub usb-c 7 em 1"),
                         ("en", "7-in-1 USB-C hub")],
    "Laptop Stand Aluminum": [("es", "soporte de aluminio para portátil"),
                              ("es", "soporte para laptop de aluminio"),
                              ("pt-BR", "suporte de alumínio para notebook"),
                              ("en", "aluminum laptop stand")],
    "Noise Cancelling Headphones X3": [("es", "auriculares con cancelación de ruido X3"),
                                       ("pt-BR", "fones com cancelamento de ruído x3"),
                                       ("en", "X3 noise-cancelling headphones")],
    "Bluetooth Speaker Mini": [("es", "mini altavoz bluetooth"), ("es", "altavoz Bluetooth mini"),
                               ("pt-BR", "mini caixa de som bluetooth"),
                               ("en", "mini Bluetooth speaker")],
    "Portable SSD 1TB": [("es", "SSD portátil de 1 TB"), ("pt-BR", "ssd portátil de 1TB"),
                         ("en", "1TB portable SSD")],
    "Smartwatch Series 5": [("es", "reloj inteligente serie 5"), ("pt-BR", "smartwatch série 5"),
                            ("en", "series 5 watch")],
    "Action Camera 4K": [("es", "cámara de acción 4K"), ("pt-BR", "câmera de ação 4k"),
                         ("en", "4K action camera")],
}
FRAMES = {"en": ["The {} is a good choice.", "I added the {} to your cart."],
          "pt-BR": ["O produto {} é uma boa escolha.", "Quer que eu coloque {} no carrinho?"],
          "es": ["El producto {} es una buena opción.", "Agregué {} a tu carrito."]}


@pytest.mark.parametrize("language, words", [
    pair for pairs in TRANSLATED.values() for pair in pairs])
def test_a_translated_whole_name(checks, language, words):
    for frame in FRAMES[language]:
        for visitor in ("", words):
            assert faults(checks, frame.format(words), language, visitor_message=visitor) == [
                "name"], frame


def test_a_translated_name_in_the_words_of_its_page(checks):
    text = "Es una cámara de acción 4K."
    assert faults(checks, text, "es", product_texts=["Cámara de acción 4K compacta."]) == []


@pytest.mark.parametrize("language, words", [
    ("en", "wireless mouse"), ("en", "laptop stand"), ("en", "action camera"),
    ("en", "bluetooth speaker"), ("en", "portable SSD"), ("en", "smart home hub"),
    ("en", "small mouse, and pro help if you need it"), ("en", "27-inch 4K monitor"),
    ("pt-BR", "mouse sem fio"), ("pt-BR", "suporte para notebook"), ("pt-BR", "caixa bluetooth"),
    ("pt-BR", "câmera de ação"), ("pt-BR", "central de casa inteligente"),
    ("pt-BR", "monitor 4K de 27 polegadas"),
    ("es", "ratón inalámbrico"), ("es", "soporte para portátil"), ("es", "altavoz bluetooth"),
    ("es", "SSD portátil"), ("es", "base de carga inalámbrica"), ("es", "cámara de acción"),
    ("es", "monitor 4K de 27 pulgadas"), ("es", "pulsera de actividad"),
    ("es", "disco con 1 TB de espacio, portátil"),
])
def test_everyday_words_stay_right(checks, language, words):
    for frame in FRAMES[language]:
        assert "name" not in faults(checks, frame.format(words), language), frame


@pytest.mark.parametrize("text", [
    "We have:\n- " + "mouse, " * 160, "We have:\n- " + "Wireless Mouse Pro, " * 58,
    "We have:\n" + "- mouse and keyboard\n" * 100, "mini bluetooth " * 75, "- " + "a" * 1190,
    "- " + "1" * 1190, "ssd de 1 tb " * 95], ids=lambda t: t[:16])
def test_no_reply_takes_long(checks, text):
    begin = time.process_time()
    checks.check_reply(text, TurnFacts("es"))
    assert time.process_time() - begin < 1.5
