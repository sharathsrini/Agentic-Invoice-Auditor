"""Made-up companies, goods and words. Data only, no logic.

Every company, street and town here was invented for this benchmark. If one
matches a real name, that is chance. All e-mail addresses end in ``.example``
and all bank codes are zeros, so no account number can belong to anyone.
"""

LANGUAGES = ("en", "de", "es", "fr")

# ---------------------------------------------------------------- companies
# (stem, legal form, street, town)
VENDORS = {
    "en": [
        ("Brindlemoor Supply", "Ltd", "4 Lantern Row", "Port Carrow"),
        ("Quillhaven Tools", "Ltd", "18 Mossgate", "Eastmarrow"),
        ("Pennydrake Fittings", "Ltd", "7 Cooper's Bend", "Hallowmere"),
        ("Thistlewick Packaging", "Ltd", "31 Weir Lane", "Port Carrow"),
        ("Orrinshaw Safety", "Ltd", "2 Foundry Yard", "Kelderby Cross"),
        ("Caskerby Office Goods", "Ltd", "55 Tallow Street", "Eastmarrow"),
    ],
    "de": [
        ("Varnholt Technik", "GmbH", "Lampenweg 12", "Nebelau"),
        ("Drösewitz Werkzeuge", "GmbH", "Am Kupferhof 3", "Hinterfelden"),
        ("Kellmoor Verpackung", "GmbH", "Ziegelgasse 28", "Nebelau"),
        ("Brünnhagen Bedarf", "GmbH", "Alte Schleuse 9", "Grauwerder"),
        ("Osterquell Handel", "GmbH", "Müllerstieg 41", "Hinterfelden"),
        ("Tannquell Arbeitsschutz", "GmbH", "Nordrampe 6", "Grauwerder"),
    ],
    "es": [
        ("Valdorén Suministros", "S.L.", "Calle del Farol 14", "Villasombra"),
        ("Cerrubia Herramientas", "S.L.", "Avenida del Molino 5", "Puerto Lirio"),
        ("Quintalba Embalajes", "S.L.", "Calle de la Noria 33", "Villasombra"),
        ("Marjolera Oficina", "S.L.", "Paseo del Cobre 8", "Altomira del Valle"),
        ("Peñalisa Industrial", "S.L.", "Calle Tejedores 21", "Puerto Lirio"),
        ("Rocaluenga Seguridad", "S.L.", "Plaza del Pozo 2", "Altomira del Valle"),
    ],
    "fr": [
        ("Belquierre Fournitures", "SARL", "12 rue du Lavoir", "Montclairval"),
        ("Vauxmire Outillage", "SARL", "3 quai des Tanneurs", "Saint-Orvin"),
        ("Châtelorne Emballages", "SARL", "27 rue de la Halle", "Montclairval"),
        ("Dormessac Bureau", "SARL", "9 allée des Tilleuls", "Port-Ferrand"),
        ("Fontbrelle Industrie", "SARL", "40 rue du Moulin", "Saint-Orvin"),
        ("Grivonne Protection", "SARL", "6 place du Marché", "Port-Ferrand"),
    ],
}

# Companies that are on nobody's vendor list.
STRANGERS = {
    "en": [("Fernhollow Trading", "Ltd"), ("Mirkwater Stores", "Ltd"), ("Stagbourne Direct", "Ltd")],
    "de": [("Hohenbruck Versand", "GmbH"), ("Seltersfeld Service", "GmbH"), ("Wackernau Kontor", "GmbH")],
    "es": [("Almenduro Directo", "S.L."), ("Torrevidal Comercial", "S.L."), ("Lunarejo Servicios", "S.L.")],
    "fr": [("Boisverne Négoce", "SARL"), ("Tournelac Direct", "SARL"), ("Clairpont Services", "SARL")],
}

# The same legal form, written out or punctuated another way.
LEGAL_FORM_VARIANT = {"Ltd": "Limited", "GmbH": "Gesellschaft mbH", "S.L.": "Sociedad Limitada", "SARL": "S.A.R.L."}

COUNTRY = {"en": "GB", "de": "DE", "es": "ES", "fr": "FR"}

BUYER = {
    "en": ("Larkmere Works Ltd", "1 Kiln Road", "Port Carrow"),
    "de": ("Larkmere Werke GmbH", "Kilnstraße 1", "Nebelau"),
    "es": ("Larkmere Talleres S.L.", "Calle del Horno 1", "Villasombra"),
    "fr": ("Larkmere Ateliers SARL", "1 rue du Four", "Montclairval"),
}

# ------------------------------------------------------------------- goods
# code: (pack size, low price, high price in cents, {language: (name, same thing
# in other words, a different product that is easy to mix up)})
PRODUCTS = {
    "SKU-101": (100, 900, 2400, {
        "en": ("Hex bolts M8 x 40, steel", "Steel hexagon bolts M8 x 40", "Hex bolts M6 x 40, steel"),
        "de": ("Sechskantschrauben M8 x 40, Stahl", "Stahlschrauben Sechskant M8 x 40", "Sechskantschrauben M6 x 40, Stahl"),
        "es": ("Tornillos hexagonales M8 x 40, acero", "Tornillos de acero hexagonales M8 x 40", "Tornillos hexagonales M6 x 40, acero"),
        "fr": ("Vis hexagonales M8 x 40, acier", "Vis en acier hexagonales M8 x 40", "Vis hexagonales M6 x 40, acier")}),
    "SKU-102": (12, 1800, 4200, {
        "en": ("Work gloves, leather, size 10", "Leather work gloves, size 10", "Work gloves, cotton, size 10"),
        "de": ("Arbeitshandschuhe Leder, Größe 10", "Lederhandschuhe Arbeit, Größe 10", "Arbeitshandschuhe Baumwolle, Größe 10"),
        "es": ("Guantes de trabajo de cuero, talla 10", "Guantes de cuero para trabajo, talla 10", "Guantes de trabajo de algodón, talla 10"),
        "fr": ("Gants de travail en cuir, taille 10", "Gants en cuir pour travail, taille 10", "Gants de travail en coton, taille 10")}),
    "SKU-103": (10, 5200, 9800, {
        "en": ("Safety helmets, white", "White safety helmets", "Bicycle helmets, white"),
        "de": ("Schutzhelme, weiß", "Weiße Schutzhelme", "Fahrradhelme, weiß"),
        "es": ("Cascos de seguridad, blancos", "Cascos blancos de seguridad", "Cascos de bicicleta, blancos"),
        "fr": ("Casques de chantier, blancs", "Casques blancs de chantier", "Casques de vélo, blancs")}),
    "SKU-104": (6, 1400, 3300, {
        "en": ("Packing tape, brown, 50 mm", "Brown packing tape, 50 mm", "Insulating tape, brown, 50 mm"),
        "de": ("Packband, braun, 50 mm", "Braunes Packband, 50 mm", "Isolierband, braun, 50 mm"),
        "es": ("Cinta de embalar, marrón, 50 mm", "Cinta marrón de embalar, 50 mm", "Cinta aislante, marrón, 50 mm"),
        "fr": ("Ruban d'emballage, brun, 50 mm", "Ruban brun d'emballage, 50 mm", "Ruban isolant, brun, 50 mm")}),
    "SKU-105": (25, 2100, 4800, {
        "en": ("Shipping boxes, 40 x 30 x 20 cm", "Cardboard boxes for shipping, 40 x 30 x 20 cm", "Shipping boxes, 20 x 15 x 10 cm"),
        "de": ("Versandkartons, 40 x 30 x 20 cm", "Kartons für Versand, 40 x 30 x 20 cm", "Versandkartons, 20 x 15 x 10 cm"),
        "es": ("Cajas de envío, 40 x 30 x 20 cm", "Cajas para envíos, 40 x 30 x 20 cm", "Cajas de envío, 20 x 15 x 10 cm"),
        "fr": ("Cartons d'expédition, 40 x 30 x 20 cm", "Cartons pour expédition, 40 x 30 x 20 cm", "Cartons d'expédition, 20 x 15 x 10 cm")}),
    "SKU-106": (5, 1500, 3600, {
        "en": ("Copy paper A4, 80 g, white", "White A4 copy paper, 80 g", "Copy paper A3, 80 g, white"),
        "de": ("Kopierpapier A4, 80 g, weiß", "Weißes Kopierpapier A4, 80 g", "Kopierpapier A3, 80 g, weiß"),
        "es": ("Papel de copia A4, 80 g, blanco", "Papel blanco de copia A4, 80 g", "Papel de copia A3, 80 g, blanco"),
        "fr": ("Papier copie A4, 80 g, blanc", "Papier blanc pour copie A4, 80 g", "Papier copie A3, 80 g, blanc")}),
    "SKU-107": (20, 2600, 5600, {
        "en": ("Dust masks FFP2", "FFP2 dust masks", "Dust masks FFP1"),
        "de": ("Staubmasken FFP2", "FFP2-Staubmasken", "Staubmasken FFP1"),
        "es": ("Mascarillas antipolvo FFP2", "Mascarillas FFP2 antipolvo", "Mascarillas antipolvo FFP1"),
        "fr": ("Masques antipoussière FFP2", "Masques FFP2 antipoussière", "Masques antipoussière FFP1")}),
    "SKU-108": (12, 2200, 5400, {
        "en": ("LED bulbs E27, 9 W, warm white", "Warm white LED bulbs E27, 9 W", "LED bulbs E14, 9 W, warm white"),
        "de": ("LED-Lampen E27, 9 W, warmweiß", "Warmweiße LED-Lampen E27, 9 W", "LED-Lampen E14, 9 W, warmweiß"),
        "es": ("Bombillas LED E27, 9 W, luz cálida", "Bombillas de luz cálida LED E27, 9 W", "Bombillas LED E14, 9 W, luz cálida"),
        "fr": ("Ampoules LED E27, 9 W, blanc chaud", "Ampoules blanc chaud LED E27, 9 W", "Ampoules LED E14, 9 W, blanc chaud")}),
    "SKU-201": (1, 2400, 6800, {
        "en": ("Claw hammer, 500 g", "Hammer with claw, 500 g", "Rubber mallet, 500 g"),
        "de": ("Klauenhammer, 500 g", "Hammer mit Klaue, 500 g", "Gummihammer, 500 g"),
        "es": ("Martillo de uña, 500 g", "Martillo con uña, 500 g", "Mazo de goma, 500 g"),
        "fr": ("Marteau arrache-clou, 500 g", "Marteau avec arrache-clou, 500 g", "Maillet en caoutchouc, 500 g")}),
    "SKU-202": (1, 4500, 12500, {
        "en": ("Step ladder, 5 steps", "Ladder with 5 steps", "Step ladder, 3 steps"),
        "de": ("Stehleiter, 5 Stufen", "Leiter mit 5 Stufen", "Stehleiter, 3 Stufen"),
        "es": ("Escalera de tijera, 5 peldaños", "Escalera de 5 peldaños", "Escalera de tijera, 3 peldaños"),
        "fr": ("Escabeau, 5 marches", "Escabeau à 5 marches", "Escabeau, 3 marches")}),
    "SKU-203": (1, 6200, 14800, {
        "en": ("Desk lamp, black", "Black desk lamp", "Floor lamp, black"),
        "de": ("Schreibtischlampe, schwarz", "Schwarze Schreibtischlampe", "Stehlampe, schwarz"),
        "es": ("Lámpara de escritorio, negra", "Lámpara negra de escritorio", "Lámpara de pie, negra"),
        "fr": ("Lampe de bureau, noire", "Lampe noire de bureau", "Lampadaire, noir")}),
    "SKU-204": (1, 800, 2600, {
        "en": ("Tape measure, 5 m", "Measuring tape, 5 m", "Tape measure, 3 m"),
        "de": ("Rollbandmaß, 5 m", "Bandmaß zum Rollen, 5 m", "Rollbandmaß, 3 m"),
        "es": ("Cinta métrica, 5 m", "Cinta de medir, 5 m", "Cinta métrica, 3 m"),
        "fr": ("Mètre ruban, 5 m", "Ruban à mesurer, 5 m", "Mètre ruban, 3 m")}),
    "SKU-205": (1, 9800, 24500, {
        "en": ("Hand truck, 200 kg", "Sack truck, 200 kg", "Hand truck, 100 kg"),
        "de": ("Sackkarre, 200 kg", "Stapelkarre, 200 kg", "Sackkarre, 100 kg"),
        "es": ("Carretilla de mano, 200 kg", "Carretilla manual, 200 kg", "Carretilla de mano, 100 kg"),
        "fr": ("Diable de manutention, 200 kg", "Diable manuel, 200 kg", "Diable de manutention, 100 kg")}),
    "SKU-206": (1, 1900, 5200, {
        "en": ("Extension lead, 10 m", "Extension cable, 10 m", "Extension lead, 3 m"),
        "de": ("Verlängerungskabel, 10 m", "Stromverlängerung, 10 m", "Verlängerungskabel, 3 m"),
        "es": ("Alargador eléctrico, 10 m", "Cable alargador, 10 m", "Alargador eléctrico, 3 m"),
        "fr": ("Rallonge électrique, 10 m", "Câble de rallonge, 10 m", "Rallonge électrique, 3 m")}),
    "SKU-207": (1, 3100, 7900, {
        "en": ("First-aid kit, 20 people", "First-aid box for 20 people", "First-aid kit, 5 people"),
        "de": ("Verbandkasten, 20 Personen", "Erste-Hilfe-Kasten, 20 Personen", "Verbandkasten, 5 Personen"),
        "es": ("Botiquín, 20 personas", "Botiquín para 20 personas", "Botiquín, 5 personas"),
        "fr": ("Trousse de secours, 20 personnes", "Trousse de premiers secours, 20 personnes", "Trousse de secours, 5 personnes")}),
    "SKU-208": (1, 5400, 13900, {
        "en": ("Fire extinguisher, 6 kg", "6 kg fire extinguisher", "Fire extinguisher, 2 kg"),
        "de": ("Feuerlöscher, 6 kg", "Löschgerät für Feuer, 6 kg", "Feuerlöscher, 2 kg"),
        "es": ("Extintor, 6 kg", "Extintor de incendios, 6 kg", "Extintor, 2 kg"),
        "fr": ("Extincteur, 6 kg", "Extincteur d'incendie, 6 kg", "Extincteur, 2 kg")}),
}

# ------------------------------------------------------------------- words
PIECE = {"en": "piece", "de": "Stück", "es": "pieza", "fr": "pièce"}
BOX_OF = {"en": "box of {n}", "de": "Karton à {n}", "es": "caja de {n}", "fr": "carton de {n}"}

MONTHS = {
    "en": "January February March April May June July August September October November December".split(),
    "de": "Januar Februar März April Mai Juni Juli August September Oktober November Dezember".split(),
    "es": "enero febrero marzo abril mayo junio julio agosto septiembre octubre noviembre diciembre".split(),
    "fr": "janvier février mars avril mai juin juillet août septembre octobre novembre décembre".split(),
}

TAX_RATE = {"en": 20, "de": 19, "es": 21, "fr": 20}
OTHER_TAX_RATES = {"en": (5, 25), "de": (7, 25), "es": (10, 27), "fr": (10, 25)}
SYMBOL = {"EUR": "€", "GBP": "£", "USD": "$"}

# Three wordings per language, one for each page layout.
LABELS = {
    "en": {
        "invoice": "INVOICE", "order": "PURCHASE ORDER", "delivery": "DELIVERY NOTE",
        "number": ("Invoice number", "Invoice no.", "Our reference"),
        "date": ("Invoice date", "Date", "Issued on"),
        "po": ("Purchase order", "PO number", "Your order"),
        "currency": ("Currency", "Currency", "All amounts in"),
        "head": {"code": "Item", "description": "Description", "qty": "Qty", "unit": "Unit", "price": "Unit price", "total": "Amount"},
        "net": ("Net amount", "Subtotal", "Sum before tax"),
        "tax": ("VAT", "VAT", "Tax"),
        "total": ("Total due", "Total", "Amount payable"),
        "iban": ("IBAN", "Bank account (IBAN)", "Pay to IBAN"),
        "to": "Bill to", "order_date": "Order date", "order_no": "Order number", "supplier": "Supplier",
        "note_no": "Delivery note no.", "note_date": "Delivered on", "received": "Delivered",
        "fiction": "Made-up document for testing. Not a real invoice.",
    },
    "de": {
        "invoice": "RECHNUNG", "order": "BESTELLUNG", "delivery": "LIEFERSCHEIN",
        "number": ("Rechnungsnummer", "Rechnung Nr.", "Belegnummer"),
        "date": ("Rechnungsdatum", "Datum", "Ausgestellt am"),
        "po": ("Bestellnummer", "Bestellung Nr.", "Ihre Bestellung"),
        "currency": ("Währung", "Währung", "Alle Beträge in"),
        "head": {"code": "Artikel", "description": "Beschreibung", "qty": "Menge", "unit": "Einheit", "price": "Einzelpreis", "total": "Betrag"},
        "net": ("Nettobetrag", "Zwischensumme", "Summe ohne Steuer"),
        "tax": ("MwSt.", "USt.", "Steuer"),
        "total": ("Gesamtbetrag", "Rechnungsbetrag", "Zu zahlen"),
        "iban": ("IBAN", "Bankverbindung (IBAN)", "Zahlbar an IBAN"),
        "to": "Rechnung an", "order_date": "Bestelldatum", "order_no": "Bestellnummer", "supplier": "Lieferant",
        "note_no": "Lieferschein Nr.", "note_date": "Geliefert am", "received": "Geliefert",
        "fiction": "Erfundenes Dokument für Tests. Keine echte Rechnung.",
    },
    "es": {
        "invoice": "FACTURA", "order": "PEDIDO", "delivery": "ALBARÁN",
        "number": ("Número de factura", "Factura n.º", "Nuestra referencia"),
        "date": ("Fecha de factura", "Fecha", "Emitida el"),
        "po": ("Número de pedido", "Pedido n.º", "Su pedido"),
        "currency": ("Moneda", "Moneda", "Importes en"),
        "head": {"code": "Código", "description": "Descripción", "qty": "Cant.", "unit": "Unidad", "price": "Precio", "total": "Importe"},
        "net": ("Base imponible", "Subtotal", "Suma sin impuestos"),
        "tax": ("IVA", "IVA", "Impuesto"),
        "total": ("Total a pagar", "Total", "Importe total"),
        "iban": ("IBAN", "Cuenta bancaria (IBAN)", "Pagar a IBAN"),
        "to": "Facturar a", "order_date": "Fecha del pedido", "order_no": "Número de pedido", "supplier": "Proveedor",
        "note_no": "Albarán n.º", "note_date": "Entregado el", "received": "Entregado",
        "fiction": "Documento inventado para pruebas. No es una factura real.",
    },
    "fr": {
        "invoice": "FACTURE", "order": "BON DE COMMANDE", "delivery": "BON DE LIVRAISON",
        "number": ("Numéro de facture", "Facture n°", "Notre référence"),
        "date": ("Date de facture", "Date", "Émise le"),
        "po": ("Numéro de commande", "Commande n°", "Votre commande"),
        "currency": ("Devise", "Devise", "Montants en"),
        "head": {"code": "Article", "description": "Désignation", "qty": "Qté", "unit": "Unité", "price": "Prix unitaire", "total": "Montant"},
        "net": ("Montant HT", "Sous-total", "Somme hors taxe"),
        "tax": ("TVA", "TVA", "Taxe"),
        "total": ("Total TTC", "Total à payer", "Montant dû"),
        "iban": ("IBAN", "Compte bancaire (IBAN)", "Payer à IBAN"),
        "to": "Facturer à", "order_date": "Date de commande", "order_no": "Numéro de commande", "supplier": "Fournisseur",
        "note_no": "Bon de livraison n°", "note_date": "Livré le", "received": "Livré",
        "fiction": "Document inventé pour des tests. Pas une vraie facture.",
    },
}
