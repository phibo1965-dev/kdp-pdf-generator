"""OBSIDIAN - pages de debut multilingues (v4, 5 dec. 2026 : page 2 « seuil », page d'essai lunaire).

Polices : fichiers .ttf dans le dossier fonts/ a cote de ce fichier.
Une "famille" = un prefixe de fichier : NotoSerif -> fonts/NotoSerif-Regular.ttf
(+ fonts/NotoSerif-Bold.ttf si present). Les polices sont integrees au PDF.

Pages produites : 4, ou 6 si la langue principale porte une "definition".
  sans definition : 1 titre | 2 a propos + copyright | 3 epigraphe/appartient + avis | 4 essai
  avec definition : 1 titre | 2 seuil | 3 definition | 4 a propos + copyright
                    | 5 epigraphe/appartient + avis | 6 essai
=> nombre pair : le premier dessin (ou interlude) tombe toujours sur un recto.
Definition (TEXTES_PAGES, champ "definition") : ligne 1 = mot, ligne 2 = prononciation,
puis paragraphes ; une ligne "---" = ornement. Epigraphe : champ epigraph de la requete
(Livres S). La ligne "appartient a" n'est imprimee que si BELONGS est rempli.
"""
import logging
import re
from pathlib import Path

from reportlab.lib.colors import Color, black
from reportlab.lib.units import inch
from reportlab.lib.utils import simpleSplit
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

logger = logging.getLogger(__name__)
FONTS_DIR = Path(__file__).parent / "fonts"
DEFAULT_TITLE = "NotoSerif"
DEFAULT_TEXT = "NotoSerif"
DEFAULT_FALLBACK = "NotoSans"
GREY = Color(0.35, 0.35, 0.35)


def police_initiale():
    """Police de depart du canvas (evite Helvetica non integree dans le PDF)."""
    ps = f"{DEFAULT_TEXT}-Regular"
    if ps not in pdfmetrics.getRegisteredFontNames():
        pdfmetrics.registerFont(TTFont(ps, str(FONTS_DIR / f"{ps}.ttf")))
    return ps


class Polices:
    """Enregistre les familles demandees ; repli automatique caractere par ligne."""

    def __init__(self, titre, texte, secours):
        self.avertissements = []
        self.titre = self._famille(titre, DEFAULT_TITLE)
        self.texte = self._famille(texte, DEFAULT_TEXT)
        self.secours = self._famille(secours, DEFAULT_FALLBACK)

    def _famille(self, nom, defaut):
        nom = (nom or "").strip() or defaut
        if not (FONTS_DIR / f"{nom}-Regular.ttf").exists():
            self.avertissements.append(f"police {nom} absente, remplacee par {defaut}")
            nom = defaut
        styles = {}
        for style in ("Regular", "Bold"):
            f = FONTS_DIR / f"{nom}-{style}.ttf"
            if f.exists():
                psname = f"{nom}-{style}"
                if psname not in pdfmetrics.getRegisteredFontNames():
                    pdfmetrics.registerFont(TTFont(psname, str(f)))
                styles[style] = psname
        styles.setdefault("Bold", styles["Regular"])
        return styles

    @staticmethod
    def _couvre(psname, texte):
        cmap = pdfmetrics.getFont(psname).face.charToGlyph
        return all(ord(ch) in cmap for ch in texte if not ch.isspace())

    def choisir(self, famille, texte, gras=False):
        """Police de la famille si elle couvre tout le texte, sinon police de secours."""
        ps = famille["Bold" if gras else "Regular"]
        if self._couvre(ps, texte):
            return ps
        ps2 = self.secours["Bold" if gras else "Regular"]
        if not self._couvre(ps2, texte):
            self.avertissements.append(f"caracteres non couverts : {texte[:30]!r}")
        return ps2

    def utilisees(self):
        return f"{self.titre['Regular']}|{self.texte['Regular']}|{self.secours['Regular']}"


def _centre(c, pol, famille, texte, cx, y, taille, gras=False, couleur=black, larg_max=None):
    """Texte centre, coupe en lignes si besoin. Renvoie le y sous le bloc."""
    ps = pol.choisir(famille, texte, gras)
    lignes = simpleSplit(texte, ps, taille, larg_max) if larg_max else [texte]
    c.setFillColor(couleur)
    for ligne in lignes:
        c.setFont(ps, taille)
        c.drawCentredString(cx, y, ligne)
        y -= taille * 1.35
    c.setFillColor(black)
    return y


def _titre_equilibre(pol, famille, texte, larg_max, taille_max=34, taille_min=22):
    """Choisit 1, 2 ou 3 lignes et la taille : une seule ligne si elle tient,
    sinon coupure qui equilibre les longueurs (pas de mot seul sur la 2e ligne).
    Renvoie (police, taille, lignes)."""
    ps = pol.choisir(famille, texte, True)
    mots = texte.split()
    larg = lambda t, z: pdfmetrics.stringWidth(t, ps, z)
    for nb in (1, 2, 3):
        taille = taille_max
        while taille >= taille_min:
            if nb == 1:
                if larg(texte, taille) <= larg_max:
                    return ps, taille, [texte]
            else:
                meilleur = None
                n = len(mots)
                coupes = ([(i,) for i in range(1, n)] if nb == 2 else
                          [(i, j) for i in range(1, n - 1) for j in range(i + 1, n)])
                for c in coupes:
                    bornes = (0,) + c + (n,)
                    lignes = [" ".join(mots[bornes[k]:bornes[k + 1]]) for k in range(nb)]
                    w = max(larg(l, taille) for l in lignes)
                    if w <= larg_max and (meilleur is None or w < meilleur[0]):
                        meilleur = (w, lignes)
                if meilleur:
                    return ps, taille, meilleur[1]
            taille -= 2
            if nb == 1 and taille < 28:   # au-dela, on prefere 2 lignes en grand
                break
    return ps, taille_min, simpleSplit(texte, ps, taille_min, larg_max)


def _paragraphes(c, pol, famille, texte, cx, y, taille, larg, couleur=black):
    for para in [p.strip() for p in texte.split("\n")]:
        if not para:
            y -= taille * 0.6
            continue
        y = _centre(c, pol, famille, para, cx, y, taille, couleur=couleur, larg_max=larg)
    return y


def _ornement(c, cx, y, demi):
    c.setLineWidth(0.8)
    c.line(cx - demi, y, cx - 9, y)
    c.line(cx + 9, y, cx + demi, y)
    p = c.beginPath()
    p.moveTo(cx, y + 5); p.lineTo(cx + 5, y); p.lineTo(cx, y - 5); p.lineTo(cx - 5, y); p.close()
    c.drawPath(p, stroke=1, fill=0)


def _mots(*textes):
    return sum(len(re.findall(r"\w+", t or "")) for t in textes)


# ---------------------------------------------------------------- v4 (5 dec. 2026)
# Textes de collection (anglais, valides par Philou le 5 dec. 2026). Surcharge possible par les
# champs de la langue principale : threshold_title, ritual_title, ritual_text (lignes separees par \\n).
SEUIL_TITRE = "THE THRESHOLD"
SEUIL_LIGNES = ("I,", "crossed this threshold on", "under the", "What I bring into the dark:")
PHASES_LIVRE = ((0.0, "New Moon"), (0.5, "First Quarter"), (1.0, "Full Moon"), (1.5, "Waning Moon"))
RITUEL_TITRE = "BEFORE YOU BEGIN"
RITUEL_TEXTE = ("Breathe three times. Lay your hand on the paper.\n"
                "Ask: what light is ready to be born from your shadow?")
ESSAI_LUNES = "TRY YOUR COLORS ON THE EIGHT FACES OF THE MOON"
ESSAI_FEUTRES = "MARKER TEST"
ESSAI_VERSO = "Then turn the sheet over: if the ink shows through, keep a blank page behind each design."
NOMS_8 = ("New Moon", "Waxing Crescent", "First Quarter", "Waxing Gibbous",
          "Full Moon", "Waning Gibbous", "Last Quarter", "Waning Crescent")
TRAIT_PT = 1.44                       # 0,5 mm (trait mini de la collection : 0,40 mm)
OMBRE = Color(0.894, 0.894, 0.894)    # gris tres clair : coloriable, phase lisible


def _espace(c, pol, famille, texte, cx, y, taille, gras=False, esp=0.0):
    """Ligne centree avec espacement des lettres (esp en points)."""
    ps = pol.choisir(famille, texte, gras)
    larg = pdfmetrics.stringWidth(texte, ps, taille) + esp * (len(texte) - 1)
    t = c.beginText(cx - larg / 2, y)
    t.setFont(ps, taille); t.setCharSpace(esp); t.textOut(texte); t.setCharSpace(0)
    c.drawText(t)
    return y - taille * 1.35


def _lune(c, cx, cy, r, tour, ombre=OMBRE):
    """Lune vectorielle. tour = fraction de cycle x 2 : 0 nouvelle, 0.5 premier quartier
    (droite eclairee), 1 pleine, 1.5 dernier quartier."""
    import math
    phi = tour * math.pi
    k = math.cos(phi)
    croissante = phi <= math.pi
    a = abs(k) * r
    eclaire = not (abs(k - 1) < 1e-6)                # nouvelle lune : rien d'eclaire
    pleine = abs(k + 1) < 1e-6
    if not pleine:                                   # fond d'ombre, recouvert par la partie eclairee
        c.setFillColor(ombre); c.circle(cx, cy, r, stroke=0, fill=1)
    # terminateur : x = k*s (croissante) ou x = -k*s (decroissante) ; cote droit si signe > 0
    droite_term = (k > 0) if croissante else (k < 0)
    if eclaire and not pleine:
        p = c.beginPath(); p.moveTo(cx, cy + r)
        if croissante:
            p.arcTo(cx - r, cy - r, cx + r, cy + r, startAng=90, extent=-180)
        else:
            p.arcTo(cx - r, cy - r, cx + r, cy + r, startAng=90, extent=180)
        if a < 0.5:
            p.lineTo(cx, cy + r)
        else:
            p.arcTo(cx - a, cy - r, cx + a, cy + r, startAng=270, extent=180 if droite_term else -180)
        p.close()
        c.setFillColor(Color(1, 1, 1)); c.drawPath(p, stroke=0, fill=1)
        c.setLineWidth(TRAIT_PT)
        if a < 0.5:
            c.line(cx, cy - r, cx, cy + r)
        else:
            t = c.beginPath()
            t.arc(cx - a, cy - r, cx + a, cy + r, startAng=270, extent=180 if droite_term else -180)
            c.drawPath(t, stroke=1, fill=0)
    c.setFillColor(black); c.setLineWidth(TRAIT_PT)
    c.circle(cx, cy, r, stroke=1, fill=0)


def page_seuil(c, pol, P, x, w, page_h, s):
    """Page 2 : seuil a signer. s = echelle px(300 dpi) -> points."""
    cx = x + w / 2
    top = lambda px: page_h - px * s
    _lune(c, cx, top(560), 110 * s, 0.3)
    _espace(c, pol, pol.titre, (P.get("threshold_title") or SEUIL_TITRE), cx, top(780) - 80 * s, 110 * s,
            gras=True, esp=12 * s)
    _ornement(c, cx, top(960), 260 * s)
    ps = pol.choisir(pol.texte, " ".join(SEUIL_LIGNES)); t = 60 * s
    xg, xd = x + w * 0.10, x + w * 0.90
    c.setLineWidth(0.8)
    def ligne(y_px, debut, fin=""):
        y = top(y_px) - t * 0.8
        c.setFont(ps, t); c.drawString(xg, y, debut)
        x1 = xg + pdfmetrics.stringWidth(debut, ps, t) + 8
        x2 = xd - (pdfmetrics.stringWidth(fin, ps, t) + 4 if fin else 0)
        c.line(x1, y - 2, x2, y - 2)
        if fin:
            c.drawString(x2 + 3, y, fin)
    ligne(1180, SEUIL_LIGNES[0], ",")
    ligne(1340, SEUIL_LIGNES[1])
    c.setFont(ps, t); c.drawCentredString(cx, top(1520) - t * 0.8, SEUIL_LIGNES[2])
    r = 85 * s; pas = min(400 * s, w * 0.24)
    ps_l = pol.choisir(pol.secours, "Waning Moon")
    for i, (tour, nom) in enumerate(PHASES_LIVRE):
        lx = cx - 1.5 * pas + i * pas; ly = top(1790)
        _lune(c, lx, ly, r, tour)
        c.setFont(ps_l, 34 * s); c.drawCentredString(lx, ly - r - 34 * s - 26 * s, nom)
        q = 40 * s; c.setLineWidth(1.0)
        c.rect(lx - q / 2, ly - r - 110 * s - q, q, q, stroke=1, fill=0)
    ligne(2240, SEUIL_LIGNES[3])
    c.setLineWidth(0.8)
    for y_px in (2400, 2530):
        c.line(xg, top(y_px), xd, top(y_px))
    _ornement(c, cx, top(2760), 140 * s)


def page_essai_lunaire(c, pol, P, x, w, page_h, s, traductions=""):
    """Page 6 : rituel + 8 phases de la lune + grandes cases de test des feutres."""
    cx = x + w / 2
    top = lambda px: page_h - px * s
    _espace(c, pol, pol.titre, (P.get("ritual_title") or RITUEL_TITRE), cx, top(280) - 70 * s, 96 * s,
            gras=True, esp=10 * s)
    _ornement(c, cx, top(445), 260 * s)
    texte = (P.get("ritual_text") or RITUEL_TEXTE).replace("\\n", "\n")
    y = top(520) - 54 * s * 0.8
    for l in texte.split("\n"):
        y = _centre(c, pol, pol.texte, l.strip(), cx, y, 54 * s, larg_max=w * 0.95)
    _espace(c, pol, pol.secours, ESSAI_LUNES, cx, top(790) - 30 * s, 38 * s, esp=4 * s)
    r = 245 * s; pas = 545 * s
    ps_l = pol.choisir(pol.secours, " ".join(NOMS_8))
    for n, nom in enumerate(NOMS_8):
        lx = cx - 1.5 * pas + (n % 4) * pas; ly = top(1150 if n < 4 else 1760)
        _lune(c, lx, ly, r, n / 4)
        c.setFont(ps_l, 34 * s); c.drawCentredString(lx, ly - r - 34 * s - 26 * s, nom)
    _espace(c, pol, pol.secours, ESSAI_FEUTRES, cx, top(2180) - 30 * s, 38 * s, esp=4 * s)
    if traductions:
        _centre(c, pol, pol.texte, traductions, cx, top(2180) - 30 * s - 12, 7.5, couleur=GREY, larg_max=w * 0.9)
    lw, hh, ec, n = 380 * s, 250 * s, 40 * s, 5
    x0 = cx - (n * lw + (n - 1) * ec) / 2
    c.setLineWidth(TRAIT_PT)
    for rg in range(2):
        y0 = top(2310 + rg * (250 + 40)) - hh
        for i in range(n):
            c.rect(x0 + i * (lw + ec), y0, lw, hh, stroke=1, fill=0)
    _centre(c, pol, pol.texte, ESSAI_VERSO, cx, top(2925) - 40 * s * 0.8, 40 * s, larg_max=w * 0.98)
    _ornement(c, cx, top(3060), 140 * s)


def _echelle(w):
    """px de la maquette (300 dpi, 8,5 in) -> points, reduite si la zone utile est plus etroite."""
    return min(72 / 300, w * 0.97 / 2125)


def nb_pages(req):
    """Nombre de pages de debut (4 ou 6), connu avant de dessiner."""
    L = req.langues or []
    return 6 if L and (dict(L[0]).get("definition") or "").strip() else 4


def _definition(c, pol, texte, cx, page_h, w):
    lignes = [l.strip() for l in texte.replace("\\n", "\n").split("\n")]
    while lignes and not lignes[0]:
        lignes.pop(0)
    mot = lignes.pop(0) if lignes else ""
    pron = lignes.pop(0) if lignes else ""
    y = page_h * 0.66
    y = _centre(c, pol, pol.titre, mot, cx, y, 30, gras=True, larg_max=w * 0.85)
    if pron:
        y = _centre(c, pol, pol.texte, pron, cx, y - 2, 12, couleur=GREY, larg_max=w * 0.8)
    y -= 16
    for i, l in enumerate(lignes):
        if not l:
            continue
        if l == "---":
            y -= 6
            _ornement(c, cx, y, w * 0.14)
            y -= 30
            continue
        gris = i > 0 and l.startswith("From ")     # etymologie en gris
        y = _centre(c, pol, pol.texte, l, cx, y, 10.5 if gris else 12.5,
                    couleur=GREY if gris else black, larg_max=w * 0.72)
        y -= 10
    if y < 0.75 * inch:
        pol.avertissements.append("page definition trop chargee")


def generer(c, req, page_w, page_h, zone):
    """Dessine les 4 ou 6 pages. zone(page_number) -> (x, largeur) de la zone utile.
    Renvoie (nb_pages, pct_mots_langue_principale, polices)."""
    pol = Polices(req.font_title, req.font_text, req.font_fallback)
    L = [dict(l) for l in (req.langues or [])]
    if not L:
        raise ValueError("langues vide : au moins la langue principale est requise")
    P, autres = L[0], L[1:]
    fmt = {"year": req.year, "author": req.author, "collection": req.collection,
           "title": req.title}
    g = lambda d, k: (d.get(k) or "").format(**fmt) if "{" in (d.get(k) or "") else (d.get(k) or "")
    sep = "  ·  "

    # ---------- page 1 : titre (recto)
    x, w = zone(1); cx = x + w / 2
    y = page_h - 1.6 * inch
    _centre(c, pol, pol.titre, req.collection.upper(), cx, y, 16, gras=True)
    _ornement(c, cx, y - 18, w * 0.18)
    y = page_h * 0.60
    ps_t, taille_t, lignes_t = _titre_equilibre(pol, pol.titre, req.title, w * 0.85)
    for ligne in lignes_t:
        c.setFont(ps_t, taille_t)
        c.drawCentredString(cx, y, ligne)
        y -= taille_t * 1.35
    if req.subtitle:
        y = _centre(c, pol, pol.texte, req.subtitle, cx, y - 10, 15, larg_max=w * 0.8)
    _ornement(c, cx, y - 14, w * 0.25)
    _centre(c, pol, pol.texte, req.author, cx, 2.0 * inch, 14)
    c.showPage()

    n = 1
    definition = g(P, "definition").strip()
    if definition:
        # ---------- page 2 : seuil (verso) ; page 3 : definition (recto)
        x, w = zone(2)
        page_seuil(c, pol, P, x, w, page_h, _echelle(w))
        c.showPage()
        x, w = zone(3); cx = x + w / 2
        _definition(c, pol, definition, cx, page_h, w)
        c.showPage()
        n = 3

    # ---------- a propos + copyright (verso)
    x, w = zone(n + 1); cx = x + w / 2
    y = page_h - 2.2 * inch
    if g(P, "about"):
        y = _paragraphes(c, pol, pol.texte, g(P, "about"), cx, y, 11, w * 0.78)
    y = 4.2 * inch
    y = _paragraphes(c, pol, pol.texte, g(P, "copyright"), cx, y, 9, w * 0.8)
    if req.d_number:
        y = _centre(c, pol, pol.texte, f"{P.get('legal_deposit') or 'Legal deposit'}: {req.d_number}",
                    cx, y - 4, 9)
    droits = sep.join(g(l, "rights") for l in autres if g(l, "rights"))
    if droits:
        _centre(c, pol, pol.texte, droits, cx, y - 8, 7.5, couleur=GREY, larg_max=w * 0.85)
    c.showPage()

    # ---------- epigraphe et/ou appartient a + avis (recto)
    x, w = zone(n + 2); cx = x + w / 2
    y = page_h - 1.5 * inch
    epi = (getattr(req, "epigraph", "") or "").strip()
    if epi:
        y = page_h - 2.0 * inch
        # une phrase par ligne (pas de mot isole en fin de bloc)
        epi_l = re.sub(r"([.!?])\s+", r"\1\n", epi)
        y = _paragraphes(c, pol, pol.texte, epi_l, cx, y, 16, w * 0.85)
        y -= 0.5 * inch
    if g(P, "belongs"):
        y = _centre(c, pol, pol.titre, g(P, "belongs"), cx, y, 20, gras=True, larg_max=w * 0.9)
        trad = sep.join(g(l, "belongs") for l in autres if g(l, "belongs"))
        if trad:
            y = _centre(c, pol, pol.texte, trad, cx, y - 2, 8, couleur=GREY, larg_max=w * 0.9)
        c.setLineWidth(0.8)
        for i in range(2):
            yy = y - 0.55 * inch - i * 0.5 * inch
            c.line(cx - w * 0.3, yy, cx + w * 0.3, yy)
        y = y - 1.9 * inch
    else:
        y -= 0.5 * inch
    _ornement(c, cx, y + 0.35 * inch, w * 0.12)
    y = _centre(c, pol, pol.titre, g(P, "notice_title"), cx, y, 15, gras=True)
    y = _paragraphes(c, pol, pol.texte, g(P, "notice"), cx, y - 4, 10.5, w * 0.8)
    y -= 10
    for l in autres:
        if g(l, "notice"):
            y = _centre(c, pol, pol.texte, f"{l.get('lang', '').upper()} — {g(l, 'notice')}",
                        cx, y, 7.5, couleur=GREY, larg_max=w * 0.88)
            y -= 2
    if y < 0.75 * inch:
        pol.avertissements.append("page des avis trop chargee : raccourcir les avis")
    c.showPage()

    # ---------- essai des couleurs (verso) : rituel + phases de la lune (v4)
    x, w = zone(n + 3)
    trad = sep.join(g(l, "test_title") for l in autres if g(l, "test_title"))
    page_essai_lunaire(c, pol, P, x, w, page_h, _echelle(w), trad)
    c.showPage()

    # ---------- part de la langue principale (regle KDP : > 50 %, 60 % conseille)
    champs = ("belongs", "notice_title", "notice", "test_title", "rights", "copyright", "about")
    m_p = _mots(req.title, req.subtitle, definition, getattr(req, "epigraph", ""),
                *(g(P, k) for k in champs))
    m_a = sum(_mots(*(g(l, k) for k in champs)) for l in autres)
    pct = round(100 * m_p / max(1, m_p + m_a), 1)
    if pct < 60:
        pol.avertissements.append(f"langue principale {pct} % des mots (< 60 %)")
    for a in pol.avertissements:
        logger.warning(f"Pages de debut : {a}")
    return n + 3, pct, pol


def interlude(c, pol, titre, phrase, page_h, x, w):
    """Page d'interlude : titre de phase (police du titre, capitales), ornement, phrase."""
    cx = x + w / 2
    y = page_h * 0.58
    if titre:
        y = _centre(c, pol, pol.titre, titre.upper(), cx, y, 26, gras=True, larg_max=w * 0.85)
        _ornement(c, cx, y + 6, w * 0.18)
        y -= 30
    _paragraphes(c, pol, pol.texte, phrase, cx, y, 16, w * 0.7)
