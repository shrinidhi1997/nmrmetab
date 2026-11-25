"""Sample-type panels: metabolites routinely observed by 1H NMR in common
sample types. Used to focus identification (like Chenomx sample-type
libraries). Names are resolved against the library by name search, so the
panels work with any library source. Compiled from the NMR metabolomics
literature (e.g. the Human Serum and Urine Metabolome studies, standard
profiling panels); extend with :func:`register_panel`.
"""
from __future__ import annotations

_AMINO = ["L-Alanine", "L-Valine", "L-Leucine", "L-Isoleucine", "Glycine", "L-Serine", "L-Threonine",
          "L-Proline", "L-Glutamine", "L-Glutamic acid", "L-Aspartic acid", "L-Asparagine", "L-Lysine",
          "L-Arginine", "L-Histidine", "L-Methionine", "L-Phenylalanine", "L-Tyrosine", "L-Tryptophan",
          "L-Ornithine", "L-Cysteine"]
_CENTRAL = ["L-Lactic acid", "Pyruvic acid", "Citric acid", "Succinic acid", "Fumaric acid", "L-Malic acid",
            "Acetic acid", "Formic acid", "D-Glucose", "Glycerol"]

PANELS: dict[str, list[str]] = {
    "serum / plasma": _AMINO + _CENTRAL + [
        "Creatine", "Creatinine", "3-Hydroxybutyric acid", "Acetoacetic acid", "Acetone", "Choline",
        "Betaine", "Dimethylglycine", "Trimethylamine N-oxide", "Urea", "Myo-inositol", "Mannose",
        "Hypoxanthine", "Uric acid", "2-Hydroxybutyric acid", "Isobutyric acid", "Propylene glycol",
        "Methanol", "Ethanol", "Taurine", "Carnitine", "Acetylcarnitine", "Glycerophosphocholine",
        "2-Oxoisocaproic acid", "3-Methyl-2-oxovaleric acid", "Ketoleucine"],
    "urine": ["Creatinine", "Creatine", "Hippuric acid", "Citric acid", "Trimethylamine N-oxide",
              "Dimethylamine", "Trimethylamine", "Methylamine", "Taurine", "Glycine", "L-Alanine",
              "L-Lactic acid", "Formic acid", "Acetic acid", "Succinic acid", "Urea", "Betaine",
              "Dimethylglycine", "N-Methylnicotinamide", "Trigonelline", "Pseudouridine",
              "3-Hydroxyisovaleric acid", "2-Hydroxyisobutyric acid", "Indoxyl sulfate",
              "4-Hydroxyphenylacetic acid", "Phenylacetylglycine", "Allantoin", "Guanidinoacetic acid",
              "1-Methylnicotinamide", "L-Histidine", "L-Glutamine", "D-Glucose", "Acetone",
              "3-Hydroxybutyric acid", "Isovalerylglycine", "Tartaric acid", "Mannitol", "Sucrose",
              "Ethanol", "Methanol", "Xanthine", "Hypoxanthine", "Uracil", "Carnitine"],
    "cerebrospinal fluid": _AMINO[:12] + _CENTRAL + ["Creatine", "Creatinine", "Myo-inositol", "Citric acid",
                                                     "3-Hydroxybutyric acid", "Acetone", "Urea", "Choline"],
    "saliva": ["Acetic acid", "Propionic acid", "Butyric acid", "Formic acid", "L-Lactic acid", "Succinic acid",
               "Pyruvic acid", "Methanol", "Ethanol", "Trimethylamine", "Dimethylamine", "Taurine",
               "Choline", "L-Alanine", "Glycine", "L-Proline", "L-Valine", "Phenylalanine", "Tyrosine",
               "Urea", "Putrescine", "Cadaverine", "5-Aminopentanoic acid", "Isovaleric acid"],
    "cell culture medium / supernatant": _AMINO + _CENTRAL + [
        "Choline", "Pyroglutamic acid", "Myo-inositol", "Pantothenic acid", "Nicotinamide", "Riboflavin",
        "Ethanol", "2-Oxoglutaric acid", "Alanine", "HEPES", "Isobutyric acid", "2-Hydroxyisovaleric acid",
        "3-Methyl-2-oxovaleric acid", "2-Oxoisocaproic acid", "Formic acid", "Propylene glycol"],
    "bacterial cells / extract": _AMINO + _CENTRAL + [
        "Putrescine", "Spermidine", "Cadaverine", "Glutathione", "Trehalose", "Betaine", "Glycerol 3-phosphate",
        "Uridine", "Adenosine", "AMP", "ADP", "ATP", "NAD", "NADP", "UDP-glucose", "Fructose 1,6-bisphosphate",
        "Glucose 6-phosphate", "Phosphoenolpyruvic acid", "2-Oxoglutaric acid", "N-Acetylglutamic acid",
        "Homoserine", "Diaminopimelic acid", "Uracil", "Hypoxanthine", "Nicotinic acid", "Ethanolamine",
        "Phosphoethanolamine", "Glycerophosphoethanolamine", "S-Adenosylmethionine", "Pyroglutamic acid"],
    "yeast / fungal extract": _AMINO + _CENTRAL + [
        "Trehalose", "Ethanol", "Glycerol", "Glutathione", "Arabitol", "Mannitol", "Uridine", "AMP", "ATP",
        "NAD", "S-Adenosylmethionine", "Choline", "Phosphocholine", "Myo-inositol", "Spermidine",
        "Glycerophosphocholine", "UDP-glucose", "Ornithine", "Citrulline", "Homoserine"],
    "plant extract": _AMINO + _CENTRAL + [
        "Sucrose", "D-Fructose", "Raffinose", "Myo-inositol", "Malic acid", "Quinic acid", "Shikimic acid",
        "Chlorogenic acid", "Caffeic acid", "Trigonelline", "Choline", "GABA", "gamma-Aminobutyric acid",
        "Asparagine", "Fumaric acid", "Galactose", "Xylose", "Arabinose", "Rhamnose", "Proline", "Ethanol",
        "Formic acid", "Uridine", "Adenosine", "Glutathione", "Tartaric acid", "Oxalic acid"],
    "fecal water / gut": ["Acetic acid", "Propionic acid", "Butyric acid", "Isobutyric acid", "Valeric acid",
                          "Isovaleric acid", "Formic acid", "L-Lactic acid", "Succinic acid", "Ethanol",
                          "Methanol", "Methylamine", "Dimethylamine", "Trimethylamine", "Choline", "Uracil",
                          "Hypoxanthine", "Xanthine", "Glucose", "Galactose", "5-Aminopentanoic acid",
                          "Phenylacetic acid", "3-Phenylpropionic acid", "Tyramine", "Cadaverine",
                          "Putrescine"] + _AMINO,
    "tissue extract (liver/muscle/brain)": _AMINO + _CENTRAL + [
        "Creatine", "Phosphocreatine", "Taurine", "Carnosine", "Anserine", "Choline", "Phosphocholine",
        "Glycerophosphocholine", "Myo-inositol", "Scyllo-inositol", "N-Acetylaspartic acid", "GABA",
        "Glutathione", "AMP", "ADP", "ATP", "NAD", "Inosine", "Hypoxanthine", "Uridine", "Betaine",
        "Glycogen", "Glucose 6-phosphate", "Ethanolamine", "Phosphoethanolamine", "Niacinamide"],
}


def register_panel(name: str, compounds: list[str]):
    PANELS[name] = list(compounds)


def _norm(s: str) -> str:
    import re
    s = s.lower().replace("_", " ").replace("-", " ")
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    s = " ".join(w for w in s.split() if w not in ("l", "d", "dl"))
    if s.endswith("ate"):
        s = s[:-3] + "ic acid"
    return s


def panel_filter(compounds, panel: str):
    names = PANELS.get(panel)
    if names is None:
        raise KeyError(f"unknown panel {panel!r}; choose from {list(PANELS)}")
    wanted = {_norm(n) for n in names}
    return [c for c in compounds if _norm(c.name) in wanted or "in-house" in c.tags]
