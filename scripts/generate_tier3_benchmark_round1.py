"""One-off, hand-authored generator for Tier 3 eval-benchmark candidates, round 1.

Round 1 = document_type "email_professionnel", 70 candidates (30
relational_pii + 40 quasi_identifier).

Revision note (2026-08-23, first pass): the original round 1 used four pattern
types (kinship, anaphora, back_reference, quasi_identifier). Anaphora and
back_reference were dropped after review: applying the tracker's own Tier 3
standard ("a span is Tier 3 PII if, after redacting all Tier 1-2 spans, a
person remains identifiable via this span") to a bare pronoun or a phrase like
"la personne susmentionnée" shows neither is independently identifying -- their
apparent identifying power comes entirely from an antecedent that, in a working
pipeline, is already masked. Kinship was broadened to `relational_pii` (also
covers legal/professional relations like "tutrice légale", "marraine
professionnelle", not just blood kinship) and diversified syntactically.
`quasi_identifier` was de-templated (the original round over-used "le seul/la
seule/l'unique"). A third category, `sensitive_attribute`, was added for
spans revealing health/disability/religion/immigration/etc.

Revision note (2026-08-23, second pass): `sensitive_attribute` was removed
from TIER3 entirely -- a stated health condition isn't "identifiable only via
discourse," it's a direct sensitive fact, so it doesn't belong under TIER3's
definition. It's being redesigned as its own Tier 2 label (`SENSITIVE_ATTR`,
see decisions.md D012) instead. The 30 sentences originally written for it
were moved, not discarded, to `generate_sensitive_attr_draft_seed.py` /
`data/benchmark/sensitive_attribute_candidates_draft.jsonl` as a draft seed
for whenever that label's design work starts. TIER3 in this benchmark is now
exactly `relational_pii` + `quasi_identifier`.

Why a script instead of hand-typed JSONL: character offsets (`start`/`end`)
into `source_text` are error-prone to count by hand. Each candidate is authored
as (pattern_type, text, span) and this script finds the span's offset with
`str.index`, asserting the span occurs exactly once in the text so there is no
ambiguity about which occurrence is meant.

Output: overwrites data/benchmark/tier3_candidates.jsonl (this run replaces the
original round 1 in full; later rounds should append). Each row's "source" is
"tier3_benchmark_candidate" to keep the train/eval wall visible in the data
itself, not just by directory convention.
"""

import json
from pathlib import Path

OUTPUT_PATH = Path("data/benchmark/tier3_candidates.jsonl")
DOCUMENT_TYPE = "email_professionnel"

# Each tuple: (pattern_type, source_text, span_value)
CANDIDATES: list[tuple[str, str, str]] = [
    # --- relational_pii (30): broadened beyond blood kinship; varied syntax ---
    ("relational_pii", "Le dossier d'inscription a été signé par la tutrice légale de l'apprenti, en l'absence de ses parents.", "la tutrice légale de l'apprenti"),
    ("relational_pii", "Marc est resté dans l'entreprise ; il est le frère de notre ancienne responsable comptable, partie l'an dernier.", "le frère de notre ancienne responsable comptable"),
    ("relational_pii", "Le poste convoité revient finalement au gendre du directeur régional, actuellement en poste dans une autre filiale.", "au gendre du directeur régional"),
    ("relational_pii", "C'est la marraine professionnelle de la nouvelle recrue qui a validé sa période d'essai avant son terme.", "la marraine professionnelle de la nouvelle recrue"),
    ("relational_pii", "Nous confirmons que l'époux de la responsable qualité assurera l'intérim durant son congé maternité.", "l'époux de la responsable qualité"),
    ("relational_pii", "Le petit-fils du fondateur a rejoint l'équipe commerciale, où il occupe désormais un poste de conseiller junior.", "Le petit-fils du fondateur"),
    ("relational_pii", "Personne n'a été surprise d'apprendre que le stagiaire est en réalité le neveu du directeur des opérations.", "le neveu du directeur des opérations"),
    ("relational_pii", "L'accès au dossier a été retiré au beau-fils de l'ancien gérant, dont le contrat temporaire s'est achevé hier.", "au beau-fils de l'ancien gérant"),
    ("relational_pii", "Le certificat médical a été remis en main propre par la belle-sœur du salarié concerné.", "la belle-sœur du salarié concerné"),
    ("relational_pii", "L'astreinte de ce week-end est couverte par le beau-père de notre technicienne de maintenance, déjà formé sur ce poste.", "le beau-père de notre technicienne de maintenance"),
    ("relational_pii", "Il s'avère que la demi-sœur de la candidate retenue travaille déjà dans notre service juridique.", "la demi-sœur de la candidate retenue"),
    ("relational_pii", "Le contrat d'apprentissage a été cosigné par le tuteur légal du jeune salarié, faute de majorité de ce dernier.", "le tuteur légal du jeune salarié"),
    ("relational_pii", "Sur la fiche de visite, on note que l'accompagnant du candidat n'est autre que son parrain professionnel.", "son parrain professionnel"),
    ("relational_pii", "La formation sera dispensée par un duo de formateurs : l'un d'eux est le cousin germain du responsable du site.", "le cousin germain du responsable du site"),
    ("relational_pii", "Le comité a validé la demande de mutation, sachant que la belle-mère de l'intéressée travaille déjà dans l'équipe visée.", "la belle-mère de l'intéressée"),
    ("relational_pii", "Le badge visiteur a été délivré au demi-frère de notre chargée de clientèle, venu récupérer du matériel.", "au demi-frère de notre chargée de clientèle"),
    ("relational_pii", "On apprend par le service RH que l'arrière-grand-père du salarié a fondé l'atelier historique du site en 1952.", "l'arrière-grand-père du salarié"),
    ("relational_pii", "La procuration a été signée par le curateur de l'employé hospitalisé, en accord avec le service juridique.", "le curateur de l'employé hospitalisé"),
    ("relational_pii", "Le remplacement de la responsable absente sera assuré par sa propre fille, déjà formée sur ce poste l'été dernier.", "sa propre fille"),
    ("relational_pii", "Nous avons validé la demande de stage présentée par le filleul de notre directrice financière.", "le filleul de notre directrice financière"),
    ("relational_pii", "La lettre de recommandation a été rédigée par l'oncle maternel du candidat, ancien cadre de notre groupe.", "l'oncle maternel du candidat"),
    ("relational_pii", "Le congé de présence parentale concerne le second enfant du technicien de maintenance, actuellement hospitalisé.", "le second enfant du technicien de maintenance"),
    ("relational_pii", "Il faut noter que l'ex-conjoint de la responsable des ventes travaille désormais chez notre principal concurrent.", "l'ex-conjoint de la responsable des ventes"),
    ("relational_pii", "Le comité d'entreprise a proposé une place en crèche pour la fille cadette de notre nouvelle recrue.", "la fille cadette de notre nouvelle recrue"),
    ("relational_pii", "Le certificat de scolarité concerne le fils aîné de l'agent d'entretien, actuellement en apprentissage.", "le fils aîné de l'agent d'entretien"),
    ("relational_pii", "La direction confirme que le beau-frère du chef d'atelier a été écarté du processus de recrutement pour conflit d'intérêts.", "le beau-frère du chef d'atelier"),
    ("relational_pii", "Le stage d'observation a été accordé à la petite-fille du fondateur, actuellement en classe de troisième.", "la petite-fille du fondateur"),
    ("relational_pii", "La demande d'aménagement de poste a été déposée par le tuteur familial de la salariée, à sa demande expresse.", "le tuteur familial de la salariée"),
    ("relational_pii", "On me signale que le parrain de la nouvelle recrue occupe justement un poste de direction chez un client stratégique.", "le parrain de la nouvelle recrue"),
    ("relational_pii", "Le dossier d'adoption mentionne que la mère biologique de l'enfant travaille encore dans notre groupe.", "la mère biologique de l'enfant"),

    # --- quasi_identifier (40): de-templated, varied constructions ---
    ("quasi_identifier", "Le chargé de clientèle grand compte, seul germanophone de l'agence de Strasbourg, accompagnera le client de Munich la semaine prochaine.", "Le chargé de clientèle grand compte, seul germanophone de l'agence de Strasbourg"),
    ("quasi_identifier", "À Annecy, l'équipe RH ne compte qu'une seule responsable âgée de moins de trente ans, qui prendra en charge ce recrutement.", "qu'une seule responsable âgée de moins de trente ans"),
    ("quasi_identifier", "Personne d'autre dans l'atelier ne possède la certification requise pour cette machine, ce qui limite les options de remplacement.", "Personne d'autre dans l'atelier ne possède la certification requise pour cette machine"),
    ("quasi_identifier", "Elle est la seule de l'équipe à avoir travaillé sur le site de Djibouti, une expérience qui intéresse justement ce client.", "la seule de l'équipe à avoir travaillé sur le site de Djibouti"),
    ("quasi_identifier", "Embauché avant même la création officielle de l'entreprise, le doyen du service comptabilité a été convié à l'inauguration.", "Embauché avant même la création officielle de l'entreprise, le doyen du service comptabilité"),
    ("quasi_identifier", "Notre seule pharmacienne titulaire du diplôme européen validera ce protocole avant sa mise en application régionale.", "Notre seule pharmacienne titulaire du diplôme européen"),
    ("quasi_identifier", "Le laboratoire ne compte qu'une doctorante, qui encadrera à ce titre la nouvelle campagne d'essais cliniques.", "qu'une doctorante"),
    ("quasi_identifier", "Ayant dépassé cent pour cent de ses objectifs trois années de suite, notre commercial le plus ancien recevra une prime exceptionnelle.", "Ayant dépassé cent pour cent de ses objectifs trois années de suite, notre commercial le plus ancien"),
    ("quasi_identifier", "Aucun autre opérateur que celui formé en 2011 ne sait encore régler cette machine spécifique.", "celui formé en 2011"),
    ("quasi_identifier", "La collaboratrice en télétravail permanent depuis la réorganisation participera par visioconférence à cette réunion.", "La collaboratrice en télétravail permanent depuis la réorganisation"),
    ("quasi_identifier", "Le seul apprenti actuellement en alternance dans l'atelier de mécanique représentera le site au concours régional.", "Le seul apprenti actuellement en alternance dans l'atelier de mécanique"),
    ("quasi_identifier", "Recruté en 1998, l'ancien de notre effectif partira à la retraite à la fin de cette année.", "Recruté en 1998, l'ancien de notre effectif"),
    ("quasi_identifier", "Le membre du CSE originaire de Vannes a été sollicité pour ce dossier, en raison de sa connaissance du tissu local.", "Le membre du CSE originaire de Vannes"),
    ("quasi_identifier", "Notre développeuse certifiée sur cette technologie propriétaire assurera seule la maintenance jusqu'à la migration prévue.", "Notre développeuse certifiée sur cette technologie propriétaire"),
    ("quasi_identifier", "Titulaire de la médaille du travail cette année, un agent du service logistique sera mis à l'honneur lors du pot de fin d'année.", "Titulaire de la médaille du travail cette année, un agent du service logistique"),
    ("quasi_identifier", "Le vétéran de l'équipe sécurité, ancien militaire de formation, a été désigné référent pour le plan d'évacuation.", "Le vétéran de l'équipe sécurité, ancien militaire de formation"),
    ("quasi_identifier", "Le laboratoire d'analyses n'emploie qu'un seul technicien habilité à manipuler ces produits classés.", "qu'un seul technicien habilité à manipuler ces produits classés"),
    ("quasi_identifier", "Ayant rejoint l'entreprise avant la fusion de 2005, notre plus ancienne collaboratrice partira bientôt à la retraite.", "Ayant rejoint l'entreprise avant la fusion de 2005, notre plus ancienne collaboratrice"),
    ("quasi_identifier", "C'est le seul commercial du secteur nord à avoir signé trois contrats cadre cette année.", "le seul commercial du secteur nord à avoir signé trois contrats cadre cette année"),
    ("quasi_identifier", "Basée à Annecy et âgée de moins de trente ans, la responsable RH prendra en charge ce recrutement en direct.", "Basée à Annecy et âgée de moins de trente ans, la responsable RH"),
    ("quasi_identifier", "Aucun autre salarié du site ne détient le permis poids lourd, ce qui limite fortement nos options de livraison.", "Aucun autre salarié du site ne détient le permis poids lourd"),
    ("quasi_identifier", "L'interne en médecine affectée à ce service durant tout l'été assurera seule la continuité des soins jusqu'en septembre.", "L'interne en médecine affectée à ce service durant tout l'été"),
    ("quasi_identifier", "Le chirurgien cardiaque de la clinique de Roanne, en poste depuis 2003, a signalé une indisponibilité pour la garde du week-end.", "Le chirurgien cardiaque de la clinique de Roanne, en poste depuis 2003"),
    ("quasi_identifier", "Formée directement par le fondateur, notre opératrice sur cette machine ancienne assurera la transmission du savoir-faire.", "Formée directement par le fondateur, notre opératrice sur cette machine ancienne"),
    ("quasi_identifier", "Le site ne compte qu'un ingénieur trilingue, qui accompagnera systématiquement les visites de nos clients allemands.", "qu'un ingénieur trilingue"),
    ("quasi_identifier", "Diplômée d'un doctorat, seule dans son cas au sein du laboratoire, elle encadrera la nouvelle campagne d'essais.", "Diplômée d'un doctorat, seule dans son cas au sein du laboratoire"),
    ("quasi_identifier", "Le poste de nuit est occupé par notre unique agent de sécurité certifié SSIAP niveau trois.", "notre unique agent de sécurité certifié SSIAP niveau trois"),
    ("quasi_identifier", "Ancienne salariée revenue après quinze ans d'absence, elle est la seule à connaître encore l'ancien système de gestion.", "Ancienne salariée revenue après quinze ans d'absence"),
    ("quasi_identifier", "Le seul cadre du service ayant effectué son service militaire outre-mer témoignera lors du séminaire vétérans.", "Le seul cadre du service ayant effectué son service militaire outre-mer"),
    ("quasi_identifier", "Recrutée directement après son stage de troisième, notre plus jeune apprentie participera à la journée portes ouvertes.", "Recrutée directement après son stage de troisième, notre plus jeune apprentie"),
    ("quasi_identifier", "Le site de production ne compte qu'un seul salarié en horaires de nuit fixes depuis son embauche.", "qu'un seul salarié en horaires de nuit fixes depuis son embauche"),
    ("quasi_identifier", "Notre commerciale la plus jeune, entrée dans l'entreprise à peine sa licence obtenue, présentera les résultats du trimestre.", "Notre commerciale la plus jeune, entrée dans l'entreprise à peine sa licence obtenue"),
    ("quasi_identifier", "Le seul membre de l'équipe à avoir travaillé sur les trois continents encadrera cette mission internationale.", "Le seul membre de l'équipe à avoir travaillé sur les trois continents"),
    ("quasi_identifier", "Titulaire d'un brevet déposé à titre personnel, notre ingénieur R&D présentera son invention au comité de direction.", "Titulaire d'un brevet déposé à titre personnel, notre ingénieur R&D"),
    ("quasi_identifier", "Le poste de référent qualité revient logiquement à la seule personne de l'équipe certifiée sur ce référentiel.", "la seule personne de l'équipe certifiée sur ce référentiel"),
    ("quasi_identifier", "Ancien joueur professionnel reconverti dans la logistique, notre chef d'équipe anime aussi le club sportif de l'entreprise.", "Ancien joueur professionnel reconverti dans la logistique, notre chef d'équipe"),
    ("quasi_identifier", "Le site ne compte qu'une seule salariée en contrat de professionnalisation cette année.", "qu'une seule salariée en contrat de professionnalisation cette année"),
    ("quasi_identifier", "Formé aux Compagnons du Devoir, notre seul ébéniste de métier restaure les meubles anciens du siège social.", "Formé aux Compagnons du Devoir, notre seul ébéniste de métier"),
    ("quasi_identifier", "La responsable qualité, ancienne inspectrice du travail reconvertie, connaît parfaitement les rouages de l'administration.", "La responsable qualité, ancienne inspectrice du travail reconvertie"),
    ("quasi_identifier", "Le seul salarié de l'entreprise à détenir une licence de pilote privé assurera le vol de reconnaissance du site.", "Le seul salarié de l'entreprise à détenir une licence de pilote privé"),
]


def build_rows() -> list[dict]:
    """Turn each (pattern_type, text, span) tuple into a schema-conformant row.

    `str.index` finds the span's character offset; the row is rejected (raises)
    if the span appears zero or more-than-once in the text, since either case
    means the annotation would be ambiguous.
    """
    rows = []
    for pattern_type, text, span in CANDIDATES:
        occurrences = text.count(span)
        if occurrences != 1:
            raise ValueError(
                f"Span {span!r} occurs {occurrences} times (expected 1) in: {text!r}"
            )
        start = text.index(span)
        end = start + len(span)
        rows.append(
            {
                "source_text": text,
                "privacy_mask": [
                    {
                        "label": "TIER3",
                        "start": start,
                        "end": end,
                        "value": span,
                        "pattern_type": pattern_type,
                    }
                ],
                "document_type": DOCUMENT_TYPE,
                "composition": "pure",
                "source": "tier3_benchmark_candidate",
            }
        )
    return rows


def main() -> None:
    """Validate all candidates and (re)write the benchmark JSONL file.

    Uses "w" (overwrite), not "a", because this run replaces the original
    round 1 in full. Later rounds (courrier_administratif, note_rh,
    compte_rendu_medical) should append instead.
    """
    rows = build_rows()
    if len(rows) != 70:
        raise ValueError(f"expected 70 candidates (30 relational_pii + 40 quasi_identifier), got {len(rows)}")
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Wrote {len(rows)} rows to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
