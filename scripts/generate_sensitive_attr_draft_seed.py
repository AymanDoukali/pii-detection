"""Draft-seed generator for the future Tier 2 `SENSITIVE_ATTR` label.

These 30 sentences were originally authored as a TIER3 `sensitive_attribute`
pattern_type (round 1 of the Tier 3 eval-benchmark) and pulled out after the
owner decided sensitive attributes (health, disability, religion, immigration
status, criminal record, etc.) aren't TIER3 -- a stated health condition isn't
"identifiable only via discourse," it's a direct sensitive fact -- and belong
instead under a new Tier 2 label, `SENSITIVE_ATTR` (see decisions.md D012).

The content is reusable; the label design is not finalized (exact schema,
placeholder format, whether/how a generator produces more of these). This
script therefore writes a deliberately non-standard schema (`draft_span`
instead of `privacy_mask`/`label`, a `status` field) so this file can't be
mistaken for a finished training/eval row and accidentally ingested before
`SENSITIVE_ATTR` is actually designed and added to
`src/pii_gateway/evaluation/tiers.py`'s `TIER_2_LABELS`.

Why a script instead of hand-typed JSONL: same reasoning as
generate_tier3_benchmark_round1.py -- character offsets are computed via
`str.index` and verified unique, rather than hand-counted.
"""

import json
from pathlib import Path

OUTPUT_PATH = Path("data/benchmark/sensitive_attribute_candidates_draft.jsonl")
DOCUMENT_TYPE = "email_professionnel"

# Each tuple: (source_text, span_value)
CANDIDATES: list[tuple[str, str]] = [
    ("Le salarié en fauteuil roulant a demandé un aménagement du poste de travail avant sa reprise.", "Le salarié en fauteuil roulant"),
    ("La collaboratrice enceinte de sept mois bénéficiera de l'aménagement horaire prévu par l'accord d'entreprise.", "La collaboratrice enceinte de sept mois"),
    ("Notre salariée en mi-temps thérapeutique reprendra progressivement ses fonctions à compter de lundi.", "Notre salariée en mi-temps thérapeutique"),
    ("Le salarié reconnu travailleur handicapé a sollicité un poste adapté au sein de l'équipe commerciale.", "Le salarié reconnu travailleur handicapé"),
    ("L'employé actuellement suivi pour un problème d'addiction bénéficie d'un accompagnement confidentiel du service social.", "L'employé actuellement suivi pour un problème d'addiction"),
    ("La stagiaire de confession musulmane a demandé un aménagement de ses horaires de pause durant le ramadan.", "La stagiaire de confession musulmane"),
    ("Le technicien récemment sorti de cure de désintoxication a repris son poste avec un suivi renforcé.", "Le technicien récemment sorti de cure de désintoxication"),
    ("Le salarié en instance de divorce a demandé une modification temporaire de son adresse de correspondance.", "Le salarié en instance de divorce"),
    ("La candidate ayant révélé son homosexualité lors de l'entretien a été rassurée sur la politique de non-discrimination du groupe.", "La candidate ayant révélé son homosexualité lors de l'entretien"),
    ("L'agent actuellement en arrêt pour dépression sera reçu par la médecine du travail avant toute reprise.", "L'agent actuellement en arrêt pour dépression"),
    ("Le salarié de nationalité étrangère en attente de renouvellement de son titre de séjour ne peut pas signer ce contrat pour l'instant.", "Le salarié de nationalité étrangère en attente de renouvellement de son titre de séjour"),
    ("La collaboratrice suivie pour un cancer du sein bénéficie d'aménagements horaires pour ses séances de traitement.", "La collaboratrice suivie pour un cancer du sein"),
    ("L'apprenti ayant un casier judiciaire mentionné dans son dossier a tout de même été retenu pour ce poste.", "L'apprenti ayant un casier judiciaire mentionné dans son dossier"),
    ("Le salarié séropositif suivi par le service de santé au travail n'a signalé aucune contre-indication à son poste actuel.", "Le salarié séropositif suivi par le service de santé au travail"),
    ("La collaboratrice ayant fait une fausse couche récemment a demandé un délai avant de reprendre son poste.", "La collaboratrice ayant fait une fausse couche récemment"),
    ("Le nouvel embauché de confession juive a demandé à ne pas être planifié le samedi.", "Le nouvel embauché de confession juive"),
    ("L'agent placé sous curatelle renforcée ne peut engager l'entreprise sans l'accord préalable de son curateur.", "L'agent placé sous curatelle renforcée"),
    ("La salariée diagnostiquée bipolaire bénéficie d'un suivi psychiatrique compatible avec son activité professionnelle.", "La salariée diagnostiquée bipolaire"),
    ("Le stagiaire ayant demandé l'asile politique dans notre pays a fourni un récépissé valable pour la durée de son stage.", "Le stagiaire ayant demandé l'asile politique dans notre pays"),
    ("Le cadre récemment opéré d'une maladie cardiaque a été autorisé à reprendre le travail à temps partiel.", "Le cadre récemment opéré d'une maladie cardiaque"),
    ("La salariée transgenre en cours de transition a demandé la mise à jour de son prénom d'usage sur son badge.", "La salariée transgenre en cours de transition"),
    ("L'employé ayant déclaré une allergie sévère au latex doit être exempté de certaines tâches en atelier.", "L'employé ayant déclaré une allergie sévère au latex"),
    ("Le technicien porteur d'un implant cardiaque a été dispensé de travailler à proximité des équipements à forte induction.", "Le technicien porteur d'un implant cardiaque"),
    ("La collaboratrice suivant un traitement de procréation médicalement assistée a sollicité des absences ponctuelles.", "La collaboratrice suivant un traitement de procréation médicalement assistée"),
    ("L'ouvrier récemment condamné pour conduite en état d'ivresse a perdu temporairement son permis de conduire, nécessaire à son poste.", "L'ouvrier récemment condamné pour conduite en état d'ivresse"),
    ("Le salarié suivi pour des troubles anxieux sévères a été orienté vers la cellule d'écoute psychologique de l'entreprise.", "Le salarié suivi pour des troubles anxieux sévères"),
    ("La candidate ayant mentionné son statut de réfugiée politique lors de l'entretien a présenté tous les documents requis.", "La candidate ayant mentionné son statut de réfugiée politique"),
    ("L'employé porteur d'un handicap invisible a demandé la reconnaissance de la qualité de travailleur handicapé.", "L'employé porteur d'un handicap invisible"),
    ("La salariée en cours de traitement contre l'infertilité a demandé un aménagement de ses rendez-vous médicaux.", "La salariée en cours de traitement contre l'infertilité"),
    ("Le collaborateur ayant révélé une addiction aux jeux d'argent lors de l'entretien annuel a été orienté vers un accompagnement dédié.", "Le collaborateur ayant révélé une addiction aux jeux d'argent lors de l'entretien annuel"),
]


def build_rows() -> list[dict]:
    """Turn each (text, span) tuple into a draft row with a verified offset.

    Deliberately not the `privacy_mask`/`label` shape used by real
    TIER3/Tier2 rows -- see module docstring for why.
    """
    rows = []
    for text, span in CANDIDATES:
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
                "draft_span": {
                    "start": start,
                    "end": end,
                    "value": span,
                    "category": "sensitive_attribute",
                },
                "document_type": DOCUMENT_TYPE,
                "source": "sensitive_attribute_draft_seed",
                "status": "draft_pending_label_finalization",
            }
        )
    return rows


def main() -> None:
    """Validate all candidates and write the draft-seed JSONL file."""
    rows = build_rows()
    if len(rows) != 30:
        raise ValueError(f"expected 30 draft candidates, got {len(rows)}")
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Wrote {len(rows)} draft rows to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
