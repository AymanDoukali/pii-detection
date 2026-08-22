"""Template-based SIRET/IBAN top-up generator.

Unlike TIER3 (which needs genuine linguistic diversity, hence the
multi-model LLM pipeline), SIRET and IBAN are structurally rigid -- their
"pattern" is a fixed digit/format shape, not open-ended language. This
generator is deterministic, free, and has no failure mode at all.

Sentences are built COMBINATORIALLY (an opener + a core clause + a closer,
each drawn independently) rather than from a flat list of full sentences.
A first version used ~10 flat templates for a several-hundred-example
top-up, which meant the exact same sentence skeleton repeated ~70 times --
precisely the shortcut-learning risk this whole generation effort was
designed to avoid. With N openers x M core clauses x K closers, the
effective number of distinct sentences is N*M*K from a much smaller set of
hand-written pieces.

Built after a real batch run showed the LLM-generated `mixed` rounds fell
far short of the 1,000-per-category SIRET/IBAN floor: the generation prompt
only asks for them "where natural," not on every example, so most mixed
rounds simply didn't include one. This tops up the shortfall directly.
"""

import random

from pii_gateway.generators.checksums.iban import generate_iban
from pii_gateway.generators.checksums.siret import generate_siret

# Medical-report context ("compte_rendu_medical") is deliberately excluded
# here -- a company SIRET or a bank IBAN doesn't naturally belong in a
# medical report, unlike the other three document types.
DOCUMENT_TYPES = ("email_professionnel", "courrier_administratif", "note_rh")

# Optional lead-in clause. "" (no lead-in) is included as one of the
# options so a meaningful fraction of sentences still start directly with
# the core clause, not every single one prefixed the same way.
_OPENERS = (
    "",
    "Conformément à nos échanges, ",
    "Suite à votre demande, ",
    "Pour rappel, ",
    "Comme convenu, ",
    "À toutes fins utiles, ",
    "Dans le cadre de ce dossier, ",
    "Pour votre information, ",
)

# Core clauses vary where "{value}" falls within the sentence (start,
# middle, end) as well as the surrounding phrasing -- not just synonym
# substitution of one fixed skeleton.
_SIRET_CORE_CLAUSES = (
    "la société est immatriculée sous le numéro SIRET {value}",
    "le SIRET de l'établissement est {value}",
    "notre établissement porte le SIRET {value}",
    "veuillez indiquer le SIRET {value} sur toute correspondance",
    "l'entreprise concernée, SIRET {value}, a été contrôlée récemment",
    "le prestataire, dont le SIRET est {value}, a signé le contrat",
    "nous confirmons l'enregistrement sous le SIRET {value}",
    "le K-bis joint mentionne le SIRET {value}",
    "cet établissement est référencé sous le SIRET {value}",
    "merci de citer le SIRET {value} dans vos échanges",
    "le numéro SIRET {value} a été validé par nos services",
    "l'immatriculation SIRET {value} figure sur l'en-tête du courrier",
)

_IBAN_CORE_CLAUSES = (
    "merci d'effectuer le virement sur l'IBAN {value}",
    "nos coordonnées bancaires sont : IBAN {value}",
    "le paiement a été crédité sur le compte IBAN {value}",
    "veuillez indiquer l'IBAN {value} pour le remboursement",
    "le RIB joint mentionne l'IBAN {value}",
    "pour le prélèvement automatique, l'IBAN {value} a été enregistré",
    "le compte destinataire porte l'IBAN {value}",
    "nous avons bien reçu votre virement depuis l'IBAN {value}",
    "les coordonnées bancaires ont été mises à jour : IBAN {value}",
    "le transfert international a été effectué vers l'IBAN {value}",
    "l'IBAN {value} correspond au compte professionnel de l'entreprise",
    "veuillez confirmer que l'IBAN {value} est toujours valide",
)

_CLOSERS = (
    ".",
    ", comme indiqué précédemment.",
    ", à toutes fins utiles.",
    ", merci de votre compréhension.",
    ", pour votre dossier.",
    " -- n'hésitez pas à nous contacter pour toute question.",
)


def _compose_template(opener: str, core_clause: str, closer: str) -> str:
    """Combine the three independently-drawn pieces into one sentence,
    capitalizing whichever piece ends up first (the opener if present,
    otherwise the core clause).
    """
    sentence = opener + core_clause + closer
    return sentence[0].upper() + sentence[1:]


def _build_example(template: str, value: str, label: str, document_type: str) -> dict:
    """Slot `value` into `template`'s single "{value}" placeholder and
    compute its exact offset directly -- no substring search needed, unlike
    the LLM pipeline's postprocessing step, since we're the ones
    constructing the text and already know exactly where the value sits.
    """
    prefix, suffix = template.split("{value}")
    text = prefix + value + suffix
    start = len(prefix)
    end = start + len(value)
    return {
        "source_text": text,
        "privacy_mask": [{"label": label, "start": start, "end": end, "value": value}],
        "document_type": document_type,
        "composition": "mixed",
    }


def _generate_one(label: str, core_clauses: tuple[str, ...], rng: random.Random) -> dict:
    opener = rng.choice(_OPENERS)
    core_clause = rng.choice(core_clauses)
    closer = rng.choice(_CLOSERS)
    template = _compose_template(opener, core_clause, closer)

    value = generate_siret(rng) if label == "SIRET" else generate_iban(rng)
    document_type = rng.choice(DOCUMENT_TYPES)
    return _build_example(template, value, label, document_type)


def generate_topup_examples(siret_count: int, iban_count: int, rng: random.Random) -> list[dict]:
    """Generate `siret_count` SIRET examples and `iban_count` IBAN examples.

    Each example already has a real, checksum-valid value (via
    generate_siret()/generate_iban()) and correctly computed offsets --
    unlike the LLM pipeline's raw output, these need no further
    post-processing and can be merged directly into the final training file.

    Args:
        siret_count: how many SIRET examples to generate.
        iban_count: how many IBAN examples to generate.
        rng: seeded random.Random, for reproducibility.

    Returns:
        A list of records shaped like {"source_text", "privacy_mask",
        "document_type", "composition"}, SIRET examples and IBAN examples
        interleaved (shuffled together) rather than all-SIRET-then-all-IBAN,
        so the file itself doesn't introduce an obvious block-ordering
        pattern.
    """
    examples = [_generate_one("SIRET", _SIRET_CORE_CLAUSES, rng) for _ in range(siret_count)]
    examples += [_generate_one("IBAN", _IBAN_CORE_CLAUSES, rng) for _ in range(iban_count)]
    rng.shuffle(examples)
    return examples
