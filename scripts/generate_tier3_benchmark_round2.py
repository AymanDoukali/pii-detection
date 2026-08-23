"""Hand-authored generator for Tier 3 eval-benchmark candidates, round 2.

Round 2 = document_type "courrier_administratif" (administrative letters:
CAF/CPAM notifications, mairie correspondence, préfecture letters, employer
attestations, school/university admin letters), 100 candidates split evenly
between the two TIER3 pattern types finalized in D011/D012:
`relational_pii` (50) and `quasi_identifier` (50).

Same approach as round 1 (see generate_tier3_benchmark_round1.py): each
candidate is authored as (pattern_type, text, span); `str.index` computes the
offset and asserts the span occurs exactly once, so annotation can't be
ambiguous. Output appends to data/benchmark/tier3_candidates.jsonl (round 1
already wrote 70 rows there).
"""

import json
from pathlib import Path

OUTPUT_PATH = Path("data/benchmark/tier3_candidates.jsonl")
DOCUMENT_TYPE = "courrier_administratif"

# Each tuple: (pattern_type, source_text, span_value)
CANDIDATES: list[tuple[str, str, str]] = [
    # --- relational_pii (50) ---
    ("relational_pii", "La Caisse d'Allocations Familiales informe que le dossier de la tutrice légale de l'enfant a bien été enregistré.", "la tutrice légale de l'enfant"),
    ("relational_pii", "Suite à votre demande, le certificat de scolarité a été délivré au nom du fils cadet de l'allocataire.", "du fils cadet de l'allocataire"),
    ("relational_pii", "La mairie confirme que la procuration a été établie au bénéfice du gendre du demandeur, dûment mandaté.", "du gendre du demandeur"),
    ("relational_pii", "Le service des cartes grises signale que le véhicule est désormais immatriculé au nom de la belle-fille du titulaire précédent.", "de la belle-fille du titulaire précédent"),
    ("relational_pii", "La préfecture accuse réception du dossier déposé par le curateur du majeur protégé concerné.", "le curateur du majeur protégé concerné"),
    ("relational_pii", "Le centre des impôts confirme que la déclaration a été co-signée par l'époux de la contribuable.", "l'époux de la contribuable"),
    ("relational_pii", "La caisse de retraite informe que la pension de réversion revient à la seconde épouse du défunt.", "la seconde épouse du défunt"),
    ("relational_pii", "L'établissement scolaire confirme l'inscription de la petite-fille du signataire pour la rentrée prochaine.", "de la petite-fille du signataire"),
    ("relational_pii", "Le tribunal d'instance notifie que le tuteur familial du bénéficiaire a été convoqué pour l'audience du 14 mars.", "le tuteur familial du bénéficiaire"),
    ("relational_pii", "La sécurité sociale confirme la prise en charge de l'ayant droit, en l'occurrence le beau-fils de l'assuré.", "le beau-fils de l'assuré"),
    ("relational_pii", "Le service des naturalisations informe que le dossier du filleul du demandeur a été transmis pour instruction.", "du filleul du demandeur"),
    ("relational_pii", "La CPAM notifie que l'attestation de droits a été établie au nom de la demi-sœur de l'assurée.", "la demi-sœur de l'assurée"),
    ("relational_pii", "Le notaire confirme que la succession bénéficie en partie à l'oncle maternel du défunt.", "l'oncle maternel du défunt"),
    ("relational_pii", "La caisse d'assurance maladie informe que le certificat médical a été signé par le beau-père de la patiente.", "le beau-père de la patiente"),
    ("relational_pii", "Le service des étrangers de la préfecture confirme que le regroupement familial concerne la belle-mère du demandeur.", "la belle-mère du demandeur"),
    ("relational_pii", "La commission de surendettement notifie que le dossier a été déposé conjointement avec l'ex-conjoint du débiteur.", "l'ex-conjoint du débiteur"),
    ("relational_pii", "Le rectorat confirme que la demande de bourse concerne le second enfant de la famille monoparentale déclarante.", "le second enfant de la famille monoparentale déclarante"),
    ("relational_pii", "La caisse d'allocations familiales informe que l'enquête sociale a été menée par la marraine désignée de l'enfant.", "la marraine désignée de l'enfant"),
    ("relational_pii", "Le service de l'état civil confirme la reconnaissance de paternité déposée par le père biologique de l'enfant.", "le père biologique de l'enfant"),
    ("relational_pii", "Le tribunal confirme que la garde alternée a été accordée au bénéfice du beau-frère du parent défaillant.", "du beau-frère du parent défaillant"),
    ("relational_pii", "La mairie informe que le livret de famille a été mis à jour suite au mariage de la fille aînée du couple.", "de la fille aînée du couple"),
    ("relational_pii", "La caisse de retraite complémentaire confirme le versement du capital décès à l'arrière-petite-fille du cotisant.", "l'arrière-petite-fille du cotisant"),
    ("relational_pii", "Le service des pensions alimentaires notifie une révision du montant dû par le père de l'enfant à charge.", "le père de l'enfant à charge"),
    ("relational_pii", "La préfecture confirme que le visa de long séjour a été accordé au conjoint du travailleur détaché.", "conjoint du travailleur détaché"),
    ("relational_pii", "L'administration fiscale informe que le rescrit a été demandé par le mandataire successoral, cousin germain du défunt.", "cousin germain du défunt"),
    ("relational_pii", "Le service social départemental confirme la mise en place d'une mesure de protection au bénéfice de la nièce isolée du foyer.", "de la nièce isolée du foyer"),
    ("relational_pii", "La caisse d'allocations familiales informe que le droit à l'allocation de rentrée concerne le fils unique de l'allocataire.", "le fils unique de l'allocataire"),
    ("relational_pii", "Le greffe du tribunal confirme la désignation du grand-père maternel comme tiers de confiance dans cette procédure.", "du grand-père maternel"),
    ("relational_pii", "La mission locale confirme l'inscription au dispositif d'insertion du demi-frère du bénéficiaire principal.", "du demi-frère du bénéficiaire principal"),
    ("relational_pii", "Le service des cartes d'identité informe que la demande a été déposée par la sœur jumelle de la titulaire.", "la sœur jumelle de la titulaire"),
    ("relational_pii", "La caisse primaire confirme l'ouverture de droits pour l'enfant recueilli par la marraine de cœur de la famille.", "la marraine de cœur de la famille"),
    ("relational_pii", "Le service des successions notifie que l'héritage revient en indivision à l'arrière-grand-mère survivante.", "l'arrière-grand-mère survivante"),
    ("relational_pii", "La préfecture confirme que le certificat d'hébergement a été établi au nom du beau-fils de l'hébergeant.", "du beau-fils de l'hébergeant"),
    ("relational_pii", "Le service des bourses universitaires informe que le dossier concerne la fille cadette de l'étudiant boursier.", "la fille cadette de l'étudiant boursier"),
    ("relational_pii", "La mairie confirme la délivrance du livret de famille actualisé suite à l'adoption simple par la tante paternelle.", "par la tante paternelle"),
    ("relational_pii", "Le service des aides au logement notifie que la caution a été apportée par le parrain professionnel du locataire.", "le parrain professionnel du locataire"),
    ("relational_pii", "La commission départementale confirme que la demande de RSA a été déposée par le compagnon de la mère isolée.", "le compagnon de la mère isolée"),
    ("relational_pii", "Le service pénitentiaire d'insertion informe que le parloir a été accordé à la compagne du détenu concerné.", "la compagne du détenu concerné"),
    ("relational_pii", "La caisse d'assurance retraite confirme la réversion partielle au profit du beau-fils recueilli du cotisant.", "du beau-fils recueilli du cotisant"),
    ("relational_pii", "Le service des naturalisations notifie que l'entretien d'assimilation concerne également la belle-sœur du demandeur.", "la belle-sœur du demandeur"),
    ("relational_pii", "La mairie confirme l'inscription sur les listes électorales du petit-fils récemment majeur du signataire.", "du petit-fils récemment majeur du signataire"),
    ("relational_pii", "Le service de l'aide sociale à l'enfance informe que le placement concerne la filleule du référent éducatif.", "la filleule du référent éducatif"),
    ("relational_pii", "La caisse d'allocations familiales confirme que l'allocation adulte handicapé bénéficie au frère cadet du foyer déclarant.", "au frère cadet du foyer déclarant"),
    ("relational_pii", "Le service des successions notifie l'ouverture d'un legs particulier en faveur du filleul testamentaire du défunt.", "du filleul testamentaire du défunt"),
    ("relational_pii", "La préfecture confirme que la demande de titre de séjour vie privée et familiale concerne le beau-père âgé du demandeur.", "le beau-père âgé du demandeur"),
    ("relational_pii", "Le tribunal des affaires familiales notifie la fixation d'un droit de visite au bénéfice du grand-oncle maternel.", "du grand-oncle maternel"),
    ("relational_pii", "La caisse primaire d'assurance maladie confirme la prise en charge à cent pour cent de la fille handicapée de l'assuré.", "de la fille handicapée de l'assuré"),
    ("relational_pii", "Le service des cartes grises informe que le certificat de cession a été signé par le neveu mandataire du vendeur.", "le neveu mandataire du vendeur"),
    ("relational_pii", "La mission d'accompagnement confirme le suivi social du fils adoptif de la famille d'accueil désignée.", "du fils adoptif de la famille d'accueil désignée"),
    ("relational_pii", "Le service des pensions confirme que la demande de réversion a été déposée par le partenaire pacsé du défunt.", "le partenaire pacsé du défunt"),

    # --- quasi_identifier (50) ---
    ("quasi_identifier", "Le service instructeur note que le demandeur est le seul exploitant agricole de la commune à avoir déposé un dossier PAC cette année.", "le seul exploitant agricole de la commune à avoir déposé un dossier PAC cette année"),
    ("quasi_identifier", "La CPAM ne recense qu'un seul bénéficiaire du dispositif ALD dans ce quartier prioritaire, ce qui facilite le suivi du dossier.", "qu'un seul bénéficiaire du dispositif ALD dans ce quartier prioritaire"),
    ("quasi_identifier", "La préfecture précise qu'aucun autre ressortissant de cette nationalité n'a déposé de demande de visa cette semaine dans le département.", "aucun autre ressortissant de cette nationalité n'a déposé de demande de visa cette semaine dans le département"),
    ("quasi_identifier", "Le service des cartes professionnelles relève que le titulaire est le seul rémouleur ambulant encore déclaré dans l'ensemble du canton.", "le seul rémouleur ambulant encore déclaré dans l'ensemble du canton"),
    ("quasi_identifier", "Le rectorat confirme que le boursier échelon 7 est le seul élève de l'établissement dans cette tranche de revenus.", "le seul élève de l'établissement dans cette tranche de revenus"),
    ("quasi_identifier", "Titulaire d'une pension d'invalidité de catégorie 3 depuis plus de vingt ans, l'assuré reste suivi par le même médecin-conseil.", "Titulaire d'une pension d'invalidité de catégorie 3 depuis plus de vingt ans, l'assuré"),
    ("quasi_identifier", "La mairie signale qu'un seul administré du village a sollicité un permis de construire agricole cette année.", "qu'un seul administré du village a sollicité un permis de construire agricole cette année"),
    ("quasi_identifier", "Le service des cartes grises note que le véhicule appartient au dernier artisan taxi encore en activité dans le canton.", "au dernier artisan taxi encore en activité dans le canton"),
    ("quasi_identifier", "La commission de surendettement observe que le dossier concerne le seul commerçant du marché couvert ayant déposé une demande cette année.", "le seul commerçant du marché couvert ayant déposé une demande cette année"),
    ("quasi_identifier", "Ancien maire de la commune pendant dix-huit ans, le demandeur bénéficie d'une indemnité de fin de mandat.", "Ancien maire de la commune pendant dix-huit ans, le demandeur"),
    ("quasi_identifier", "Le service des naturalisations relève que le dossier concerne l'unique candidat originaire de ce village frontalier cette année.", "l'unique candidat originaire de ce village frontalier cette année"),
    ("quasi_identifier", "Aucun autre allocataire du secteur ne perçoit l'allocation adulte handicapé combinée à une pension d'invalidité militaire.", "Aucun autre allocataire du secteur ne perçoit l'allocation adulte handicapé combinée à une pension d'invalidité militaire"),
    ("quasi_identifier", "Le tribunal note que le requérant est le seul propriétaire indivis du moulin classé monument historique de la commune.", "le seul propriétaire indivis du moulin classé monument historique de la commune"),
    ("quasi_identifier", "Doyenne du village à cent trois ans, la bénéficiaire perçoit toujours sa pension de réversion sans interruption.", "Doyenne du village à cent trois ans, la bénéficiaire"),
    ("quasi_identifier", "Le service des bourses relève qu'un seul étudiant du département poursuit ce cursus rare à l'étranger cette année.", "qu'un seul étudiant du département poursuit ce cursus rare à l'étranger cette année"),
    ("quasi_identifier", "La caisse de retraite agricole note que l'assuré est le dernier exploitant de la vallée à avoir cotisé au régime spécial d'avant 1970.", "le dernier exploitant de la vallée à avoir cotisé au régime spécial d'avant 1970"),
    ("quasi_identifier", "Le service des successions signale que l'héritier est le seul descendant connu du fondateur de la manufacture locale.", "le seul descendant connu du fondateur de la manufacture locale"),
    ("quasi_identifier", "Ancien champion olympique reconverti dans l'artisanat, le demandeur sollicite une aide à la création d'entreprise.", "Ancien champion olympique reconverti dans l'artisanat, le demandeur"),
    ("quasi_identifier", "Le service de l'aide sociale note que l'usager est le seul résident du foyer à bénéficier d'un accompagnement en langue des signes.", "le seul résident du foyer à bénéficier d'un accompagnement en langue des signes"),
    ("quasi_identifier", "La préfecture relève que le demandeur est l'unique détenteur d'une licence de chasse au faucon dans le département.", "l'unique détenteur d'une licence de chasse au faucon dans le département"),
    ("quasi_identifier", "Le service des cartes professionnelles note que le titulaire est le seul guide de haute montagne certifié résidant dans la vallée.", "le seul guide de haute montagne certifié résidant dans la vallée"),
    ("quasi_identifier", "Aucun autre foyer du hameau ne remplit les conditions de ressources pour cette aide exceptionnelle au chauffage.", "Aucun autre foyer du hameau ne remplit les conditions de ressources pour cette aide exceptionnelle au chauffage"),
    ("quasi_identifier", "Titulaire de la médaille de la famille française pour douze enfants, la demanderesse sollicite une révision de sa pension.", "Titulaire de la médaille de la famille française pour douze enfants, la demanderesse"),
    ("quasi_identifier", "Le service des naturalisations note que le dossier concerne le seul apatride recensé dans l'arrondissement cette année.", "le seul apatride recensé dans l'arrondissement cette année"),
    ("quasi_identifier", "La mairie signale que le pétitionnaire est le seul viticulteur du coteau classé à avoir sollicité cette dérogation.", "le seul viticulteur du coteau classé à avoir sollicité cette dérogation"),
    ("quasi_identifier", "Le tribunal de commerce relève que le débiteur est l'unique repreneur potentiel de l'ancienne fonderie du village.", "l'unique repreneur potentiel de l'ancienne fonderie du village"),
    ("quasi_identifier", "Ancien résistant décoré, le demandeur perçoit une pension spécifique liée à son statut reconnu par l'office national.", "Ancien résistant décoré, le demandeur"),
    ("quasi_identifier", "Le service des cartes grises relève qu'un seul propriétaire de la commune possède encore un véhicule de collection immatriculé avant 1960.", "qu'un seul propriétaire de la commune possède encore un véhicule de collection immatriculé avant 1960"),
    ("quasi_identifier", "La caisse d'allocations familiales note que le foyer est le seul du quartier composé de sept enfants à charge simultanément.", "le seul du quartier composé de sept enfants à charge simultanément"),
    ("quasi_identifier", "Le service des successions signale que l'héritier réside à l'étranger depuis quarante ans et n'a jamais été recensé localement.", "réside à l'étranger depuis quarante ans et n'a jamais été recensé localement"),
    ("quasi_identifier", "Titulaire d'un brevet d'invention déposé sous son seul nom en 1978, le demandeur perçoit encore des redevances résiduelles.", "Titulaire d'un brevet d'invention déposé sous son seul nom en 1978, le demandeur"),
    ("quasi_identifier", "Le rectorat note que l'élève est le seul inscrit en filière bilingue régionale de tout le bassin scolaire cette année.", "le seul inscrit en filière bilingue régionale de tout le bassin scolaire cette année"),
    ("quasi_identifier", "La préfecture relève que le demandeur est le dernier titulaire connu d'un port d'arme historique de collection dans le canton.", "le dernier titulaire connu d'un port d'arme historique de collection dans le canton"),
    ("quasi_identifier", "Le service social note que l'usager est le seul bénéficiaire du dispositif d'insertion par le sport de haut niveau du département.", "le seul bénéficiaire du dispositif d'insertion par le sport de haut niveau du département"),
    ("quasi_identifier", "Ancienne institutrice du village pendant plus de trente ans, la demanderesse est connue de l'ensemble des administrés.", "Ancienne institutrice du village pendant plus de trente ans, la demanderesse"),
    ("quasi_identifier", "Le service des pensions relève que l'assuré est le dernier ancien mineur de fond encore vivant affilié à la caisse régionale.", "le dernier ancien mineur de fond encore vivant affilié à la caisse régionale"),
    ("quasi_identifier", "La mairie note que le pétitionnaire est le seul propriétaire du lavoir communal classé à avoir sollicité une subvention de restauration.", "le seul propriétaire du lavoir communal classé à avoir sollicité une subvention de restauration"),
    ("quasi_identifier", "Le service des naturalisations relève qu'un seul demandeur du canton maîtrise la langue rare requise pour le poste diplomatique visé.", "qu'un seul demandeur du canton maîtrise la langue rare requise pour le poste diplomatique visé"),
    ("quasi_identifier", "Aucun autre habitant du lotissement ne dispose d'une servitude de passage enregistrée depuis plus d'un siècle.", "Aucun autre habitant du lotissement ne dispose d'une servitude de passage enregistrée depuis plus d'un siècle"),
    ("quasi_identifier", "Titulaire du brevet de pilote d'ULM le plus ancien du département, le demandeur sollicite le renouvellement de sa licence.", "Titulaire du brevet de pilote d'ULM le plus ancien du département, le demandeur"),
    ("quasi_identifier", "Le service des cartes professionnelles note que le titulaire est le seul maréchal-ferrant encore enregistré dans l'arrondissement.", "le seul maréchal-ferrant encore enregistré dans l'arrondissement"),
    ("quasi_identifier", "La caisse de retraite note que l'assurée est la dernière survivante d'une fratrie de onze enfants nés dans la commune.", "la dernière survivante d'une fratrie de onze enfants nés dans la commune"),
    ("quasi_identifier", "Le tribunal relève que le témoin cité est le seul habitant du hameau à avoir été présent lors des faits en question.", "le seul habitant du hameau à avoir été présent lors des faits en question"),
    ("quasi_identifier", "Ancien gardien de phare, le demandeur sollicite la reconnaissance d'une maladie professionnelle rare liée à son ancien poste.", "Ancien gardien de phare, le demandeur"),
    ("quasi_identifier", "Le service des successions signale que l'héritage concerne le seul atelier de tissage artisanal encore en activité de la région.", "le seul atelier de tissage artisanal encore en activité de la région"),
    ("quasi_identifier", "La préfecture note qu'un seul détenteur de titre de séjour du secteur travaille dans ce métier reconnu en tension.", "qu'un seul détenteur de titre de séjour du secteur travaille dans ce métier reconnu en tension"),
    ("quasi_identifier", "Le service des bourses relève que l'étudiant est le seul boursier de l'échelon maximal inscrit dans cette filière d'excellence du département.", "le seul boursier de l'échelon maximal inscrit dans cette filière d'excellence du département"),
    ("quasi_identifier", "Titulaire d'une distinction régionale d'artisan d'art, la demanderesse est la seule à maîtriser cette technique de restauration dans la région.", "Titulaire d'une distinction régionale d'artisan d'art, la demanderesse"),
    ("quasi_identifier", "Le service de l'aide sociale note que l'usager est le seul résident du foyer d'accueil né hors du territoire national avant 1945.", "le seul résident du foyer d'accueil né hors du territoire national avant 1945"),
    ("quasi_identifier", "La mairie signale que le pétitionnaire est l'unique héritier reconnu de la dernière ferme fortifiée encore debout de la commune.", "l'unique héritier reconnu de la dernière ferme fortifiée encore debout de la commune"),
]


def build_rows() -> list[dict]:
    """Turn each (pattern_type, text, span) tuple into a schema-conformant row.

    Same offset-verification approach as round 1: `str.index` locates the
    span, and the row is rejected if the span isn't a unique substring of
    its own text.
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
    """Validate all candidates and append them to the benchmark JSONL file."""
    rows = build_rows()
    if len(rows) != 100:
        raise ValueError(f"expected 100 candidates (50 relational_pii + 50 quasi_identifier), got {len(rows)}")
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Wrote {len(rows)} rows to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
