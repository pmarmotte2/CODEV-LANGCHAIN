"""Pure rule packs: no prompts, providers, LangChain, or application imports."""
from .core import Condition, Rule

EXCEL_QUESTIONS = (
"Qui est autorise a exporter les contrats en alerte rouge?",
"Les commerciaux peuvent-ils exporter uniquement leur portefeuille ou tous les contrats?",
"Quels champs exacts doivent apparaitre dans le fichier Excel?",
"Le montant du contrat, la marge et les remises negociees doivent-ils etre visibles?",
"Quel volume maximal de contrats doit etre supporte dans un export?",
"Faut-il journaliser chaque export pour audit?",
"Le fichier exporte doit-il contenir des donnees personnelles?",
"Les contrats resilies, suspendus ou deja renouveles doivent-ils etre exclus?",
"Quel format de nommage du fichier est attendu?",
"Quels criteres d'acceptation permettront de valider la fonctionnalite en recette?",
)
def excel_export_questions():
    return tuple(Rule("excel-export-question", (Condition("request", {"topic": "excel-export"}),), (("question", {"text": q}),), "Excel export coverage") for q in EXCEL_QUESTIONS)

def persona_rules(persona: str):
    focus = {"commercial": "commercial-scope", "responsable": "authorization", "developpeur": "technical-acceptance"}.get(persona, persona)
    return (Rule(f"persona-{persona}", (Condition("request", {"topic": "excel-export"}),), (("focus", {"persona": persona, "area": focus}),)),)
