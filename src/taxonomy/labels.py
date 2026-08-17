# Fine-Grained Citation Intent Taxonomy definition

TAXONOMY = {
    "CONTEXT": {
        "description": "Citations providing background, history, or theoretical foundation.",
        "subcategories": {
            "BACKGROUND": "The cited work provides general background or establishes the current state of knowledge.",
            "HISTORICAL_ORIGIN": "The cited work is referenced as the original or foundational source of an idea or concept.",
            "THEORETICAL_FOUNDATION": "The cited work provides the theoretical framework, principle, or conceptual foundation."
        }
    },
    "METHOD": {
        "description": "Citations referencing techniques, processes, or experimental resources.",
        "subcategories": {
            "METHOD_ADOPTION": "The current work directly uses or adopts a method, algorithm, or architecture from the cited work.",
            "METHOD_DESCRIPTION": "The citation is used to describe an existing technique or approach.",
            "METHOD_EXTENSION": "The current work explicitly builds upon, modifies, or extends a previous method.",
            "DATASET_RESOURCE": "The cited work provides a dataset, corpus, benchmark, software, library, or model checkpoint."
        }
    },
    "EVIDENCE": {
        "description": "Citations supporting claims or comparing experimental outcomes.",
        "subcategories": {
            "SUPPORTING_EVIDENCE": "The citation supports a statement, observation, or claim in the current work.",
            "CONTRADICTORY_EVIDENCE": "The cited work reports findings that differ from or contradict the current findings.",
            "RESULT_COMPARISON": "The cited work provides previous results against which the current work is compared."
        }
    },
    "EVALUATION": {
        "description": "Citations evaluating, agreeing with, or criticizing previous work.",
        "subcategories": {
            "AGREEMENT": "The current research explicitly agrees with or aligns with findings reported in the cited work.",
            "CRITICISM_LIMITATION": "The citation identifies a weakness, limitation, assumption, or problem in the cited work."
        }
    },
    "RESEARCH_POSITIONING": {
        "description": "Citations positioning the current research within the literature.",
        "subcategories": {
            "MOTIVATION": "Previous research is cited to establish the motivation for the current research.",
            "RESEARCH_GAP": "The citation helps establish something that existing literature has not adequately addressed.",
            "FUTURE_DIRECTION": "The citation is used when discussing future research possibilities or extensions."
        }
    }
}

# Flattened list of all 15 subcategories
FINE_GRAINED_LABELS = []
for category, details in TAXONOMY.items():
    FINE_GRAINED_LABELS.extend(details["subcategories"].keys())

FINE_GRAINED_LABEL_MAP = {label: i for i, label in enumerate(FINE_GRAINED_LABELS)}
INV_FINE_GRAINED_LABEL_MAP = {i: label for i, label in enumerate(FINE_GRAINED_LABELS)}
