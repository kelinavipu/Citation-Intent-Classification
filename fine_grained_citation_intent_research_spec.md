# Fine-Grained Citation Intent Classification in Scientific Literature

## Research-Oriented Project Specification

> **Working Title:** Fine-Grained Multi-Label Citation Intent Classification in Scientific Literature Using Domain-Specific Transformers
> **Primary Model:** SciBERT
> **Benchmark:** SciCite
> **Research Direction:** Investigate whether the broad citation-intent categories commonly used in existing datasets can be expanded into a more expressive fine-grained and potentially multi-label taxonomy.
> **Potential Outputs:** Taxonomy + annotated dataset + SciBERT classifier + experimental analysis + research paper + interactive demo.

---

# 1. Project Vision

Scientific papers contain citations for many different scholarly and rhetorical purposes.
A citation may:
- provide background,
- establish theoretical foundations,
- introduce a method,
- indicate adoption of a method,
- provide supporting evidence,
- compare results,
- contradict previous findings,
- criticize previous work,
- identify limitations,
- motivate new research,
- extend previous work,
- provide a dataset or resource,
- identify the origin of an idea,
- discuss future research.

Existing citation-intent datasets such as SciCite provide useful coarse-grained categories such as:
- Background
- Method
- Result

However, these broad categories may merge several conceptually different citation functions.
For example:
"We use the architecture proposed by [12]."
and:
"Building upon the architecture proposed by [12], we extend it to multilingual data."
may both be classified broadly as METHOD, even though the second citation also expresses an extension relationship.

The purpose of this project is therefore to investigate:
Can citation intent in scientific literature be represented using a more fine-grained taxonomy, and can domain-specific transformer models such as SciBERT reliably classify these functions?

# 2. Central Research Question

### Main Research Question
How can citation intent in scientific literature be represented using a fine-grained taxonomy, and how effectively can domain-specific transformer models classify these intents?

### Supporting Research Questions
* **RQ1 — Taxonomy:** What citation-intent categories have already been proposed in existing literature? Which functions are merged, omitted, or treated differently across existing taxonomies?
* **RQ2 — Annotation:** Can human annotators reliably distinguish the proposed fine-grained citation-intent categories?
* **RQ3 — Classification:** How accurately can SciBERT classify fine-grained citation intents?
* **RQ4 — Multi-label Representation:** Can a single citation context legitimately express multiple citation intents? If so, does multi-label classification represent citation intent better than forced single-label classification?
* **RQ5 — Context:** Does additional textual context around a citation improve citation-intent classification?
* **RQ6 — Domain Adaptation:** Does SciBERT outperform a general-domain BERT model for scientific citation-intent classification?
* **RQ7 — Generalization:** Does a model trained on an existing citation-intent benchmark generalize to a newly annotated domain-specific dataset?

# 3. Critical Research Principle
**DO NOT START BY INVENTING THE FINAL TAXONOMY.**
The project must begin with a literature review. The agent should investigate citation-function taxonomies, citation-intent classification, annotation schemes, single-label vs multi-label formulations, and scientific language models like SciBERT.

Only after this investigation should the final taxonomy be selected. The taxonomy must be justified using existing literature, inter-annotator agreement, class frequency, scientific usefulness, and model learnability.

# 4. Candidate Citation-Intent Taxonomy
The following categories are hypotheses for investigation, not established final labels. The agent MUST compare them against existing literature before adopting them.

### 4.1 Contextual Functions
* **Background:** The cited work provides general background or establishes the current state of knowledge.
* **Historical / Origin:** The cited work is referenced as the origin or foundational source of an idea, method, or concept.
* **Theoretical Foundation:** The citation provides a theoretical framework, principle, or conceptual foundation.

### 4.2 Methodological Functions
* **Method Adoption:** The current work directly uses or adopts a method, algorithm, architecture, or procedure from previous work.
* **Method Description:** The citation is used to describe an existing technique.
* **Dataset / Resource:** The cited work provides a dataset, corpus, benchmark, software, tool, library, pretrained model, or resource.
* **Method Extension:** The current work explicitly builds upon, modifies, or extends a previous method.

### 4.3 Evidential Functions
* **Supporting Evidence:** The citation supports a statement, observation, or claim.
* **Result Comparison:** The cited work provides a previous result against which the current work is compared.
* **Contradictory Evidence:** The cited work reports findings that differ from or contradict the current findings.

### 4.4 Critical / Evaluative Functions
* **Criticism / Limitation:** The citation identifies a weakness, limitation, assumption, or problem in previous work.
* **Validation:** The citation is used to show that an approach, finding, or assumption has previously been validated.
* **Agreement:** The current research explicitly agrees with or aligns with previous findings.

### 4.5 Research Positioning Functions
* **Motivation:** Previous research is cited to establish the motivation for the current research.
* **Research Gap:** The citation helps establish something that existing literature has not adequately addressed.
* **Extension / Continuation:** The current work explicitly positions itself as a continuation of previous research.
* **Future Direction:** The citation is used when discussing future research possibilities.

# 5. Single-Label vs Multi-Label Design
A citation may perform multiple functions simultaneously. For example:
"Building upon the model introduced by [12], we extend it to multilingual text." (METHOD_ADOPTION, METHOD_EXTENSION)

Therefore, the project MUST experimentally investigate single-label formulation versus multi-label formulation.

# 6. Evaluation Metrics
* **Single-label:** Accuracy, Macro Precision, Macro Recall, Macro F1, Weighted F1, Per-class F1, Confusion matrix.
* **Multi-label:** Micro F1, Macro F1, Samples F1, Hamming Loss, Exact Match Ratio.
