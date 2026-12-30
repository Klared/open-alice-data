# Methodology: how the open-alice data is built

The open-alice map presents quantum research in the Nordic and Baltic countries. This work explains how the papers and researchers behind the map are selected, how the quality of that selection was assessed, why the counts change between updates, and the strengths and limitations of our approach.

Papers enter the corpus in two ways. Most are admitted by rules based on their OpenAlex topics and keywords, with weaker matches also required to contain a quantum term. The rest are admitted by two steps that pass for each paper: the rescue pass, which re-examines papers the rules excluded, and the SweMetrics search, which finds papers the OpenAlex search missed. In both steps, a classifier estimates from the title and abstract how likely a paper is to be core quantum research, and a language model decides the cases where the classifier is uncertain.

The main strength of our approach is this individual check. When a second language model labelled samples of the papers admitted by the rescue pass, without knowing how they had been admitted, it judged about 83% to be core quantum research. Figure 1 shows this share for every admission route.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/core_share_by_route_dark.svg">
  <img src="figures/core_share_by_route.svg" width="800" alt="Dot plot of the share of papers that Haiku 5.5 labelled core quantum research, by admission route, with 95% intervals. Rules alone: 83,732 papers, about 41%, plus or minus 6 points. Rescue pass: classifier, 2,071 papers, 87% (79–92%); Eikos 0.70 or more, 584 papers, 91% (84–95%); Eikos 0.50 to 0.70, 1,199 papers, 73% (64–81%). SweMetrics search, first run: classifier on OpenAlex, 483 papers, 68% (52–80%); Eikos on OpenAlex, 444 papers, 55% (40–69%); Swepub missed by OpenAlex, 506 papers, 88% (74–95%); Swepub only, 1,011 papers, 88% (74–95%).">
</picture>

**Figure 1.** Share of papers that are core quantum research, by admission route. Each dot indicates the proportion of papers classified as CORE by the second language model, without knowledge of their selection route, and the corresponding line shows the 95% confidence interval. The number on the left indicates how many papers were admitted through each route. The top row represents the rule-based selection, which involves no individual paper assessment. Its estimates are based on the 300 audit papers from Section 5 that are included in the current corpus, weighted by group size. The remaining rows correspond to the rescue pass (samples of 100 papers; Section 3.2) and the SweMetrics search (samples of 40 papers; Section 3.3). “Classifier” and “Eikos” indicate the criterion used for admission: the classifier score or a CORE judgement by Eikos, the pipeline’s language model. The associated numbers indicate the admission thresholds. The SweMetrics results correspond to the initial run, after which the thresholds for its two OpenAlex routes were increased to a classifier score of 0.85 and an Eikos probability of 0.70, respectively (Section 3.3).

## 1. Overview

The pipeline uses OpenAlex, an open database of research publications, as its primary data source. A set of rules identifies quantum-related papers, followed by a rescue pass that reassesses excluded publications. A broader search using SweMetrics and Swepub, the Swedish national publication index, captures additional papers missed by the OpenAlex search. The resulting corpus provides the basis for all researchers, topics and publication counts displayed on the map (Figure 2).

```mermaid
flowchart TD
    OA[("OpenAlex")] --> RULES["Rule-based selection<br/>205,464 candidates"]
    RULES -->|"83,732 admitted"| CORPUS["Quantum corpus"]
    RULES -->|"excluded by the content rule"| RESCUE["Rescue pass"]
    RESCUE -->|"3,890 rescued"| CORPUS
    SM[("SweMetrics:<br/>OpenAlex copy and Swepub")] --> WIDE["Wider text search<br/>and the same kind of check"]
    WIDE -->|"admitted"| CORPUS
    CORPUS --> PEOPLE["Researchers, topics,<br/>domains and patents"]
    PEOPLE --> DEDUP["Duplicate author<br/>records fused"]
    DEDUP --> OPTOUT["Opt-outs removed"]
    OPTOUT --> MAP["open-alice map"]
    classDef source fill:#ddf4ff,stroke:#0969da,color:#1f2328
    classDef check fill:#fff8c5,stroke:#d4a72c,color:#1f2328
    classDef corpus fill:#dafbe1,stroke:#2da44e,color:#1f2328
    classDef out fill:#fbefff,stroke:#8250df,color:#1f2328
    class OA,SM source
    class RULES,RESCUE,WIDE check
    class CORPUS corpus
    class MAP out
```

**Figure 2.** The pipeline, from the two data sources to the published map.

## 2. What counts as quantum research

Throughout this work, papers are classified into three categories based on their titles and abstracts:

- **CORE**: quantum physics or quantum technology is the central subject of the research.
- **PERIPHERAL**: quantum concepts, methods or technologies are used as tools to address research questions outside the core scope of quantum physics or quantum technology, rather than being the primary subject of investigation. For example, quantum chemistry or quantum dots used as nanomaterials.
- **NOT**: not quantum research.

Three language models assign the labels by following a written rubric:

- **Eikos-4B**: a locally deployed language model fine-tuned from Qwen3.5-4B for decision-making tasks, also referred to as a Decision Model. It serves as the pipeline's primary classification model and assigns a probability to each of the three labels. The Eikos probability reported in Sections 3.2 and 3.3 refers specifically to the probability of the CORE label.
- **Haiku 5.5**: a commercial general-purpose language model, used as an independent check on Eikos. It labels the 500 audit papers (section 5) and samples of the papers admitted by the rescue pass and the SweMetrics search (sections 3.2 and 3.3).
- **Sonnet 5.5**: a larger commercial language model, used to check Haiku's labels on 50 of the audit papers (section 5).

## 3. How the data is built

### 3.1 Rule-based selection

The corpus covers papers published 1950–2026 with at least one author affiliated with an institution in Sweden, Norway, Denmark, Iceland, Finland, Estonia, Latvia or Lithuania. Selection process relies exclusively on publication metadata (titles, abstracts, topics and keywords), without examining the full text.

An initial search using 60 OpenAlex topics and 676 keywords derived from explicitly quantum topics yields 205,464 candidate records. A record is admitted directly if it is associated with an explicitly quantum topic or a high-confidence keyword. Weaker matches must satisfy an additional requirement, referred to as the _content rule_: the presence of at least one quantum-related term from a predefined list of 25 word patterns (e.g., *quantum*, *qubit* or *entangl\**). For lower-confidence keywords, the term must appear in the title, whereas for broader topics, it may appear in the title, abstract or OpenAlex keywords. Non-English records and records that are not papers
(datasets, errata, editorials) are excluded.

The rules admit **83,732 papers**. Of the 121,732 excluded records, 105,615 failed only the content rule. The remaining papers are excluded based on language, work type or their classification within the Social Sciences by OpenAlex.

### 3.2 Rescue pass

The rescue pass was introduced in response to changes in OpenAlex's keyword assignment methodology. Broad terms such as "Quantum mechanics" were replaced by more paper-specific phrases, such as "effective Hamiltonian". Of the 13,709 papers admitted in the previous build but retrieved and excluded in the current one, 73% (10,007 papers) contained a qualifying quantum term exclusively in their previously assigned keywords. As a result, relevant papers such as _Josephson scanning tunneling microscopy_ no longer satisfy the selection rules. In the audit (Section 5), Haiku classified approximately a quarter of these excluded papers as CORE (22 of 85 sampled papers).

The rescue pass addresses this limitation by assessing the semantic content of each paper rather than relying on explicit word matches. Its objective is to recover only CORE papers. The procedure consists of five steps:

1. **Pool**. The pool comprises 70,191 papers excluded solely by the content rule and containing an abstract of at least 200 characters. The remaining 35,424 papers stay excluded because they provide insufficient text for reliable classification.
2. **Embeddings.** A text embedding model (bge-large-en-v1.5) converts the title and abstract  of each paper into a numerical vector representing its semantic content. Papers on similar research subjects have higher cosine similarity between their embeddings.
3. **Labelled sample.**  Eikos classifies 4,000 papers from the candidate pool: 2,000 selected randomly and 2,000 selected based on the presence of quantum-related vocabulary. The second group increases the representation of CORE papers in the training data. Sample weights account for this bias, while population estimates are based exclusively on the random sample. According to Eikos's classifications, an estimated 6.2% of the pool consists of CORE papers, corresponding to approximately 4,350 publications (95% confidence interval: ±740 papers).
4. **Classifier.** A logistic regression is trained on the labelled sample to estimate the probability that a paper belongs to the CORE category based on its embedding. Evaluation on held-out papers yields an AUC of 0.961, using Eikos's classifications as the reference labels.
5. **Admission decision.** The trained classifier assigns a score to every paper in the candidate pool. This score determines the subsequent assessment and admission route (Figure 3).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/rescue_decision_dark.svg">
  <img src="figures/rescue_decision.svg" width="800" alt="Flow diagram of the rescue pass. Of 70,191 excluded papers with an abstract, 2,071 with a classifier score of 0.71 or more are admitted, 54,422 below 0.04 are dropped, and 13,698 in between form an uncertain band. In the band, 7,101 papers without an Eikos label are excluded. Of the 6,597 with one, 1,819 with an Eikos probability of 0.50 or more are admitted and 4,778 are excluded.">
</picture>

**Figure 3.** The rescue pass's decision rule, with the number of papers at each step.

The upper threshold of 0.71 is the lowest classifier score that achieves a precision of at least 90% on the held-out data, using Eikos's labels as the reference (91% across 46 papers). The lower threshold of 0.04 retains 95% of CORE papers above it. The 13,698 papers falling between these thresholds constitute an uncertainty band. Of these, the 6,000 papers with classifier scores closest to 0.5, where classification uncertainty is highest, are submitted to Eikos for individual assessment. A further 597 papers already have Eikos labels from the labelled sample.

In total, 3,890 papers were rescued, expanding the corpus from 83,732 to 87,622 papers. To independently assess the quality of the rescued papers, Haiku classifies a random sample of 100 admitted papers per route, without knowledge of their admission criterion.

| Route | Admitted | CORE (95% interval) | NOT |
| --- | ---: | ---: | ---: |
| Classifier, score ≥ 0.71 | 2,071 | 87% (79–92%) | 4% |
| Eikos CORE, probability ≥ 0.70 | 584 | 91% (84–95%) | 0% |
| Eikos CORE, probability 0.50–0.70 | 1,199 | 73% (64–81%) | 2% |

The two Eikos rows correspond to papers submitted for individual assessment within the uncertainty band. An additional 36 papers are admitted using existing Eikos labels from the labelled sample.

Weighting the results by the number of papers admitted through each route, approximately 83% of the rescued papers are classified as CORE and 3% as NOT by Haiku. The estimated recall is approximately 75%, although this estimate carries substantial uncertainty. In particular, it combines assessments from two different language models: Haiku's estimated CORE proportion among the admitted papers and Eikos's estimate of 4,350 CORE papers in the candidate pool.

### 3.3 SweMetrics and Swepub

The rule-based selection is limited to papers that OpenAlex associates with both a quantum-related topic or keyword and a Nordic or Baltic country. SweMetrics, a database service that maintains full copies of OpenAlex and Swepub, enables a broader search by identifying papers whose titles, abstracts or keywords match at least one of the 25 word patterns defined in the content rule. The search covers three groups of publications:

- OpenAlex papers with Nordic or Baltic authors.
- Swepub papers whose corresponding OpenAlex records lack the relevant country affiliation or quantum-related term.
- Swepub papers without a corresponding OpenAlex record.

The initial search identifies 22,909 additional candidate papers. These are assessed using the same methodology as the rescue pass explained in Section 3.2.

| Route | Admitted | CORE (95% interval) |
| --- | ---: | ---: |
| Classifier, OpenAlex search | 483 | 68% (52–80%) |
| Eikos, OpenAlex search | 444 | 55% (40–69%) |
| Swepub, missed by the OpenAlex search | 506 | 88% (74–95%) |
| Swepub only | 1,011 | 88% (74–95%) |

The table presents the results of the initial run. Given the relatively low proportions of CORE papers admitted through the two OpenAlex routes (68% and 55%), their admission thresholds were subsequently increased to a minimum classifier score of 0.85 and a minimum Eikos CORE probability of 0.70, respectively. The thresholds for the Swepub routes remained unchanged. Based on two control samples of rejected papers, recall is estimated at approximately two thirds, although this estimate carries substantial uncertainty.

Papers found exclusively in Swepub have no corresponding OpenAlex record, therefore they are not shown on the map until their authors can be linked to researchers. The search is repeated weekly to incorporate newly indexed publications.

### 3.4 From papers to researchers

- **Researchers.** Authors with at least four quantum papers at one of the 53 tracked institutions receive a researcher profile with publication counts, an h-index and two map axes. The first axis, *quantum share*, measures the proportion of their research output that is quantum. The second, *builder/thinker*, ranges from applied to theoretical research, scored using word lists applied to titles and abstracts. Both axes are rule-based and use no language model.
- **Domains.** Each paper is scored against three application domains (computing, communication and sensing) and an "other" category by comparing its embedding with reference descriptions. Institution and country statistics assign each paper to the closest of the three application domains. Researcher profiles also report the “other” share.
- **Duplicate authors.** OpenAlex sometimes represents the same researcher through multiple author records. Records sharing a surname are compared by name, publication years, affiliations, topics and keywords. They are merged when shared co-authors account for at least 15% of their combined co-authors. Records with different ORCIDs are never merged.
- **Patents.** The European Patent Office database is searched by researcher name. Patents are retained when an inventor has a Swedish address or the applicant matches the researcher's institution.
- **Opt-outs.** Researchers can request removal from the platform under the GDPR. Their map representation, profile, collaboration entry and publication list are removed. Their papers remain in aggregate statistics, and their names remain on co-authored papers and in other researchers' top co-author lists. Removal uses OpenAlex IDs or ORCIDs, never names. Deployment of the tool is blocked if a removed researcher's ORCID is still present.

### 3.5 Author metadata refresh and author-anchored search

**Problem.** OpenAlex has merged some author profiles since our corpus was first fetched, while our data kept the old author IDs. For example, OpenAlex lists 353 works for R. Abreu (A5107827756), while our data showed fewer.

**Metadata refresh.** Researcher profiles are refreshed from the SweMetrics mirror of OpenAlex: the real OpenAlex work total, the last known institution and a refreshed h-index (only 16% of the old cached h-index values matched the current snapshot). The institution and country used by the maps are left unchanged, and scores derived from the old total, such as *quantum share* and the map position, are not recomputed.

**Author-anchored search.** For the 4,990 researchers whose stored total differs from OpenAlex's by more than 10%, the quantum term patterns were run over all their works (74,544 hits, 31,809 new works after record checks). These works pass through the same classifier and Eikos steps as the SweMetrics search. In a blind check of 170 works labelled by Haiku, 94% of works admitted by the classifier and 96% of those admitted by Eikos were CORE, against 13% in the rejected control. Only 68% of works in particle-physics topics were CORE, because collider physics is mostly PERIPHERAL under our definition.

**Scope decision.** 96% of the 15,138 admitted works carry no Nordic or Baltic country: they are the researchers' work abroad or earlier. The route therefore admits only works with at least one Nordic or Baltic authorship country (`require_nordic_country` in `corpus/config/swe_admission.json`), which leaves 622 works.

### 3.6 Photonics and nanofabrication

The corpus also covers two neighbouring fields, for the same eight countries and the same years (1950–2026). They live in one combined file, `corpus/data/nordic_fields_works.jsonl`, with one row per paper and a `fields` list that says which of the three fields it belongs to. The quantum papers in that file are identical to the quantum corpus. The map does not use this file yet.

**Definitions.** The labels CORE, PERIPHERAL and NOT work as in Section 2, with a rubric per field (`pipeline/field_rubrics.py`). A paper is CORE for *photonics* when generating, guiding, manipulating or detecting light is its subject. Light here means ultraviolet, visible and infrared radiation, and terahertz waves made or handled by optical means. X-ray optics and sources therefore fall outside the field, as do radio, microwave and terahertz wireless links. A laser or microscope used as a tool does not count either. A paper is CORE for *nanofabrication* when the fabrication process itself is its subject. Studying a device that happens to be nanofabricated does not count.

**One deliberate difference from quantum.** For quantum, a topic or keyword match can admit a paper without a further check (Section 3.1). Here topics and keywords only *find* candidates: 54 topics and 486 keywords for photonics, 26 topics and 52 keywords for nanofabrication. Every candidate with a usable abstract is then judged individually, as in the rescue pass: a classifier trained on 4,000 papers labelled by Eikos decides the clear cases, and Eikos decides all the uncertain ones. The classifier counts a paper as CORE only when Eikos gives that label a probability of at least 0.7 (photonics) or 0.6 (nanofabrication), values chosen on the pilots described below. Papers without a usable abstract are admitted only when their main topic is an explicit field topic and their title contains a field term.

| | Photonics | Nanofabrication |
| --- | ---: | ---: |
| Candidates | 115,928 | 68,083 |
| Judged from title and abstract | 90,235 | 45,741 |
| Admitted by the classifier | 30,327 | 6,817 |
| Admitted by Eikos | 4,170 | 1,605 |
| Admitted on topic and title | 1,194 | 145 |
| **Admitted in total** | **35,691** | **8,567** |

**Quality.** Haiku labelled 400 papers per field without knowing how they had been treated.

| Route | Photonics, CORE (95% interval) | Nanofabrication, CORE (95% interval) |
| --- | ---: | ---: |
| Classifier | 96% (90–98%) | 81% (72–87%) |
| Eikos | 80% (70–88%) | 84% (73–91%) |
| Topic and title | 98% (93–99%) | 98% (93–99%) |

The topic-and-title figure is weaker evidence than the others: those papers have no abstract, so Haiku judged them from the same title that admitted them.

Weighted by route size, about 94% of the photonics papers and 82% of the nanofabrication papers are CORE. The Eikos route first reached only 78% and 75%, below the 80% target, so its minimum probability was raised from 0.7 to 0.8 for photonics and from 0.6 to 0.7 for nanofabrication. Those values were chosen on the same sample, so the Eikos figures are slightly optimistic. For photonics the stricter value changes little: the 2,426 papers it removes were themselves about 72% CORE. Judging by the rejected papers in the sample (129 for photonics, 133 for nanofabrication), the selection finds about 80% of the photonics papers it could judge and 72% of the nanofabrication papers. Those estimates are uncertain: the shares could be as low as roughly 69% and 52%.

**A different version of Eikos.** These labels come from the full-precision model on an NVIDIA GPU, while the quantum labels come from a 4-bit version on an Intel GPU. Our code gives the same labels as the model authors' own reader on all 60 papers compared, so the difference lies in the exported version or its runtime; which of the two was not tested. On the 500 audit papers of Section 5 the two agree on 86.8%, and the full-precision model calls more papers CORE (197 against 156). The two sets of labels are therefore stored separately, and the thresholds of one do not carry over to the other. The full-precision model agrees with Haiku on 81.5% of a 200-paper photonics pilot (Cohen's kappa 0.68) and 75.5% of a nanofabrication pilot (kappa 0.63).

**A broader score.** Each new-field paper also carries `p_related`, the classifier's estimate that the paper is CORE *or* PERIPHERAL. It never admits a paper. The files `photonics_decisions.jsonl` and `nanofabrication_decisions.jsonl` hold both scores for every judged candidate, so a wider selection can be made later without labelling again.

**Known gaps.** About 21,000 photonics and 20,000 nanofabrication candidates have no usable abstract and are left out, which affects older papers most: 49% of the nanofabrication candidates from the 1990s have an abstract, against 86% of those from the 2020s. Only papers in English, Swedish or with no stated language are kept. The SweMetrics and Swepub search (Section 3.3) has not been run for these fields.

**Reproducibility.** Retraining the classifier on the same data gives the same scores only with the same number of CPU threads. With 4 threads instead of 20, it admitted 6,664 nanofabrication papers instead of 6,817.

### 3.7 Subfield scores, for inspection

Photonics and nanofabrication papers can also be scored against a few subfields. These are working OpenAlice categories, not a standard scientific taxonomy, and they are expected to overlap. The scores are only for looking at the data: they never admit or remove a paper. Only the provisional subfield counts at the end of this section use them.

| Field | Subfields |
| --- | --- |
| Photonics | Communication; Imaging; Sensing & Metrology; Materials Processing |
| Nanofabrication | Deposition & Growth; Patterning & Pattern Transfer (lithography and etching); Characterization & Metrology; Integration & Packaging |

**Method.** `corpus/config/subfield_prototypes.json` gives each subfield a stable ID, a definition and a few anchor sentences. Papers (title and abstract) are embedded with the same model as elsewhere (bge-large-en-v1.5, at a pinned revision), and a paper's score is the cosine similarity between its vector and the subfield's prototype vector. Since version 2.0.0 a prototype is an equal mix of two directions: the average of the anchor vectors, with half of the average tagged paper of the field removed, and the direction of a logistic regression that separates the 160 tuning papers tagged with that subfield from those not tagged. `pipeline/build_subfield_prototypes.py` writes these vectors, and the scorer checks their hash. Each score is computed on its own. It is not a probability, there is no threshold and no top label, and a paper may score high on several subfields. Values from versions 1.x and 2.x are not comparable.

**Running it.** `make subfields` reads `corpus/data/nordic_fields_works.jsonl` and writes scores, prototypes and a manifest to `corpus/data/subfields/`. It runs on a CPU, but `SUBFIELD_DEVICE=GPU` (an Intel iGPU through OpenVINO, `make setup-openvino`) is far faster: 43 against 1 papers per second on the laptop tested, with matching vectors on 64 papers (cosine 1.00000). The NPU of that laptop failed to compile the model. Vectors that `make field-embed` already stored can be reused with `SUBFIELD_ARGS="--cache VECTORS IDS WORKS"` (absolute paths; once per field). A stored vector is used only if the paper's text in `WORKS` equals its current text, and a sample is embedded again as a check; a `WORKS` file rewritten after the vectors were made can still go unnoticed. A paper with no title and abstract, or no photonics or nanofabrication field, gets a status and no scores, and a title-only paper is marked as such. Tests: `python -m unittest discover -s pipeline/tests`.

**How well it works.** Claude Opus tagged CORE papers per subfield, seeing titles, abstracts and the category definitions but no scores. The method was chosen by five-fold cross-validation on 160 tuning papers per field, and then scored once on papers it had not seen: 162 for photonics and 68 for nanofabrication. AUC is 1 when every tagged paper ranks above every untagged one, and 0.5 is chance.

| Subfield | AUC, anchors only | AUC, 2.0.0 | Tagged |
| --- | ---: | ---: | ---: |
| Communication | 0.97 | 0.99 | 19 |
| Imaging | 0.94 | 0.98 | 12 |
| Sensing & Metrology | 0.64 | 0.90 | 27 |
| Materials Processing | 0.93 | 0.99 | 7 |
| Deposition & Growth | 0.75 | 0.97 | 38 |
| Patterning & Pattern Transfer | 0.97 | 1.00 | 25 |
| Characterization & Metrology | 0.79 | 0.78 | 7 |
| Integration & Packaging | 0.99 | 1.00 | 4 |
| **Mean** | **0.87** | **0.95** | |

**Overlap between subfields.** To compare overlap without choosing a threshold, each subfield takes as many top-scored test papers as carry its tag, and the Jaccard index (shared papers over all papers in either) is compared with that of the tags.

| Pair | Jaccard, anchors only | Jaccard, 2.0.0 | Jaccard of tags | Rank correlation, 2.0.0 |
| --- | ---: | ---: | ---: | ---: |
| Communication, Imaging | 0.03 | 0.00 | 0.00 | +0.08 |
| Communication, Sensing | 0.02 | 0.05 | 0.02 | +0.09 |
| Communication, Processing | 0.00 | 0.00 | 0.00 | -0.20 |
| Imaging, Sensing | 0.18 | 0.18 | 0.11 | +0.60 |
| Imaging, Processing | 0.06 | 0.12 | 0.06 | +0.51 |
| Sensing, Processing | 0.13 | 0.06 | 0.00 | +0.56 |
| Deposition, Patterning | 0.31 | 0.03 | 0.03 | -0.84 |
| Deposition, Characterization | 0.15 | 0.10 | 0.15 | -0.06 |
| Deposition, Integration | 0.05 | 0.00 | 0.02 | -0.57 |
| Patterning, Characterization | 0.19 | 0.07 | 0.03 | +0.20 |
| Patterning, Integration | 0.07 | 0.12 | 0.07 | +0.41 |
| Characterization, Integration | 0.10 | 0.00 | 0.00 | -0.17 |

**Provisional subfield membership.** The app needs papers to be in or out of a subfield, so `make subfield-cutoffs` learns one cutoff per subfield and writes `corpus/config/subfield_membership.json` (policy `tag-rate-cutoff`, 1.0.0). A paper with an abstract belongs to every subfield of its fields whose cutoff its score reaches: none, one or several. Papers with only a title are scored but not assigned. A cutoff is the score above which as many tuning papers fall as carry the tag, with every tuning paper scored on its whole abstract by prototypes built without it (five folds, median of 20 ways of making them). Taking the best score instead would put every paper somewhere, although 103 of the 162 photonics test papers carry no tag. On the test papers:

| Subfield | Cutoff | Tagged | Admitted | Both |
| --- | ---: | ---: | ---: | ---: |
| Communication | 0.3628 | 19 | 24 | 18 |
| Imaging | 0.3683 | 12 | 7 | 5 |
| Sensing & Metrology | 0.3659 | 27 | 24 | 18 |
| Materials Processing | 0.3735 | 7 | 3 | 2 |
| Deposition & Growth | 0.3205 | 38 | 39 | 35 |
| Patterning & Pattern Transfer | 0.3319 | 25 | 28 | 25 |
| Characterization & Metrology | 0.3162 | 7 | 6 | 3 |
| Integration & Packaging | 0.3197 | 4 | 7 | 4 |

Against the tags, the cutoffs reach an F1 of 0.70 in photonics and 0.87 in nanofabrication, against 0.46 and 0.87 for the best score. These figures are optimistic in one respect: the test papers had been used before (AUC above), and a cutoff of best F1 was compared with this rule on them and dropped because it was less stable and admitted no Materials Processing paper. Materials Processing rests on 5 tuning tags, and its count is likely too low. Precision in the whole corpus is unknown. The scores are kept beside the corpus, so another rule needs no new scoring.

**Limits.** The tags come from one language model, not from domain experts, and the same model tagged the tuning and test papers, so the figures measure agreement with it. Characterization & Metrology did not improve and has only 7 tagged test papers. The Deposition and Patterning scores are strongly opposed (rank correlation -0.84): nearly every tagged nanofabrication paper is one or the other, so a paper that is both may score low on one. All test papers are CORE papers of their field, and nothing is known about scores outside it. The files are in `docs/validation/subfields/`.

### 3.8 The fields file for the app

`make shards` writes `shards/manifest.json`, a small file that tells the app which fields and subfields exist. The definitions are kept here, in `corpus/config/subfield_prototypes.json`, and the app only reads them. The file records the prototype version, the hashes of the config and vectors, and the commit it was made from.

**Without a corpus** it holds definitions only, and photonics and nanofabrication are marked `unavailable`. **With `SHARD_WORKS`** (the combined file of Section 3.6) they become `counts_only` and get these numbers:

- *Works*: distinct papers with at least one tracked institution, in total and per country and institution, for all years and the last 5 and 10. A paper counts once per place, by the same rules as `paper_counts_geo.json`.
- *Authorships*: author positions on those papers at a tracked institution.
- *Researchers*: distinct authors behind those authorships. With `SHARD_PEOPLE` (`people_viz.json`), OpenAlex profiles that were merged in the quantum build count as one person. Profiles that share an ORCID are merged too (Section 3.9). Other duplicates found only in the new fields remain.
- *Profiles*: the researchers the app would show, per country and institution. As in Section 3.4, they need at least 4 papers of the field written at one tracked institution, and each person counts once, at the institution with most of them. A person is active in a period when the last paper of the field that names both them and that institution falls in it. Run on the quantum corpus, these rules give 9,160 researchers against 9,164 in the app, and stay within 1% of it for the last 5 and 10 years.
- *Subfields*: with `SHARD_SCORES`, the same works and profiles counts per subfield, by the provisional membership of Section 3.7, and how many papers are in none, one or several. Subfields overlap, so they do not add up to the field, whose own counts stay distinct. A researcher of the field is counted in a subfield and period when a paper of that subfield and period names both them and their home institution; one paper is enough.
- *Institutions*: the country of each institution in the counts, so that the app can place them on its map.
- *Overlap*: papers per combination of fields. This covers every paper in the corpus file, including those without a tracked institution, so it adds up to more than the counts above.

Quantum gets no counts here, because the app's own files are authoritative for it. `SHARD_SCORES` is refused unless the scores of Section 3.7 belong to this config and corpus. The file records the membership policy, its cutoffs and the hash of the scores. The scores and memberships of single papers are never written to it, and neither are names, titles, or author and paper IDs.

### 3.9 The researchers of photonics and nanofabrication

`make field-people` writes the people behind the profiles counts of Section 3.8 to `fields/<field>/`: `people.json`, `taxonomy.json` (Section 3.10), `collaborations.json` and 64 `person_papers` files. They hold names, so they are never committed. The export stops, and writes nothing, unless its people add up to every profiles total of the manifest, per field, subfield, place and period. An unknown value is null, never 0.

- **Who.** The rules of *Profiles* in Section 3.8. All papers of the field that name a person count as theirs, also those written elsewhere.
- **Duplicates.** Merges of the quantum build are kept. Profiles that would each be shown and share an ORCID are also merged, but only if the surname is the same and the given names are equal or initials of each other, because OpenAlex sometimes gives one person's ORCID to a colleague. In the build of 2026-12-29, 8 ORCIDs were shared: 8 profiles were merged and 1 was refused. A paper counts once per person even when it lists two of their profiles.
- **Mix.** The position between the four subfields. Each paper in a subfield weighs 1, split evenly over its subfields; papers in none are left out, and a person with no such paper has no mix. *Affinity* is the mean cosine to a subfield over all their papers with an abstract, whether assigned or not. It is a similarity, not a probability.
- **Tourist/Resident and career facts.** The total works, global h-index and current institution come only from the OpenAlex facts in the quantum data (Section 3.5), so people outside it have none, and no position on this axis. A total smaller than the person's papers in the field, or an h-index smaller than the one in the field, is contradicted by the corpus and treated as unknown.
- **Thinker/Builder.** The quantum word lists over the titles and abstracts of the person's papers in the field; null when none of the words occurs. The lists were made for quantum research and count words such as "laser", "waveguide" and "deposition" as applied, so nearly everyone here is a Builder. Compare people within a field, not across fields. Both axes are pulled to the centre by n / (n + 2), with n the papers of the field.
- **Collaborations.** The 8 co-authors in the same field, and the 8 other institutions, with most shared papers. A paper counts once per institution; the quantum file counts it once per co-author there.

- **Positions.** Where a paper stands in the 3D view of a profile comes from a UMAP over the bge-large-en-v1.5 embeddings of all papers of the field, by the recipe, seed and scaling of the quantum map (`build_work_umap.py`). `pipeline/build_field_umap.py vectors` reuses the stored vector of each paper whose text has not changed and embeds the others with the local model, and `fit` makes one map per field. Subfields play no part in it: they only colour the papers. `make field-people` reads the maps from `FIELD_POSITIONS`; a paper without one gets -1. The maps of different fields are separate, so positions compare within a field only.

**Limits.** Subfield membership is provisional (Section 3.7), and about two thirds of the photonics papers are in no subfield. The opt-outs of Section 3.4 are not applied by this step: apply them before anything made from these files is published.

### 3.10 The disciplines of photonics and nanofabrication

`make field-people` also writes `fields/<field>/taxonomy.json`: the tree of OpenAlex fields, subfields and topics behind the app's Disciplines view, and the path of every researcher of Section 3.9 in it. It uses the functions that build the quantum tree (`build_taxonomy_data.py`), so the rules are the same. This hierarchy comes from OpenAlex and is separate from the subfields of Section 3.7: neither is derived from the other, and no similarity score is used here.

- **Weights.** OpenAlex gives a paper up to three topics, each with a score. Every topic of every paper of a researcher adds its score to its field, subfield and topic. A paper counts once per person, also when it lists two of their profiles.
- **One path per person.** The field with most weight, then the subfield with most weight inside it, then the topic inside that. The tree therefore counts people, not papers, and each person once per level. The share of each step is kept as `tax_levels`. The path covers all years; choosing a period or subfield in the app selects people and does not move them.
- **Scores of 0.** As in the quantum tree, a topic whose stored score is exactly 0 counts with weight 1, the same as one without a score. That is 7,218 of the 129,975 entries in the two fields together (a paper in both counts once here). Giving them no weight instead would change the path of 147 photonics and 95 nanofabrication researchers. It should be decided for all three trees at once.
- **Small branches.** A topic reached by one person is dropped and the person stays at the subfield; a subfield with one person collapses into its field.
- **Where a topic belongs.** Papers downloaded at different times can place the same topic under different parents. `SHARD_TOPICS`, the snapshot of `01_snapshot_openalex_topics.py`, decides for all papers, by topic ID, so a topic has one place. The published quantum tree has 9,076 of the 9,086 people it places at a comparable topic under the same parents as this snapshot. A topic missing from the snapshot would keep the parents its paper gives.
- **Coverage.** The file reports papers without topics, entries moved by the snapshot, topics missing from it, and how many people reach each level. A paper without topics still counts as a paper of its authors; a person without any topic gets an empty path, never a guessed one.

In the build of 2026-12-29, with the snapshot of 2026-10-08:

| | Photonics | Nanofabrication |
| --- | ---: | ---: |
| Papers | 35,691 | 8,567 |
| Papers without topics | 1 | 0 |
| Topic entries | 107,070 | 25,701 |
| Entries moved by the snapshot | 13,161 (12.3%) | 6,124 (23.8%) |
| Topics missing from the snapshot | 0 | 0 |
| Researchers in the tree | 3,713 of 3,713 | 1,433 of 1,433 |
| Fields / subfields / topics after pruning | 8 / 28 / 112 | 7 / 18 / 83 |

**Limits.** The parents are OpenAlex's own and can surprise: it files *Nanofabrication and Lithography Techniques* under Biomedical Engineering. Topic names in `people.json` are those on the papers, so a renamed topic can read differently there.

## 4. Why two builds differ

OpenAlex continuously expands its database with new publications and updates its algorithms for topic and keyword classification. Consequently, rebuilding the corpus using the same selection criteria does not necessarily yield the same set of papers. The previously deployed corpus (78,769 papers) and the current corpus (83,732 papers) share 46,515 papers.

Of the papers in the previous corpus, 18,545 are no longer retrieved for the following reasons:

- 68.5%: changes in OpenAlex topic or keyword assignments.
- 15.8%: changes to the topics selected for retrieval in the current build, rather than changes in OpenAlex.
- 12.6%: records deleted or merged in OpenAlex.
- 3.1%: records no longer linked to a Nordic or Baltic country.

A further 13,709 papers were retrieved but did not satisfy the selection rules, primarily due to the changes in keyword assignment described in Section 3.2.

Before adding the SweMetrics search, the number of distinct papers displayed on the map increased from 78,526 to 80,757 (+2.8%). Institutional publication counts remain highly consistent across the two builds, with a Spearman rank correlation of 0.979 and the same ten largest institutions.

Researcher profiles show greater variation, with the number of researchers decreasing from 9,766 in the deployed build to 9,116 in the current build. Only 6,703 researcher IDs are shared between the deployed and pre-rescue builds. Most of this variation occurs among researchers with relatively few quantum publications.

## 5. How quality was checked

The audit sampled 500 papers from three groups: 200 exclusive to the old corpus, 200 exclusive to the new corpus and 100 present in both. Approximately 30% of papers in each group lack a usable abstract and were excluded from the sampling pool, and are excluded from this check. Haiku and Eikos independently classified all 500 papers based on their titles and abstracts, without knowledge of their group. Sonnet classified a subset of 50 papers as an additional cross-check.

| Group | CORE (Haiku / Eikos) | NOT (Haiku / Eikos) |
| --- | ---: | ---: |
| In both corpora | 51% / 57% | 11% / 9% |
| Only in the new corpus | 28% / 30% | 43% / 36% |
| Only in the old corpus | 19% / 20% | 56% / 50% |

Haiku and Eikos agree on 80.8% of papers (Cohen's kappa 0.71), with most disagreements occurring between the PERIPHERAL and NOT categories (52 of 96 disagreements). 

Papers lost due to changes in OpenAlex topic assignments were rarely classified as CORE (1 of 68 sampled papers). In contrast, approximately a quarter of the papers excluded due to changes in keyword assignment were classified as CORE, motivating the introduction of the rescue pass described in Section 3.2.

## 6. Strengths

The pipeline can identify quantum papers even when they contain none of the predefined quantum terms. Rather than relying on word matching, the rescue pass uses embeddings of titles and abstracts and a classifier trained on labelled examples (Section 3.2). Of the 300 rescued papers assessed by Haiku, 295 contained none of the content rule's 25 word patterns, and 246 of these were classified as CORE. Examples include *Phase-locked Josephson soliton oscillators* and *A set-up for flexible geometry optical lattices*.

The pipeline's precision and recall are quantitatively assessed. For each classifier admission route, Haiku independently labelled a sample without knowledge of the selection method, providing precision estimates with 95% confidence intervals (Sections 3.2 and 3.3). The rescue pass recovers approximately three quarters of the CORE papers in its candidate pool, while the SweMetrics search recovers roughly two thirds, although both estimates carry substantial uncertainty. Haiku and Eikos also show 80.8% agreement in the independent audit. 

The 676 OpenAlex keywords used for retrieval are derived from publication data rather than selected manually. Keywords are chosen based on their association with explicitly quantum topics. For a keyword to admit papers without additional checks, at least 80% of the papers carrying it must belong to an explicitly quantum topic. 

The use of complementary publication databases improves coverage. Swepub, the Swedish national publication index, captures papers that are either absent from OpenAlex or lack the relevant country or quantum metadata. The first SweMetrics run admitted 1,517 papers through Swepub, with 88% of the sampled papers classified as CORE by Haiku (Section 3.3).

The methodology is transparent and open to independent inspection. The code, evaluation samples and classification labels are available in this repository, and both OpenAlex and Swepub are open databases. 

Finally, the weekly SweMetrics search keeps the corpus up to date by incorporating newly indexed publications from both databases.

## 7. Limitations

**Selection**

Most papers in the corpus have not been individually assessed. The 83,732 papers selected by the rules alone (Section 3.1) were admitted based on topic or keyword matches. The audit indicates that approximately 41% of those with an abstract are CORE according to Haiku (45% according to Eikos), while approximately a quarter are not quantum research. The higher precision reported in Sections 3.2 and 3.3 applies only to the rescue pass and the SweMetrics search, not to the corpus as a whole.

The selection does not explicitly account for hardware-specific vocabulary or distinguish post-quantum cryptography from quantum research. The SweMetrics search requires at least one of the 25 word patterns and may therefore miss relevant papers on technologies such as optical tweezers. Unlike quantum cryptography, post-quantum cryptography relies on classical mathematical algorithms designed to resist attacks by quantum computers rather than exploiting quantum phenomena. Although it addresses the consequences of quantum computing, it falls outside our definition of CORE quantum research. Nevertheless, the presence of the term "quantum" allows such papers to satisfy the content rule and be classified under communication.

The rescue pass has limited coverage of the excluded papers. Of those excluded solely by the content rule, 35,424 lack a usable abstract and cannot be reliably classified. Within the uncertainty band, only the 6,000 papers with classifier scores closest to 0.5 are submitted to Eikos for individual assessment. The classifier estimates that approximately 22% of the CORE papers in this band remain unexamined, although the actual proportion may be higher.

Some papers admitted in the previous build are no longer retrieved because of changes in OpenAlex records, topic assignments, country affiliations or the selection of retrieval topics (Section 4). These papers fall outside the scope of the rescue pass, and up to approximately 2,100 may be CORE.

**Labels and domains**

The classification labels have not been validated by domain experts. They rely on language model judgements based on titles, abstracts and a predefined rubric. Furthermore, Eikos was fine-tuned for financial and rule-based decision tasks, making scientific publication classification outside its fine-tuning domain.

Domain assignment has been evaluated only against internally defined word lists, without independent reference labels. Institution and country statistics assign every paper to computing, communication or sensing, even when none of these domains is appropriate. The map also does not distinguish between different quantum hardware technologies.

**Researchers and patents**

Geographical and institutional coverage is incomplete. Country-level statistics are based exclusively on the 53 tracked institutions, leaving 7.8% of the corpus unassigned to any country. Publications by the same researcher at different institutions are not aggregated, and the author deduplication procedure can incorrectly merge records belonging to different individuals.

Patent matching relies on researcher names, supported by geographical or institutional information. Total patent counts do not distinguish between quantum and non-quantum patents. Quantum patent counts are estimated by identifying patents that belong to the same document clusters as a researcher's quantum publications, providing an approximate measure based on shared vocabulary. Patent counts are also incomplete for researchers whose patents have not been searched.

**Rebuilds and reproducibility**

Changes in OpenAlex's publication records, topic classifications and keyword assignments affect the reproducibility of the corpus. Consequently, rebuilding the pipeline can produce different publication and researcher counts even when the selection criteria remain unchanged (Section 4).

The pipeline code, validation samples and classification labels are available in the open-alice-data repository, with execution instructions provided in the README.