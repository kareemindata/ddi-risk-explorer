#!/usr/bin/env python
"""Build one Word proposal per supervisor. Plain straight punctuation only."""
from pathlib import Path
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH as AL
from docx.enum.table import WD_TABLE_ALIGNMENT

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper" / "proposals"; OUT.mkdir(parents=True, exist_ok=True)
SERIF = "Times New Roman"
ACCENT = RGBColor(0x33, 0x40, 0x5C)

APPLICANT = "Kareem Waly"
CONTACT = "kareemuottawaphd@gmail.com  ·  github.com/kareemindata/ddi-risk-explorer"

RESULTS = [
    ("Transfer to rare effects, known drugs", "0.743 to 0.842 macro-AUROC", "p = 0.002"),
    ("Transfer to serious rare effects, known drugs", "0.752 to 0.834", "p = 0.002"),
    ("Data rich common band, same transfer", "0.879 to 0.882", "not significant"),
    ("Ablation: gain from representation reuse", "+0.085 rare, +0.068 serious rare", "p < 0.01"),
    ("Same transfer, one drug unseen", "0.519 rare, 0.526 serious rare", "chance"),
    ("Same transfer, both drugs unseen", "0.516 rare, 0.518 serious rare", "chance"),
]

PRELIM = [
    "I have built and evaluated a first version of the system these proposals extend. A shared multimodal "
    "drug representation feeds four parallel heads, one per effect frequency band, and the trained trunk of "
    "the data rich common head is copied into the data poor tail heads before a second training phase. All "
    "figures below are per label macro scores over nine seeds with paired significance testing, and every "
    "number is recomputed from raw run outputs by an automated audit that passes eleven of eleven checks.",
    "Three properties matter. The gain appears only in the bands that lacked data and leaves the saturated "
    "band untouched, which is what a real transfer effect looks like and what a leak would not. The collapse "
    "under entity novelty survived every attempt to remove it, including an identity embedding correction, a "
    "structural nearest neighbour method that is not a neural network, and the addition of target and "
    "mechanism features, all returning the same value near 0.52. And the choice of metric alone moves the "
    "same predictions from 0.879 pooled to 0.562 per label, which quantifies how much reported performance "
    "in this field is an averaging effect.",
    "Two further results constrain interpretation. Replacing the reporting derived label with clinician "
    "assigned severity makes the unseen drug task measurably more learnable, 0.60 against 0.56, so part of "
    "the ceiling belongs to the data generating process. And across 43,896 curated pairs the cytochrome P450 "
    "inhibitor to substrate mechanism does not predict serious severity, with an odds ratio of 1.04, so "
    "mechanistic side information must be tested rather than assumed.",
]

REFS = [
    "Zitnik M., Agrawal M., Leskovec J. Modeling polypharmacy side effects with graph convolutional "
    "networks. Bioinformatics 34(13), 2018.",
    "Dewulf P., Stock M., De Baets B. Cold-start problems in data-driven prediction of drug-drug "
    "interaction effects. Pharmaceuticals 14(5), art. 429, 2021.",
    "Kang B. et al. Decoupling representation and classifier for long-tailed recognition. ICLR 2020.",
    "Tatonetti N.P. et al. Data-driven prediction of drug effects and interactions. Science Translational "
    "Medicine 4(125), 2012.",
    "Xiong G. et al. DDInter: an online drug-drug interaction database. Nucleic Acids Research 50(D1), 2022.",
    "Karamperis K. et al. Genetic ancestry in population pharmacogenomics unravels distinct geographical "
    "patterns related to drug toxicity. iScience, 2024.",
]

P = []  # proposals

P.append(dict(
    f="Proposal_Ghent_KERMIT", to="Prof. Bernard De Baets and Dr. Michiel Stock",
    inst="KERMIT, Department of Data Analysis and Mathematical Modelling, Ghent University",
    title="Learnability and Transfer in Pairwise Biomedical Prediction: Establishing When Drug "
          "Interaction Risk Can Be Predicted",
    abstract="Machine learning for drug interaction prediction reports strong aggregate performance while "
    "failing on the cases that matter clinically. This proposal argues the failure is structural rather than "
    "architectural, and that it can be characterised. Two axes govern the problem: whether the drugs were "
    "seen in training, and how rare the predicted effect is. These have been studied separately, as the cold "
    "start problem and as long tailed learning, but never jointly, and never as a question of what is "
    "learnable in principle. In preliminary work I measured both axes together and found that transfer from "
    "common to rare effects raises serious rare macro-AUROC from 0.743 to 0.842 for known drugs, an effect "
    "traced by ablation to representation reuse, and that the same transfer collapses to chance the moment "
    "either drug is unseen, a limit confirmed with four independent methods. The doctoral work formalises "
    "this boundary as an identifiability question, maps the learnable frontier across biomedical pairwise "
    "domains, and delivers a diagnostic that indicates before training which regions of an interaction "
    "matrix can be modelled.",
    secs=[
        ("Background and the gap", [
            "Patients on multiple medications face interactions ranging from negligible to fatal. Prediction "
            "of these interactions is a mature research area whose clinical usefulness remains limited, and "
            "the reason is not visible in the published numbers.",
            "The difficulty is a structured imbalance. Across a standard label space of 12,725 effect types "
            "over 211,989 drug pairs, a few common effects hold most positive evidence while thousands of "
            "rare effects have a few dozen examples each. The serious rare effects that drive clinical "
            "decisions sit where evidence runs out, so a model can report excellent aggregate performance "
            "and contribute nothing to the decisions that motivated it. Published cold start results for two "
            "unseen drugs report AUROC near 0.843 alongside average precision near 0.112, a combination "
            "indicating ranking barely better than random and precision that would not survive clinical use.",
            "Two communities address halves of this. Cold start work asks what happens when entities are "
            "new, and the taxonomy of those settings originates in this group. Long tailed learning asks "
            "what happens when labels are rare. Neither asks what happens when both hold at once, which is "
            "the situation of every clinically interesting prediction. Nor has the question been posed as "
            "one of identifiability, so negative results read as engineering failures rather than as "
            "information about the problem.",
        ]),
        ("Research questions", [
            "RQ1. How do entity novelty and label frequency jointly determine achievable performance in "
            "pairwise biomedical prediction, and what does the frontier look like across domains?",
            "RQ2. Under what conditions on entity coverage, label prevalence and side information is a "
            "pairwise interaction problem identifiable, and when is the observed ceiling a property of the "
            "problem rather than of the estimator?",
            "RQ3. What object is transferred when transfer succeeds, and can the empirical finding that "
            "representation reuse carries the gain be given a formal characterisation?",
            "RQ4. How much of the ceiling is imposed by a spontaneous reporting label rather than by the "
            "learner, and does a curated clinical outcome shift the frontier?",
        ]),
        ("Methodology and work packages", [
            "WP1, year 1. Formal framework. Cast pairwise interaction prediction in a learning theoretic "
            "frame in which both axes appear as explicit parameters, and derive identifiability conditions "
            "under which the conditional risk is estimable, drawing on the group's established work in "
            "pairwise learning and kernel methods.",
            "WP2, years 1 to 2. Mapping the frontier. Vary both axes systematically and measure the "
            "resulting performance surface rather than single split results, using strictly entity disjoint "
            "splits with all crossing pairs withheld, per label metrics, and average precision alongside "
            "AUROC. To show the frontier is a property of pairwise problems and not of pharmacology, apply "
            "the same protocol to interaction data already studied in the group, such as phage host and "
            "protein interaction data.",
            "WP3, years 2 to 3. Does mechanism move the frontier. Test whether biologically grounded side "
            "information shifts the boundary for unseen entities, under controls for the popularity "
            "confound, since well studied drugs carry richer annotation regardless of pharmacology. The "
            "preliminary negative result on the cytochrome P450 mechanism sets the sceptical prior.",
            "WP4, years 3 to 4. Diagnostic and release. Convert theory and map into a diagnostic that takes "
            "a dataset and target label and returns an estimate of achievable performance before training. "
            "Validate against curated clinical severity and release the diagnostic, protocol and audit as "
            "open software.",
        ]),
        ("Expected contributions", [
            "Theoretical: identifiability conditions for pairwise prediction under entity novelty and "
            "extreme label imbalance, converting a body of empirical negative results into a statement "
            "about the problem itself.",
            "Empirical: the first joint map of the two axes across several biomedical pairwise domains, "
            "measured under a protocol that does not hide the tail.",
            "Methodological: an evaluation standard reporting performance by entity novelty and label "
            "frequency rather than as a single pooled number.",
            "Practical: a pre training diagnostic and open resource, directing effort at the regions of a "
            "problem that can actually be learned.",
        ]),
        ("Fit with the host group", [
            "This proposal continues work carried out in KERMIT. The cold start taxonomy framing the entity "
            "axis originates with Dewulf, Stock and De Baets, and my preliminary results are benchmarked "
            "against the numbers reported there. The formal component requires the pairwise learning and "
            "kernel expertise the group has developed over two decades, and the cross domain validation in "
            "WP2 is feasible because the group already works on non pharmacological interaction data. The "
            "proposal does not import an outside agenda. It extends a question the group posed, along an "
            "axis it has not yet measured.",
        ]),
    ]))

P.append(dict(
    f="Proposal_Durand_Laval_Mila", to="Prof. Audrey Durand",
    inst="Universite Laval and Mila, Quebec, Canada",
    title="Spending the Evaluation Budget Where Signal Exists: Learnability-Aware Selection of Drug "
          "Combinations",
    abstract="Detecting potentially inappropriate polypharmacy requires choosing which of an intractable "
    "number of drug combinations to evaluate. Sequential decision methods answer that question efficiently, "
    "but they must currently assume that signal is available wherever they look. My preliminary work shows "
    "that assumption is false in a structured and measurable way: the achievable performance for an "
    "interaction depends jointly on whether the drugs are familiar and on how rare the effect is, and large "
    "regions of the combination space are closer to information theoretically closed than merely "
    "unevaluated. This project folds an explicit learnability estimate into the acquisition policy itself, "
    "so that evaluation budget is not spent where no method could succeed, and so that a downstream tool can "
    "distinguish a combination that is safe from one that is simply unknowable from the available data.",
    secs=[
        ("Background and the gap", [
            "Polypharmacy risk detection faces a combinatorial problem. The number of drug combinations "
            "makes exhaustive risk estimation impossible, so the practical question becomes which subset to "
            "evaluate. Neural bandit strategies answer this well, selecting combinations sequentially to "
            "build a model efficiently from historical prescription data.",
            "What such a policy cannot currently know is where signal exists at all. An acquisition function "
            "treats an unevaluated arm as potentially informative, but my results indicate that whole "
            "regions of the space are not informative under any method. Transfer between interaction effects "
            "works when both drugs are known and collapses to chance the moment either is new, a result I "
            "confirmed with four independent approaches including a non neural nearest neighbour method and "
            "a version augmented with target and mechanism features. Budget spent in those regions is not "
            "merely inefficient, it produces confident looking output with no support beneath it.",
            "This matters most where the work is aimed. A decision support tool that flags combinations for "
            "pharmacists must distinguish between a combination judged safe and one on which the data cannot "
            "speak. Without a learnability estimate, those two states are indistinguishable in the output.",
        ]),
        ("Research questions", [
            "RQ1. Can an explicit learnability prior, estimated from entity familiarity and label "
            "prevalence, improve the sample efficiency of sequential selection over an uninformed policy?",
            "RQ2. Does the frontier measured on spontaneous reporting data hold on administrative "
            "prescription records, where the sampling process differs substantially?",
            "RQ3. Can the resulting policy report calibrated abstention, distinguishing a combination "
            "assessed as low risk from one for which no assessment is supported?",
        ]),
        ("Approach", [
            "WP1. Port the learnability characterisation from reporting data to prescription records, "
            "measuring how achievable performance varies with drug familiarity and event rarity in a "
            "dispensing context rather than a reporting one.",
            "WP2. Integrate the resulting estimate into the acquisition function as a prior over expected "
            "information gain, and evaluate against an uninformed baseline on simulators before touching "
            "sensitive data, following the validation practice already established in the group.",
            "WP3. Develop calibrated abstention, so the policy emits three states rather than two: "
            "flagged, assessed as low risk, and unsupported. Evaluate whether pharmacists find the third "
            "state actionable, since an honest unknown is only useful if it is usable.",
            "WP4. Validate against curated clinical severity where available, and release the policy and "
            "the learnability estimator as open software.",
        ]),
        ("Expected contributions", [
            "A sequential selection policy that reasons about where signal can exist rather than treating "
            "all unevaluated combinations as equally promising.",
            "The first transfer of a learnability frontier measured on reporting data to prescription "
            "records, testing whether the boundary is a property of the data source or of the problem.",
            "A decision support output with calibrated abstention, which is the property a clinical tool "
            "needs most and reports least often.",
        ]),
        ("Fit with the host group", [
            "The group's programme already asks which drug combinations are worth evaluating and already "
            "validates on simulators before working with health system data. My contribution is the missing "
            "input to that decision, measured rather than assumed, together with a working interaction model "
            "and an honest account of its boundary. The CIFAR Chair's stated freedom for multidisciplinary "
            "risk is exactly the setting in which a question spanning learning theory, pharmacology and "
            "clinical tooling can be pursued properly.",
        ]),
    ]))

P.append(dict(
    f="Proposal_Hu_Western", to="Prof. Pingzhao Hu",
    inst="Departments of Biochemistry and Computer Science, Western University, Ontario, Canada",
    title="From Discovery to Safety: Genomics-Informed Prediction of Drug Interaction Risk",
    abstract="Artificial intelligence guided by genomics has been applied productively to finding drugs. "
    "The same representations are needed on the other side of the pipeline, where the question is not "
    "whether a compound works but whether it becomes dangerous in combination, and in whom. That side is "
    "much less developed. This project extends genomics informed modelling from discovery to interaction "
    "safety, testing whether variant level information about drug metabolising machinery carries signal that "
    "a binary pathway annotation loses. The preliminary evidence sets a deliberately sceptical prior: across "
    "43,896 curated drug pairs, the cytochrome P450 inhibitor to substrate relation fails to predict serious "
    "severity, with an odds ratio of 1.04, so the question is whether finer genomic resolution recovers what "
    "the coarse flag discards.",
    secs=[
        ("Background and the gap", [
            "Computational drug discovery has developed rich molecular and genomic representations. Drug "
            "safety, and drug interaction safety in particular, has not inherited them. Interaction "
            "prediction still relies largely on structure, co-occurrence in reporting data, or coarse "
            "mechanism annotations, and its performance reflects that.",
            "My preliminary work quantifies the limitation. A model predicting rare and serious interaction "
            "effects performs well for drugs it has seen and falls to chance for drugs it has not, a result "
            "that survived four independent methods. Adding target and mechanism features did not move it. "
            "Separately, testing the standard mechanistic hypothesis at scale showed that a binary "
            "inhibitor to substrate flag carries essentially no severity signal.",
            "That negative result is informative rather than discouraging. It says the failure is not that "
            "mechanism is irrelevant but that a binary abstraction of it is too lossy. Whether an "
            "interaction is dangerous depends on how much enzyme activity is lost and on how much the "
            "patient had to begin with, both of which are genomic quantities, and neither of which a "
            "pathway label encodes.",
        ]),
        ("Research questions", [
            "RQ1. Does variant level pharmacogenomic information predict interaction severity where gene "
            "level annotation does not?",
            "RQ2. Can genomic representations learned for discovery transfer to safety prediction, and does "
            "that transfer extend to drugs unseen during training, where structural approaches fail?",
            "RQ3. What resolution of genomic information is actually required, given that individual "
            "genotypes are rarely available at prediction time and population allele frequencies often are?",
        ]),
        ("Approach", [
            "WP1. Assemble a variant resolved representation of drug metabolising capacity and test it "
            "against the curated severity outcome, using the existing binary mechanism result as the "
            "baseline to beat.",
            "WP2. Evaluate whether representations pretrained for discovery tasks improve interaction "
            "safety prediction, under strictly entity disjoint splits so that any gain for unseen drugs is "
            "real rather than an artefact of shared entities.",
            "WP3. Establish the resolution requirement by degrading genomic information deliberately, from "
            "individual genotype to population frequency to gene level flag, and measuring where predictive "
            "value disappears. This determines what a deployable system would actually need.",
            "WP4. Release the representation, the evaluation protocol and the reproducibility audit.",
        ]),
        ("Expected contributions", [
            "A test of whether genomic resolution rescues mechanistic prediction of interaction severity, "
            "with a clear negative baseline already established.",
            "Evidence on whether discovery oriented representations transfer to safety, which would connect "
            "two literatures that currently proceed separately.",
            "A practical statement of the genomic resolution required for deployment, rather than an "
            "assumption that individual genotypes will be available.",
        ]),
        ("Fit with the host group", [
            "The group applies artificial intelligence and genomics to drug discovery and holds a Canada "
            "Research Chair in computational approaches to health research. This project uses the same "
            "methods and the same genomic infrastructure on the safety side of the same pipeline. I bring a "
            "working interaction model, a measured boundary for it, and a clean negative result that defines "
            "precisely what the genomic component would have to improve on.",
        ]),
    ]))

P.append(dict(
    f="Proposal_Tatonetti_CedarsSinai", to="Prof. Nicholas Tatonetti",
    inst="Department of Computational Biomedicine, Cedars-Sinai, Los Angeles",
    title="Ancestry as the Missing Axis in Subgroup-Resolved Drug Safety",
    abstract="Drug safety resources have begun to resolve risk by subgroup: one line of work identifies "
    "adverse effects carrying sex specific risk, another addresses paediatric populations. Ancestry has not "
    "been added, although the enzymes that clear most drugs vary more across ancestries than across sexes. "
    "The CYP2D6 loss of function allele runs near 3.5 percent in Saudi Arabia and near 18.8 percent in "
    "Egypt, and published analyses find distinct geographical clustering of drug toxicity risk. This project "
    "adds a population axis to subgroup resolved drug safety, using pharmacogene allele frequency as a "
    "quantitative bridge between a reported interaction signal and the population that produced it, and "
    "treating reporting bias as a modelled quantity rather than an unstated assumption.",
    secs=[
        ("Background and the gap", [
            "Adverse effect resources built from post-marketing reports have become the substrate for most "
            "computational drug safety work. Recent additions resolve risk by sex and by age, which "
            "establishes both the value and the feasibility of subgroup stratification.",
            "Ancestry is the axis with the strongest pharmacological justification and the least coverage. "
            "Drug metabolising enzyme variants differ sharply between populations, and those differences "
            "translate directly into how much a co-prescribed inhibitor matters. A given interaction is not "
            "the same clinical event in a population where a quarter of patients are ultrarapid metabolisers "
            "as in one where a fifth carry loss of function.",
            "Two findings from my preliminary work shape how this must be done. A binary mechanism flag does "
            "not predict severity at scale, with an odds ratio of 1.04 across 43,896 curated pairs, so the "
            "bridge must be built on allele frequency distributions rather than pathway membership. And a "
            "curated clinical severity label proves more learnable than a reporting derived one for unseen "
            "drugs, 0.60 against 0.56, which matters here because reporting rates themselves vary by "
            "population and would otherwise be confounded with the biology.",
        ]),
        ("Research questions", [
            "RQ1. Does conditioning interaction risk on population pharmacogene frequency improve "
            "prediction of clinically assigned severity?",
            "RQ2. Can population level reporting bias be separated from population level pharmacological "
            "risk, given that both vary geographically?",
            "RQ3. What uncertainty attaches to populations with sparse pharmacogenomic reference data, and "
            "can it be quantified rather than ignored?",
        ]),
        ("Approach", [
            "WP1. Build a population resolved interaction layer, mapping pharmacogene allele frequencies "
            "onto interaction pairs as a continuous exposure modifier rather than a binary mechanism flag.",
            "WP2. Model reporting intensity explicitly per population, so that differences in observed rates "
            "can be attributed to reporting behaviour or to pharmacology rather than silently to both.",
            "WP3. Validate against curated clinician assigned severity, and quantify residual uncertainty "
            "for underrepresented populations.",
            "WP4. Release the resource in the style of the existing subgroup resolved databases, with the "
            "uncertainty published alongside the estimates.",
        ]),
        ("Expected contributions", [
            "The first ancestry resolved drug interaction risk resource, completing a subgroup axis "
            "alongside sex and age.",
            "A method for separating reporting bias from pharmacological risk when both vary by population.",
            "Explicit uncertainty for populations that pharmacogenomic reference panels underrepresent, "
            "which is where the clinical need is greatest and the data thinnest.",
        ]),
        ("Fit with the host group", [
            "My entire preliminary result runs on this lab's interaction data, and the lab has already "
            "built the two adjacent subgroup axes. This proposal adds the third using the same architecture "
            "and publication model. I contribute the interaction modelling half already built and honestly "
            "measured, including the negative mechanism result that determines how the population bridge has "
            "to be constructed.",
        ]),
    ]))

P.append(dict(
    f="Proposal_Patrinos_Patras", to="Prof. George Patrinos and Dr. Kariofyllis Karamperis",
    inst="Laboratory of Pharmacogenomics and Individualized Therapy, University of Patras, Greece",
    title="From Single Drug Toxicity to Interaction Risk in Underrepresented Populations",
    abstract="Population pharmacogenomics has established that drug toxicity risk clusters geographically, "
    "with distinct ancestral patterns identified across more than a thousand pharmacogenomic variants. "
    "Clinical burden, however, concentrates in combinations rather than single agents, because a "
    "co-prescribed inhibitor changes exposure by an amount that depends on the patient's metabolizer status, "
    "which is precisely the quantity that varies by ancestry. This project carries ancestry conditioning "
    "from single drug toxicity to drug interaction risk, prioritising North African, Levantine and Gulf "
    "populations that are largely absent from pharmacogenomic training data, and building the model to "
    "operate from population allele frequencies where individual genotypes are unavailable.",
    secs=[
        ("Background and the gap", [
            "Work in this laboratory has shown that pharmacogenomic risk is not uniformly distributed. "
            "Analysis of 1,136 variants across thousands of individuals identified geographical clusters of "
            "drug toxicity risk, with admixed American and European ancestry at higher risk and East Asian "
            "ancestry lower.",
            "That result concerns single drugs. The clinical decisions that most often go wrong involve "
            "combinations, where the magnitude of an interaction depends on how much metabolic capacity the "
            "patient has to lose. Adding a CYP2D6 inhibitor to a CYP2D6 substrate does not mean the same "
            "thing in a population with high gene duplication frequency as in one with high loss of "
            "function frequency, yet interaction risk is modelled today as though populations were "
            "interchangeable.",
            "My preliminary work supplies the interaction half and its honest boundary. A transfer based "
            "model raises performance on rare serious effects from 0.743 to 0.842 for drugs already on the "
            "market, and fails for drugs it has not seen, a limit confirmed four ways. It also establishes "
            "that a binary mechanism flag carries no severity signal at scale, which is why the ancestry "
            "bridge has to be quantitative.",
        ]),
        ("Research questions", [
            "RQ1. Does ancestry conditioning improve estimation of drug interaction risk, as it does for "
            "single drug toxicity?",
            "RQ2. Can the conditioning be performed from population allele frequencies alone, given that "
            "individual genotypes are rarely available at the point of prescribing?",
            "RQ3. What is the residual uncertainty for North African, Levantine and Gulf populations, and "
            "how much would targeted reference data reduce it?",
        ]),
        ("Approach", [
            "WP1. Extend the ancestry stratified framework from single agents to pairs, treating the "
            "interaction as a modifier of metabolic capacity whose effect depends on the population "
            "distribution of that capacity.",
            "WP2. Build and evaluate the frequency based variant of the model, quantifying how much "
            "predictive value is lost relative to genotype level conditioning, since that difference "
            "determines clinical feasibility.",
            "WP3. Focus on underrepresented Middle Eastern and North African populations, assembling "
            "available reference data and quantifying uncertainty where it is sparse.",
            "WP4. Release models and population level risk estimates with uncertainty attached.",
        ]),
        ("Expected contributions", [
            "The first ancestry conditioned model of drug interaction risk, extending an established single "
            "drug finding to the setting where clinical harm concentrates.",
            "A frequency based formulation usable without individual genotyping, which is the only form "
            "deployable in most health systems.",
            "Quantified uncertainty for populations that current pharmacogenomic resources underrepresent.",
        ]),
        ("Fit with the host group", [
            "The laboratory established the geographical structure of pharmacogenomic risk and works across "
            "European and Middle Eastern institutions, which makes a North African and Gulf focus practical "
            "rather than aspirational. I contribute a working interaction model, a measured account of what "
            "it can and cannot do, and a negative mechanism result that shapes how the ancestry bridge must "
            "be built. The combination is a direct extension of the group's programme into the setting where "
            "its findings would matter most clinically.",
        ]),
    ]))

P.append(dict(
    f="Proposal_Zitnik_Harvard", to="Prof. Marinka Zitnik",
    inst="Department of Biomedical Informatics, Harvard Medical School",
    title="A Generalization Audit for Biomedical Foundation Models",
    abstract="As biomedical models scale into foundation models and autonomous agents, evaluation practice "
    "has not scaled with them. Working on the polypharmacy benchmark, I found that identical predictions "
    "score 0.879 pooled and 0.562 per label, and that published cold start results near 0.84 AUROC "
    "coexist with average precision near 0.11. The gap is not noise. It is the tail being averaged away, "
    "and an agent acting on such a model inherits the error without inheriting the warning. This project "
    "builds a generalization audit for biomedical foundation models: a protocol reporting performance "
    "jointly by entity novelty and label frequency, a formal account of when a pretrained biomedical "
    "representation genuinely transfers to unseen entities, and a calibration layer that lets a downstream "
    "agent know which of its own outputs are unsupported.",
    secs=[
        ("Background and the gap", [
            "Polypharmacy side effect prediction was established as multi-relational link prediction over a "
            "drug interaction graph, and that formulation remains the reference benchmark. Subsequent models "
            "improved representation quality, but evaluation converged on a restricted set of common effects "
            "reported with pooled metrics, so tail behaviour is neither measured nor visible.",
            "I re-ran that evaluation with entity disjoint splits and per label metrics and found the tail "
            "sitting at chance while the pooled figure remained strong. Four independent methods, including "
            "a non neural one and a version with target and mechanism features, reproduced the same "
            "boundary. The finding is not that the benchmark is wrong but that a single number cannot carry "
            "the information a downstream system needs.",
            "This becomes more consequential as models become agents. An agent that queries a biomedical "
            "model and acts on the response requires a signal about which responses are supported. Aggregate "
            "accuracy does not provide one, and the more capable the system, the more expensive the silent "
            "failure.",
        ]),
        ("Research questions", [
            "RQ1. How should generalization in biomedical foundation models be measured, given that entity "
            "novelty and label frequency interact and that pooled metrics conceal the interaction?",
            "RQ2. Under what conditions does a pretrained biomedical representation genuinely transfer to "
            "entities absent from pretraining, as opposed to appearing to transfer through shared context?",
            "RQ3. Can a model expose calibrated support for its own outputs at a granularity an agent can "
            "act on?",
        ]),
        ("Approach", [
            "WP1. Define and implement the audit protocol, reporting jointly across entity novelty and "
            "label frequency, with average precision alongside AUROC, and quantifying the pooled to per "
            "label gap as a reportable statistic in its own right.",
            "WP2. Apply the audit across biomedical foundation models and tasks to establish whether the "
            "boundary found in interaction prediction generalises, and to identify which pretraining "
            "regimes shift it.",
            "WP3. Develop a calibration layer producing per prediction support estimates suitable for "
            "consumption by an agent, and evaluate whether agent behaviour improves when abstention is "
            "available.",
            "WP4. Release the audit as open tooling so it can be run as a standard reporting step.",
        ]),
        ("Expected contributions", [
            "An evaluation standard for biomedical foundation models that reports where performance comes "
            "from rather than only how much there is.",
            "Evidence on which pretraining regimes produce genuine transfer to unseen biomedical entities.",
            "A calibrated support signal usable by agents, extending trustworthiness work from language "
            "model reliability to the quieter failure of a model measured on the easy slice.",
        ]),
        ("Fit with the host group", [
            "The benchmark this work audits originates with this lab, and the audit is offered as a "
            "contribution to it rather than a critique of it. The lab's current direction toward agents and "
            "trustworthiness makes the calibration component directly relevant, since an agent needs to know "
            "the limits of the model it is querying. I bring a measured instance of the failure and a "
            "reproducibility practice in which every reported number is recomputed from raw outputs by an "
            "automated audit.",
        ]),
    ]))

P.append(dict(
    f="Proposal_Wang_WeillCornell", to="Prof. Fei Wang",
    inst="Population Health Sciences, Weill Cornell Medicine, New York",
    title="Transportability of Drug Safety Models Across Health Systems and Patient Subgroups",
    abstract="Drug safety models are trained on one data source and deployed as though the population were "
    "universal. My preliminary work provides a controlled instance of the resulting failure: performance "
    "holds when the drugs involved are familiar and drops to chance when they are not, and a curated "
    "clinical label proves measurably more learnable than a spontaneous reporting signal, which locates part "
    "of the failure in the data generating process rather than in the estimator. This project extends that "
    "question from datasets to institutions, asking when a drug safety model transports across hospitals and "
    "across patient subgroups, and delivering a transportability report that a health system can run before "
    "adoption rather than a post hoc account of why a model underperformed.",
    secs=[
        ("Background and the gap", [
            "Clinical prediction models frequently degrade when moved between institutions, and drug safety "
            "models carry an additional burden: their training signal is often spontaneous reporting, which "
            "reflects reporting behaviour as much as clinical risk and varies by system and by population.",
            "My results separate these effects in a controlled setting. Model performance on rare and "
            "serious interaction effects holds for known drugs and collapses for unseen ones, a boundary "
            "confirmed by four independent methods. Substituting a clinician assigned severity label for the "
            "reporting derived one improves the unseen drug case from 0.56 to 0.60, indicating that part of "
            "the ceiling is imposed by the label rather than the learner. Reporting per label rather than "
            "pooled moves the same predictions from 0.879 to 0.562, indicating how much apparent performance "
            "is an averaging effect that would not survive subgroup reporting.",
            "What is missing is the institutional dimension. Whether these boundaries hold across sites, and "
            "whether subgroup degradation can be anticipated from cohort composition, has not been "
            "established, and it is the question a health system actually faces before adoption.",
        ]),
        ("Research questions", [
            "RQ1. Which components of a drug safety model are site specific, and which transport?",
            "RQ2. Can subgroup degradation be predicted in advance from cohort composition rather than "
            "discovered after deployment?",
            "RQ3. What must a health system measure locally to decide whether an external model is safe to "
            "adopt?",
        ]),
        ("Approach", [
            "WP1. Formalise transportability for drug safety models, distinguishing shifts in patient "
            "population, prescribing behaviour and reporting practice, which are commonly conflated.",
            "WP2. Evaluate across sites using federated evaluation, so the question can be asked without "
            "moving patient level data, and report performance by subgroup rather than in aggregate.",
            "WP3. Develop an anticipatory diagnostic estimating expected degradation from cohort "
            "composition alone, and validate it against observed cross site performance.",
            "WP4. Package the result as a transportability report intended to be run before adoption, and "
            "release the tooling.",
        ]),
        ("Expected contributions", [
            "A decomposition of drug safety model failure into population shift, prescribing shift and "
            "reporting shift, which are usually observed only in combination.",
            "An anticipatory subgroup degradation estimate, moving fairness assessment from retrospective "
            "audit to pre deployment decision.",
            "A practical transportability report for health systems evaluating external models.",
        ]),
        ("Fit with the host group", [
            "The group works on clinical machine learning across health systems, on fairness, and on "
            "federated approaches that allow multi site questions without data movement, which is precisely "
            "the instrument this project requires. I contribute a controlled and reproducible instance of "
            "the failure the group studies, with the contribution of the label source already separated from "
            "the contribution of the model.",
        ]),
    ]))


def build(p):
    doc = Document()
    st = doc.styles["Normal"]; st.font.name = SERIF; st.font.size = Pt(11)
    st.paragraph_format.space_after = Pt(6); st.paragraph_format.line_spacing = 1.15
    for s in doc.sections:
        s.left_margin = s.right_margin = Inches(1.0)
        s.top_margin = s.bottom_margin = Inches(0.9)

    t = doc.add_paragraph(); t.alignment = AL.CENTER; t.paragraph_format.space_after = Pt(4)
    r = t.add_run("Doctoral Research Proposal"); r.font.size = Pt(9.5); r.font.color.rgb = ACCENT
    r.bold = True; r.font.name = SERIF

    h = doc.add_paragraph(); h.alignment = AL.CENTER; h.paragraph_format.space_after = Pt(8)
    r = h.add_run(p["title"]); r.bold = True; r.font.size = Pt(15); r.font.name = SERIF

    a = doc.add_paragraph(); a.alignment = AL.CENTER; a.paragraph_format.space_after = Pt(14)
    for line, sz, bold in [(APPLICANT, 11.5, True), (f"Prepared for {p['to']}", 10, False),
                           (p["inst"], 10, False), (CONTACT, 9, False)]:
        rr = a.add_run(line + "\n"); rr.font.size = Pt(sz); rr.bold = bold; rr.font.name = SERIF

    ab = doc.add_paragraph(); ab.alignment = AL.JUSTIFY
    r = ab.add_run("Abstract.  "); r.bold = True; r.italic = True; r.font.size = Pt(10)
    r = ab.add_run(p["abstract"]); r.italic = True; r.font.size = Pt(10)

    def heading(txt):
        hp = doc.add_paragraph(); hp.paragraph_format.space_before = Pt(12)
        hp.paragraph_format.space_after = Pt(3)
        rr = hp.add_run(txt); rr.bold = True; rr.font.size = Pt(11.5); rr.font.name = SERIF

    def para(txt):
        pp = doc.add_paragraph(); pp.alignment = AL.JUSTIFY
        rr = pp.add_run(txt); rr.font.size = Pt(11); rr.font.name = SERIF

    heading("1.  " + p["secs"][0][0])
    for t_ in p["secs"][0][1]: para(t_)

    heading("2.  Preliminary results")
    for t_ in PRELIM: para(t_)
    tab = doc.add_table(rows=1, cols=3); tab.style = "Table Grid"
    tab.alignment = WD_TABLE_ALIGNMENT.CENTER
    for j, hd in enumerate(["Finding", "Result", "Significance"]):
        c = tab.rows[0].cells[j].paragraphs[0]; c.alignment = AL.CENTER
        rr = c.add_run(hd); rr.bold = True; rr.font.size = Pt(9); rr.font.name = SERIF
    for row in RESULTS:
        cells = tab.add_row().cells
        for j, v in enumerate(row):
            pp = cells[j].paragraphs[0]; pp.alignment = AL.LEFT if j == 0 else AL.CENTER
            rr = pp.add_run(v); rr.font.size = Pt(9); rr.font.name = SERIF
    doc.add_paragraph().paragraph_format.space_after = Pt(2)

    for i, (hd, paras) in enumerate(p["secs"][1:], start=3):
        heading(f"{i}.  {hd}")
        for t_ in paras: para(t_)

    heading(f"{len(p['secs']) + 2}.  Data, ethics and reproducibility")
    para("All data sources are public and de-identified. No patient level data is handled and no ethical "
         "approval is anticipated. The reproducibility practice already applied to the preliminary work, in "
         "which every reported number is recomputed from raw run outputs by an automated audit, will be "
         "carried through the doctoral work and released with it.")

    heading(f"{len(p['secs']) + 3}.  References")
    for i, rf in enumerate(REFS, 1):
        pp = doc.add_paragraph(); pp.paragraph_format.space_after = Pt(2)
        rr = pp.add_run(f"[{i}]  {rf}"); rr.font.size = Pt(9); rr.font.name = SERIF

    out = OUT / f"{p['f']}.docx"; doc.save(str(out)); return out


if __name__ == "__main__":
    for p in P:
        print("wrote", build(p).name)
    print(f"\n{len(P)} proposals in {OUT}")
