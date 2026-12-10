# Independent initial review: general CS–BME professor

Reviewed 2026-12-10: the supplied 10-page English PDF, its corresponding manuscript text and figure definitions. All ten pages of the current PDF were rendered and inspected. No project research background, prior QA reviews, proposal source or scientific result records were consulted. Required workspace startup/connection documents were read; their historical status statements were not used to judge the manuscript. This review asks what a technically literate professor without deep-learning specialization can learn from the report itself. It does not independently validate experiment numbers or implementations.

## Overall assessment

The manuscript meets the broad midterm-update structure. It introduces an annotated-image task, gives substantial implemented-method detail, reports unsuccessful as well as successful experiments, explains changes in direction, and provides measurable future gates and a fallback. The cover names Zhiyu Song, Yuchen Ai, Xinhao Jin and Zheng Jian; no TA is listed. The PDF is ten pages including cover and references. Figure 1 is especially useful because it connects a visible biological object with distinct segmentation and center failures.

The major communication weakness is the missing bridge between the biomedical problem, the many interventions and the present design decision. A general reader can see that many studies were completed, but must infer what the original proposal promised, what the strongest deployable result is, and why a center-initialized system deserves the next experiment despite the very weak learned-query mask result. Many specialized terms are used before the reader has a simple working definition. These are explanation and presentation gaps; they can largely be repaired using existing evidence rather than new experiments.

## Concrete reader questions

### Highest priority: motivation, reasoning and honest status

1. **Why prioritize Dead nuclei biologically?** Section 1 explains that misses alter counts and identifies apoptotic/necrotic appearances, but what biomedical analysis would be biased by missing these objects? Is the goal to measure cell death, study tissue damage, or improve robustness on a difficult benchmark class? Give one supported use case and say whether the project establishes analytical reliability rather than clinical utility. Do not invent a clinical outcome.

2. **What made this class hard in the measured baseline?** Is its principal difficulty small size, fragmented appearance, rarity in training, or confounding with other classes? The report suggests several possibilities but does not distinguish established observations from hypotheses. A short statement of the observed baseline error pattern would connect the rationale to the experiments.

3. **What was the original proposal, and what changed?** The first explicit original-plan reference appears on page 6 as the “initial language/synthesis plan.” What did that plan propose to build, why was it plausible, and which measurements made the team change it? Give a short original approach → finding → revised approach account near the aims.

4. **Why should centers improve masks?** A point says where an object is; the final task needs a boundary and class. What exactly does the point provide to the mask generator, and why could that prevent rejection or fragmentation? Figure 1 also shows the baseline correctly splitting nuclei 18/20 while the center detector misses 20. Explicitly explain both the intended benefit and the detector-coverage limitation. The manuscript already correctly says that poor fragments require better geometry; make the causal chain easier to follow.

5. **What is a query?** Before attention layers and Hungarian costs, define it as one trainable object hypothesis that can produce one mask and one class/no-object output. Explain learned initialization versus initialization from a predicted location. Without this, the central proposed contribution remains opaque despite the architecture details.

6. **Which complete system is usable today?** Is CellViT-UNI still the recommended full segmentation system, with center selection and the learned-query decoder being separate research components? State this early. The final paragraph says so conditionally; readers should not need to reach page 9 to understand the current end-to-end deliverable.

7. **Is the common mask decoder implemented or planned?** Section 3.3 calls it implemented, but Figure 2 puts “Common mask decoder and class head” in a dashed box, and the legend defines dashed outlines as planned components. Distinguish the existing decoder from the still-unimplemented point interface and same-K comparison.

8. **Which targets are already met?** The latest points match 97/98 of 145 interior Dead centers, about 66.9%/67.6%, but precision is 71.60%/69.41% against 75%. The segmentation integration and 2× latency result are pending. Put current outcomes and corresponding targets together so readers can assess progress without reconciling pages 7–9. Do not imply that the recall gate is fully met if its paired interval or other conditions have not been established.

### Important: meaning and comparability of evidence

9. **How should I interpret a PQ score?** Add a plain-language sentence: it is a 0–1 score, higher is better, and it rewards both finding individual nuclei and overlapping their boundaries. The formula and class-aggregation definitions are careful but do not provide this intuition. Explain that a 0.00699 increase is an absolute score change, not a percentage-point gain in detection recall.

10. **Why does better Dead PQ coexist with lower Dead recall?** Section 4.2 reports precisely this outcome. Explain that improved class assignment or overlap among already recovered objects can raise PQ while the number of recovered objects falls. This is a valuable lesson that justifies the primary recall endpoint.

11. **Can Table 2 methods be ranked against one another?** The caption says each contrast has its own control, but the rows resemble a leaderboard. Explain that within-row changes are the controlled comparisons; rows vary detector training, selection and numerical settings. Include matched reference precision or overall recall changes for the principal supplementation comparison, since additional Dead matches alone do not establish the desired tradeoff.

12. **What do the paired numbers mean?** Expressions such as “212/227 references” first read like fractions. Write “212 and 227, for seeds 19 and 1” at first use, and define a seed as an independent training randomization. Similarly, give the 331-object denominator beside the Figure 3 discussion. This is a high-value low-cost clarity fix.

13. **What is a translated detector or an alignment?** Table 2 introduces “Translated detector”; Section 3 refers to 15 shifted alignments; Figure 4 says “translation-trained.” Define whether the term refers to translation augmentation during training, shifting an input at inference, or both. Explain the native image coordinates and what is shifted in one short example.

14. **Why three pixels, and what happens if a point lies inside a nucleus but farther away?** The report later identifies many such points. Explain whether three pixels is a frozen operational center-localization criterion and distinguish failure of that criterion from failure to detect any part of the biological object. No new threshold optimization is requested.

15. **What do the cohort choices permit us to conclude?** The reused development status and unavailable patient identifiers are honestly disclosed. State the practical implication: current improvements are development evidence, and the sparse Dead cases concentrated in lung/colon do not establish broad reliability across 19 tissues. Also explain why the historical three assignments include the same test fold twice; a general reader could assume conventional disjoint three-fold replication.

16. **How much uncertainty accompanies the headline gain?** The report mentions resampling intervals and says overall intervals cross zero, but provides no numerical interval for the 0.00699 Dead-PQ headline. Give an already available interval or clearly say which uncertainty summary is available. Do not create one from unverified notes or imply significance from the matched-pair count.

### Useful: design decisions and feasible next steps

17. **Why do two encoders and fifteen views fit the 2× budget?** The report acknowledges complete profiling is pending and names single-view fallback. Make the next cost gate explicit: the expensive multi-view selection result is diagnostic evidence, and the actual proposed affordable pipeline must be profiled before full runs. Explain the existing reason for independent encoders if it is established; do not claim latency feasibility without measurement.

18. **What constitutes a sufficient prototype after the learned-query failure?** “Adequate raw masks” and “explained retention/assignment losses” are sensible checks, but a reviewer cannot tell when they are satisfied. Specify existing proposal/checklist thresholds if available, or identify these as prototype criteria still to be fixed before full training. The raw-stage best-query counts are diagnostics, not achieved final segmentation recall.

19. **When do the remaining weeks occur?** “Weeks 1–6 of the remaining proposal schedule” is understandable but has no anchor relative to December 10 or the course. Add the schedule start or actual milestone dates if known; otherwise explicitly call it a relative six-week plan. Explain which deliverable remains mandatory if resource or prototype gates fail.

20. **Why are the small side probes relevant?** The gradient cosine, target-area cutoff, counterfactual rendering and fixed-feature typing results are compressed specialist evidence. Group them by the question each rules out, rather than introducing their mechanisms without explanation. A sentence beginning “We tested whether the failures mainly came from classification, scale conventions, or conflicting feature learning…” would make this section easier to follow.

## Prioritized suggested edits

### Priority 1 — necessary for a self-contained midterm report

- Add a short opening bridge: biomedical use case, observed Dead-class failure, original proposal, and reason for the pivot. Keep claims bounded by the evidence.
- Define query and the point-to-mask hypothesis in plain language before implementation parameters.
- State the present usable system and separate completed components, pending integration, and pending performance gates near the aims or abstract.
- Repair Figure 2's implementation-status legend: the implemented decoder should not appear wholly planned unless its caption explicitly explains that only the integrated comparison is planned.
- Add a compact current-result/target/status comparison, using already reported numbers and indicating unassessed interval/cost conditions.

### Priority 2 — needed to interpret the evidence correctly

- Add plain metric meanings, explain why PQ can rise while recall falls, and convert the latest Dead center counts into percentages beside their denominator.
- Define seed, translated detector, shifted view, frozen/fine-tuned and query retention at first use; expand H&E, RGB, BCE, AUC and BF16/FP32 only where they matter.
- Make paired seed notation unambiguous and label Table 2 as separate controlled contrasts.
- State the implications of reused development cohorts and sparse tissue support, keeping new-method generalization as future work.
- Include already verified headline uncertainty information when available; distinguish effect size from confidence.

### Priority 3 — improves flow within ten pages

- Replace some low-level implementation inventory with its purpose. For this audience, channel counts and attention-head counts are less useful than what the detector, query, retention step and mask assignment each do.
- Tie side experiments to specific alternative explanations and the subsequent decision.
- Anchor the six-week schedule and identify the cost/prototype gate before full mask training.
- Preserve the large images and honest negative results. Figure 4 should briefly define “support” and “marginal” selection beside the example; its biological crop is helpful but these rule names currently require inference.

## Final-review acceptance questions

After revision, a general CS–BME professor should be able to answer from the PDF alone: Why does this problem matter? What did the proposal originally promise? What was actually implemented? Why is point initialization a plausible next step? What do the reported improvements and tradeoffs mean? Which targets remain unmet or unassessed? What will be delivered if the new mask system does not succeed?

Report sources were not modified. Only this review and locally rendered inspection pages were created. No remote connection or scientific experiment was performed.
