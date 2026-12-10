# Scientific figures for the ACM midterm report

These figures are native TikZ/PGFPlots diagrams and statistical plots with cropped preserved H&E pixels. The creator did not run scientific models, contact remote machines or invent measured images.

Use `\input{figures/figure1.tex}` through `figure4.tex` from the report root. The editable working files are `fig1.tex` through `fig4.tex`; `build_figures.py` refreshes the `figureN.tex` integration aliases. The parent document needs `graphicx`, `tikz`, `pgfplots`, TikZ `arrows.meta`, and `\pgfplotsset{compat=1.18}`. Font sizes are set explicitly for native rendering at approximately 160mm width.

Run locally with the existing bundled Python:

```powershell
python source/midterm_report_20261210/figures/build_figures.py
```

The script crops the documented rectangles of the preserved proposal montage without changing its measured pixels; copies original D39 crops byte-for-byte; extracts D39 rates/counts from verified JSON; writes `provenance.json` and `figure_numbers.json`; then compiles standalone preview PDFs with XeLaTeX and renders PNGs. It uses the existing local TeX installation, with no dependency upgrade.

## Figure 1 — follow one image through instance generation

Suggested caption: **Measured baseline outputs and center detections on the same esophageal image.** PanNuke fold1 image2076 contains touching Neoplastic nuclei18/20 and Dead nucleus28. The baseline separates18/20 at IoU0.905/0.788, while28 is represented by two Connective fragments at IoU0.374/0.288. The detector matches18 but has no selected point within three pixels of20 or28; the highest near-center score for28 is0.439. Cyan outlines are reference masks; red/blue predicted outlines denote Neoplastic/Connective; cyan crosses are selected centers. These are preserved proposal measurements; the proposed point-to-mask connection appears separately in Figure2.

Source: `source/proposal_final_20261123/assets/walkthrough.png` and the final proposal. `provenance.json` records each native crop's exact source rectangle and SHA256. The top row redraws explanatory labels rather than shrinking the old embedded text. Bottom crops are enlarged for readability. Native figure dimensions: approximately161×96.5mm.

## Figure 2 — implemented components and remaining matched comparison

Suggested caption: **Spatial features and the proposed point-to-mask comparison.** The independent detector encoder produces four1024×16×16 grids, then a center map and K candidate coordinates. A separate segmentation encoder and RGB branch provide position-preserving pixel features. The proposed point interface converts features and coordinates into K queries; its control receives the same K learned vectors. Decoder, mask and class heads are shared in the planned comparison. Solid boxes denote available components; dashed boxes denote the uncompleted connection and matched comparison. Prefix tokens are excluded from spatial grids.

Source: verified `scripts/train_proposal_p3.py`, the implemented setmask model, and the final proposal's same-K design. Spatial features feed the shared mask decoder directly as well as the point query initialization, so both query variants receive image features. The figure does not claim a completed PM-Net segmentation benchmark. Native dimensions: approximately161×69mm.

## Figure 3 — stage counts and threshold sensitivity

Suggested caption: **Two distinct losses in the instance-generation process.** (A) On16 fixed training images with331 nuclei, E7 best raw masks with IoU>0.5 cover212/227 targets for seeds19/1; retained queries cover104/119, and final decoding84/97. These are GT-assisted stage counts; qualifying sets need not be nested. (B) On the522-image fold1 point-development cohort, lowering the training-selected single-view cutoff from0.5 to0.2 in translation-trained detectors changes interior Dead matches from44/44 to101/99 of145. Point precision at0.2 is66.04%/66.50%. Panel A measures mask representation and decoding on training data; panel B measures point localization on development data.

Source A: `evidence/docs/report/stage_report_6/stage_report_6_en.tex` lines154–174. Source B: current stage9/P36 development results. `figure_numbers.json` records exact stage counts. Grouped bars avoid incorrectly implying nested target sets. Native dimensions: approximately142×47mm; center it in the manuscript without reducing text size.

## Figure 4 — retained detections and precision of additions

Suggested caption: **Fixed-object checks and the precision cost of supplementary candidates.** Lung image1037 object78 (222,125), all-layer detector seed19, is matched at0.00px in the D39 original replay and missed at22.72px after P38 replacement; preservation retains its original point. Colon image1482 object10 (81,44), translation-trained detector seed19, is missed originally at47.71px, recovered by preservation plus support at1.69px, and still missed by the seven-feature marginal rule at15.87px. Original-panel GT circles are cyan; later circles are green/yellow for matched/missed nuclei, green crosses mark matched predictions, and yellow numbers identify interior Dead objects. The seven-feature marginal rule adds53/54 Dead matches without losing original matches but lowers combined precision to71.60%/69.41%; added-point precision is56.64%/55.09% versus original86.57%/86.38%. The dashed line is the75% development target. Cutoffs were selected on training images with an80% combined-precision guard.

Source: verified `d39_analysis.json` and byte-preserved stage10 case crops. The D39 replay's0.00px source is distinct from an earlier P38/proposal0.25px measurement and is deliberately not mixed. The support recovery of Colon10 is not presented as a marginal-model recovery. Three native magenta arrow callouts identify nucleus10 in the crowded colon crops; underlying PNG pixels are unchanged. The stage10 crop script documents native crop bounds x15..95/y50..115 with2.5× scaling, so center(row81,column44) maps to crop pixel(x72.5,y77.5). Colon panels are enlarged to23.5mm width; callout coordinates are derived from this mapping. Native dimensions: approximately161×105mm; its larger height keeps crop labels and the statistical panel readable.

## Visual checks and reviewer coordination

First two previews exposed central-box overlap and a misplaced PGF axis, which were corrected. Latest previews use shorter labels, adequate vertical separation, a named plot anchor, and separate crop/plot legends. All four latest renders were visually inspected by the creator. A separate figure-review agent independently checked numeric sources, actual marker semantics and layout. The root agent must inspect the final report's rendered pages because floats, font inheritance and available width may affect integration.

No report body was edited by the figure creator. Only the assigned figure/source directories were changed.
