# Revised scientific figures: actual 152 mm manuscript width

This layout revision supersedes all earlier visual PASS records. The earlier figures had real image-label collisions and cramped arrows; their sources are preserved under `qa_revision/rejected_sources/`. Approval of those old figures is not used for this revision.

Use `\input{figures/figure1.tex}` through `figure4.tex` from the report directory. `fig1.tex` through `fig4.tex` are identical editable aliases. All four drawings are native TikZ/PGFPlots and use local `\linespread{1}`, explicit Helvetica (pdfLaTeX) or TeX Gyre Heros (XeLaTeX), 9 pt with 10.5 pt leading, and an actual 152 mm canvas. The local font reset prevents Chinese body line spacing or font sizes from changing the diagram geometry. Source PNGs are preserved byte-for-byte.

| Figure | Native size | Design and measurement |
|---|---|---|
| 1 | 152 x 89.5 mm | Short baseline flow and separate Neoplastic/Dead case panels. Image-bottom labels begin at least 0.18 cm below the image using north anchors. Esophageal image2076 mask IoUs remain0.905/0.788 and0.374/0.288; center score0.439. |
| 2 | 152 x 81.5 mm | Two feature streams; short explicit labels; separate outside route sends shared spatial features directly to the common decoder for both query variants. Dashed boxes mark proposed query initialization/comparison. |
| 3 | 152 x 50 mm | Two separated axes, shared seed legend in its own top strip and integer bar counts. Fixed training-mask counts212/227,104/119,84/97 of331; development center counts44/44 versus101/99 of145. |
| 4 | 152 x 97 mm | Two case panels: larger28 mm lung crops and30 mm colon support/marginal crops. Original colon47.71 px is printed as a measurement, while its original PNG remains in the source set. Independent precision panel uses one-decimal labels; combined labels sit inside bars with white backing to avoid the75% line. |

The four PNGs shown in Figure4 retain original pixels. Lung1037 object78 remains original0.00 px versus replacement22.72 px; retaining the original point preserves that match. Colon1482 object10 remains support1.69 px matched versus marginal15.87 px missed. Source crop x15..95/y50..115 at2.5x maps center(row81,column44) to crop pixel(x72.5,y77.5); native arrows stop outside its annotation ring and identify this same location. At30 mm width the relative center is(1.0875 cm,1.1625 cm). No arrow labels cover the image's embedded object numbers.

Marker semantics: circles indicate reference centers; green crosses mark matched predictions; later yellow circles denote misses, and original circles are cyan. Magenta arrows identify object10. Point quality figures retain their own D39 replay provenance and do not mix earlier0.25 px estimates with the original0.00 px measurement. Support recovery of object10 is distinct from the marginal rule, which still misses it.

Statistical facts retain their original evidence and denominators in `figure_numbers.json` and `provenance.json`. Original/addition/combined precisions are86.5723/56.6431/71.5996% and86.3850/55.0888/69.4146%; the marginal rule gains53/54 interior Dead matches and loses0/0 original matches. The80% constraint is training selection;75% is the development target. Query-stage sets need not be nested, so Figure3 uses counts rather than a nested funnel. Mask-stage counts are GT-assisted training diagnostics; center counts are development measurements.

## Revision verification

`qa_revision/BUILD_QA.json` records successful standalone compilation, real PDF dimensions and font sizes, matching aliases and unchanged original PNG hashes. `qa_revision/IMAGE_TEXT_GEOMETRY.json` compares extracted text span boxes with actual image bounding boxes: Figure1's12 images and Figure4's4 images have zero overlap with new text. This specifically checks the image-label defects missed by the old review.

The final integrated review is recorded in `../qa/FIGURE_REVISION_REVIEW.md`, with PDF hashes. The root visual review is `../qa/MAIN_VISUAL_REVISION.json`. The final label in Figure4 explicitly states new Dead matches. Source and model provenance are unchanged.
