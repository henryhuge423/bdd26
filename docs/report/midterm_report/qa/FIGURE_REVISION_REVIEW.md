# Independent review of revised midterm figures

Reviewer: `/root/figure_review`. Scope: local scientific-figure layout and the revised English/Chinese/reader PDFs. No server connection, scientific run or report/figure-source edit.

## Status

**Final revised-PDF review complete: PASS for the three PDF identities listed below. Earlier PASS records are withdrawn for the old figures.** Copied QA files and old PNG previews in the revision directory are historical material; the verdict below comes from newly compiled PDFs, their fresh renders and independent geometry/font checks.

## Problems independently diagnosed in the old figures

- **Figure 1 image/label intrusion:** small-map captions were center-anchored only approximately 0.08–0.09 cm below their image bounds. The upper half of the glyph box can enter the image. Example: foreground image ends at y=-1.60 cm, caption is centered at -1.68 cm; class image ends at -3.05 cm, caption at -3.14 cm. Previous review missed this image/text contact.
- **Figure 1 hierarchy spacing:** panel-B heading and column labels are separated by very little vertical space. Any inherited font size or line stretch makes the separation fragile. Long explanatory sentences within a figure compete with the actual example data.
- **Figure 4 image/caption intrusion:** the lung crops end at approximately -2.57 cm, while their two-line captions are centered at -2.83 cm. The upper line extends into the image bottom. Captions should be placed by their top edge after an explicit clear gap.
- **Figure 2 layout fragility:** hard-coded center-to-center node distances do not account for wrapped text and inherited line stretch. Independent image-feature input and query input must remain visible, with arrows routed clear of labels.
- **Figures 3/4 plot labels:** numeric labels, legends, panel headings and axis text need their own occupied regions. Passing LaTeX overfull checks does not prove these regions are separate.

These findings were sent to the figure creator and root. Proposed corrections use top-anchored captions after a 0.15–0.20 cm image gap, explicit single-spaced font sizes, short panel titles, uncluttered arrows and a simpler journal-style layout. Detailed conditions and interpretation belong in the manuscript caption.

An independent PDF-geometry check confirms the intrusion in the old standalone PDFs: Figure 1 foreground-caption text intersects its bitmap by 2.56 pt vertically, horizontal by 1.67 pt, class by 1.32 pt and vertical by 1.39 pt. Figure 4 lung captions intersect bitmap bounds by approximately 2.30–2.38 pt. The check compares PyMuPDF text-span bounds with embedded-image bounds; it is additional locating evidence, not a substitute for visual review. New figure text/image collisions must be absent except for clearly identified intentional object callouts.

## New revision acceptance criteria

1. Review the actual regenerated English report, Chinese report and reader, not merely a standalone preview or an old copied rendering.
2. Inspect all figure-containing pages at their final width. Record the PDF SHA-256 and page indices.
3. No arrow, text block, legend, axis label or data label may intrude into another text/image region. Labels deliberately annotating a measured object are identified as such and must not obscure its reference marker.
4. Check the smallest final label size and contrast. A large bitmap rendered into a narrow column is not sufficient evidence of readable text.
5. Reference/measurement/model/seed provenance and all numeric definitions stay unchanged. No new measured PM-Net masks or generated histology are added.
6. Figure 2 retains spatial-feature input to both decoder variants and distinguishes proposed point initialization from the completed detector/decoder components.
7. Reference-assisted query-stage counts, three-pixel center matching, matched/missed colors, support-versus-marginal cases and training/development precision constraints remain explicit.

## Final revised-PDF verdict

The first redesigned standalone figures have been visually reviewed. They use true 152 mm native widths, an explicitly selected Helvetica size extracted as 8.97 pt, single-spaced figure text and top-anchored image captions. Heights before the final whitespace trim are 89.5, 81.5, 60.5 and 107.0 mm. Independent text-span/image-bound intersection checks find zero intersections in all four PDFs; the image caption intrusion diagnosed above is removed.

The first integrated English revision's figure pages 3, 4, 7 and 8 were also inspected. Shorter titles, separated labels, uncluttered boxes and independent plot legends are clear at the actual manuscript width. Suggested final refinements: separate the two point-query input arrow ports, explicitly define cyan crosses in the Figure 1 caption, and remove unused whitespace beneath Figure 3 axes and between Figure 4 axes and footer without shrinking text or crops.

The final whitespace trim and separate query-input ports were applied. Figures 3/4 now use 50/97 mm native height; all figure widths remain 152 mm. The root rendered the rebuilt reports under `qa/final_pages/`.

### Final English revision

**PASS on the final ten-page English revision**, SHA-256 `1c8dd1c54abb3e1b0a4984155a9a47831ac90331de0b003232e00cfbf0e02545`. All figure pages 3, 4, 7 and 8 were independently inspected at the actual manuscript width. The Figure 1 image/label intrusion and Figure 4 lung-image/caption intrusion are removed. Figure 2 input arrows use independent ports and do not cover text. Figure 3 titles/legend/counts and Figure 4 plot/footer are separated. The Figure 1 caption defines cyan outlines/crosses and red/blue class masks. Final figure headings use Nimbus Sans, extracted at approximately 8.92 PDF points (the 9-point TeX design after slight page-width fitting).

### Companion font check

The first rebuilt Chinese companions retained the intended spatial gaps but substituted Latin Modern Roman for the requested sans-serif figure family under XeLaTeX. This was independently confirmed from the PDF text font metadata. A local XeTeX-specific TeX Gyre Heros selection was recommended and implemented so the redesigned figures have consistent sans-serif typography and metrics across reports. The final companion inspection below uses the rebuilt Heros PDFs, not the earlier substituted-font PDFs.

## Final three-PDF verdict

**PASS** for all final revised figures in these exact PDFs:

| PDF | Pages | SHA-256 | Independently inspected figure pages |
|---|---:|---|---|
| `midterm_en.pdf` | 10 | `33c8a28207664f01cab121d3c5d3e2d04a87c3481977078abd85538d14e3f2ef` | 3, 4, 7, 8 |
| `midterm_zh.pdf` | 8 | `bdb920ae93a48e50bba259bf3fd55433b40f58121b3f113320ffde86c0e2e74a` | 2, 4, 6, 7 |
| `reader_zh.pdf` | 3 | `6e1d0f7f0b3bd05e92b289f90c77f91e7b26cb83b07a14055262aa6993715f2c` | 1, 3 |

The English version's final change was the more precise Figure 4 annotation “new Dead matches.” Its changed page 8 was independently reinspected; the other nine page rasters are byte-identical to the immediately preceding reviewed English revision as recorded in `qa/FINAL_RASTER_COMPARISON.json`. Final-page renders are `qa/final_pages_v2/{midterm_en,midterm_zh,reader_zh}/page_XX.png`. The reviewer independently recomputed all three PDF hashes and page counts; they agree with `qa/FINAL_PDF_IDENTITIES.json`.

Final integrated text-span/image-bound checks find **zero text/image intersections** on all inspected figure pages in all three PDFs. Figure 1 map labels and Figure 4 lung-image captions now have genuine image-to-text gaps. Figure 2's point/feature arrows have separate ports and stay outside text; the spatial-feature route is visible. Figures 3/4 legends, panel headings, numeric labels and footer text occupy separate regions. The deliberately drawn magenta callouts identify the same measured colon object and do not obscure its reference marker.

Final font metadata confirms Nimbus Sans figure headings at approximately 8.92 PDF pt in English, TeX Gyre Heros at approximately 9.79 pt for resized Chinese image/diagram figures (8.97 pt for the native statistical figure), and TeX Gyre Heros at approximately 9.67 pt in the reader. All are legible at the actual page width, with appropriate contrast. No illegible font shrinkage was used to remove overlap.

Scientific content remains consistent with the checked sources: original bitmap pixels preserved, actual masks/points distinguished from the proposed point-to-mask comparison, query-stage GT assistance stated, point/mask denominators separated, support and marginal outcomes kept distinct, and the 80% training-selection floor separated from the 75% development precision target. The reviewer edited only this QA file; no report source, figure source, server state or scientific computation was changed.

There are no remaining figure-layout blockers in the bound final PDFs. Subsequent figure/font/page-layout changes invalidate this PDF-specific verdict and require checking the changed rendered pages.

## Final label-width micro-adjustment addendum (2026-12-10)

Independent reviewer: `/root/last_label_review`. **PASS for the final micro-adjustment.** This is a limited supplementary review of the widened Foreground text container (1.6 to 1.7 cm), preserving the earlier `/root/figure_review` records above. It does not repeat the manuscript or full-figure scientific review.

Independently viewed the final page PNGs `qa/final_pages_v3/midterm_zh/page_02.png` and `qa/final_pages_v3/reader_zh/page_01.png`. On both actual report pages, the complete Foreground label is clear, remains on one line, and has visible separation from the image above and the class image below. It does not collide with the neighboring Horizontal label. Independent extraction from the actual PDFs found no intersection of the Foreground text span with any embedded-image bounds on either page. Extracted sizes are 9.7925 pt (Chinese report) and 9.6746 pt (reader); the label remains legible at the integrated page width.

The reviewer independently recomputed the final PDF SHA-256 hashes and actual page counts:

| PDF | Pages | SHA-256 |
|---|---:|---|
| `midterm_en.pdf` | 10 | `33c8a28207664f01cab121d3c5d3e2d04a87c3481977078abd85538d14e3f2ef` |
| `midterm_zh.pdf` | 8 | `d1a442aad5c28b9a623cefac691adcefcda0e8b1abb48d85016c970c53027cd2` |
| `reader_zh.pdf` | 3 | `609180b2255208c149849a274b180891db5ddcae4a2e4dbf1743eaa8635f6f4e` |

These Chinese PDF identities supersede the earlier table for this final label-container change; the English PDF identity is unchanged. `qa/FINAL_LABEL_WIDTH_COMPARISON.json` records only these two changed page rasters and 19 byte-identical page rasters. The two changed pages were independently visually checked here; the earlier full figure-page review remains the basis for the unchanged pages.

Only this audit record was appended. No SSH or remote request, scientific computation, report-source edit, or figure edit was performed.
