# Midterm report from Overleaf

[English manuscript, 10 pages](midterm_en.pdf) · [LaTeX source](source/main.tex) · [Overleaf main commit](REVISION)

The source directory reproduces the Git tree from Overleaf. This PDF was built locally with TeX Live 2022. The manuscript carries a December 15, 2026 cover date and lists Zheng Jian as the fourth author. The [December 10 package](../README.md) contains the earlier English text, Chinese companion and reader. Its reviews and checks apply to that edition.

Run these commands in a clean copy of the source directory with the ACM class and bibliography style installed.

```sh
pdflatex -no-shell-escape -halt-on-error main.tex
bibtex main
pdflatex -no-shell-escape -halt-on-error main.tex
pdflatex -no-shell-escape -halt-on-error main.tex
```

For updates, review the Overleaf main branch first. Export the complete tracked tree into source, record the commit in REVISION and rebuild the PDF from that commit. Verify that the source tree ID matches the Overleaf commit before publishing. Keep the independent Git history outside this directory.
