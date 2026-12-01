# DH2027 long paper (LaTeX)

Build (XeLaTeX + biber; needs the fonts Noto Serif, Noto Sans and Amiri):

    cd paper
    latexmk main.tex        # -> main.pdf
    latexmk -c              # remove auxiliary files

- `main.tex`: preamble and structure. `sections/`: one file per section, the appendix and the AI disclosure.
- `tables/`: first generated from the markdown tables in `notes/drafts/draft-2.md`, since edited by hand (captions, citations, column layouts). Edit them here; do not regenerate.
- `figs/`: written by `stylometry/results.ipynb` (run it from `stylometry/`).
- `citations.bib`: the bibliography (biblatex, `style=authoryear`, backend biber).
- `\TODO{...}` prints in red: affiliation, the Raghib al-Iṣfahānī note, the CAMeL Tools version, the repository URL and the AI disclosure. Remove all before submission.
- Word limit (2,500–3,000): captions count; table contents and references do not.
