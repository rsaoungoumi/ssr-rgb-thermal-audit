# Journal of Electronic Imaging preparation package

Start with Article_SSR_JEI_EN.pdf and Supplement_SSR_JEI_EN.pdf. The editable Word manuscript is also included. The PDF is the reference for line numbering and LaTeX layout. manuscript.tex and supplement.tex are the corresponding source files. This is a standard article-class review layout, not a certified official SPIE template.

The French guide explains reproduction. The cover letter is an unsent draft. Confirm authorship approval, complete addresses, contributions, funding, competing interests, exclusivity, and current portal requirements before submission. No absent declaration is invented.

Numerical provenance: all ten CSV files in results/ and audit_results/ are byte-identical to the retained audit revision. That execution contains 633 reference pairs, 632 raw-signal pairs, 39 groups, 115 additional SVM fits, and 10,000 block-bootstrap draws. This journal adaptation does not claim new CNN training or new field observations. It restructures the scientific argument and generates English tables and figures.

Quick numerical check:

    python -m pip install -r requirements_audit.txt
    python study/verify_audit.py
    python study/audit_statistics.py

New SVM runs require the downloaded original archives and prepared caches:

    python study/prepare.py --download
    python study/audit_display.py
    python study/audit_raw.py

The raw script also requires external ExifTool; see the guide. Full reference CNN retraining needs requirements.txt and PyTorch. No raw archive, preprocessing cache, or trained checkpoint is distributed here.

English presentation:

    python -m pip install -r requirements_presentation.txt
    python study/presentation_jei.py
    python study/supplement_tables.py
    bash compile.sh

Main outputs are manuscript.pdf and supplement.pdf. Some older report scripts produce French intermediate tables and figures; the English presentation scripts generate the assets actually read by the JEI manuscript. Changes in experimental outputs require manual checking of all prose and numerical claims.

provenance/ includes publisher-deposited Crossref metadata for the two added JEI references. MANIFEST_SHA256.json inventories the shipped files. Verify original-data reuse terms before public redistribution. The code's own publication license and permanent public archive remain to be confirmed by the authors.
