# Manuscrit pour le Journal of Electronic Imaging

Compiler le manuscrit et son supplément avec TeX Live et latexmk.

    latexmk -pdf Manuscrit_YOUGANG_JEI.tex supplement.tex

Le PDF du supplément est fourni dans l’archive. Les tableaux et figures numériques
proviennent du dossier expérimental JEI du 2 décembre 2026. Aucun nouvel entraînement
ni aucune nouvelle collecte n’a été ajouté pour cette révision.

Avant dépôt, faire valider les affiliations reprises du PDF transmis, les déclarations
de financement et de conflits d’intérêts, et le lien pérenne du code. Joindre le kit
de reproductibilité associé ou indiquer son lien d’archivage. Le manuscrit utilise
la classe LaTeX article avec numéros de ligne et références numérotées.

Les figures 2 et 3 réutilisent la paire d’images originale du 8 novembre
présentée à la figure 1. Les trois graphiques ajoutés ont été produits à partir
des prédictions et des métriques sauvegardées. Pour régénérer les figures
modifiées, utiliser Python avec PyMuPDF, matplotlib, numpy, pandas et Pillow.

    python build_figures.py figure_data
