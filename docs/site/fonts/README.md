# Fonts

Subsets (Latin, Greek, punctuation, arrows, math operators) of open fonts, all under the SIL Open Font License 1.1. The slides (`../index.html`), the slide plots (`../style.py`) and the overlays on the rendered clips (`../viz.py`) use the same files.

| File | Font | Use | Source |
|---|---|---|---|
| `Inter-*.otf` | Inter 4 | body text, plot labels, video captions | [rsms/inter](https://github.com/rsms/inter) |
| `SourceSerif4-Semibold.ttf` | Source Serif 4 | slide titles | [adobe-fonts/source-serif](https://github.com/adobe-fonts/source-serif) |
| `JetBrainsMono-*.ttf` | JetBrains Mono | small labels, action tokens | [JetBrains/JetBrainsMono](https://github.com/JetBrains/JetBrainsMono) |
| `STIXMath-Regular.otf` | STIX Math | equations (MathML) | [stipub/stixfonts](https://github.com/stipub/stixfonts) |

Subset with fontTools:

```bash
python -m fontTools.subset Font.ttf --output-file=fonts/Font.ttf --no-hinting --desubroutinize \
  --layout-features+=tnum,case --unicodes="U+0020-007E,U+00A0-024F,U+0370-03FF,U+2000-206F,U+2190-21FF,U+2200-22FF"
```
