# Regenerating the figures

The [figure directory](figures/) contains the published repository graphics in SVG, PDF and PNG. Use a disposable copy of the repository to regenerate the plots because the second script writes to the existing Pass6 directory. Install NumPy, pandas, SciPy, Matplotlib and Pillow first.

From the repository root on Linux, run

```sh
export MPLBACKEND=Agg
cp Pass5_Hybrid_Results.csv figure_generation/Pass5/Dyslexia_Pass5_Hybrid_Results.csv
python -B figure_generation/Pass5/figures/export_figures_reliably.py
python -B src/figures_pass6.py
```

The first script produces seven plots under figure_generation/Pass5/figures. The second generates four under figures/Pass6. Both use the recorded aggregate inputs. File metadata and rendering can vary by environment.

The [architecture drawing](figures/Architecture/) has a separate source script that uses CairoSVG and Pillow. The historical preservation checks in src/figure_qa.py also require the original reference archive.
