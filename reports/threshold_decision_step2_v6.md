# Step 2: Threshold Decision & Validation Sensitivity Analysis (v6)

- **Decision:** **`RETAIN_0.30`** (`threshold = 0.30` retained).
- **Decision Rule:** Retain `0.30` unless an alternative threshold demonstrates a macro-F1 improvement whose paired bootstrap 95% CI excludes zero (`ci_low > 0`).
- **Methodological Limitation:** The macro-F1 selection criterion was not pre-declared before the initial threshold sweep. It was adopted after inspecting the results.

## Paired Bootstrap Comparisons (Validation Only, `n_boot=2000`, `seed=42`)
| Track | Comparison | n | Alt Macro-F1 | Ref (0.30) Macro-F1 | Diff (Alt - 0.30) | Paired Bootstrap 95% CI | Distinguishable from Zero? |
|---|---|---:|---:|---:|---:|---|---|
| `constructed_in_domain` | `0.25_vs_0.30` | 30 | `0.4899` | `0.4749` | `+0.0150` | `[-0.0718, 0.1137]` | `False` |
| `constructed_in_domain` | `0.20_vs_0.30` | 30 | `0.4936` | `0.4749` | `+0.0187` | `[-0.1101, 0.1508]` | `False` |
| `clinc150` | `0.25_vs_0.30` | 133 | `0.3176` | `0.3243` | `-0.0067` | `[-0.0135, -0.0013]` | `True` |
| `clinc150` | `0.20_vs_0.30` | 133 | `0.3091` | `0.3243` | `-0.0152` | `[-0.025, -0.0068]` | `True` |

## Complete Validation Sensitivity Table
| Track | n | Threshold | Accuracy | Macro-F1 | DIRECT F1 | CONDITIONAL F1 | DECOMPOSE F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `constructed_in_domain` | 30 | `0.20` | `0.5000` | `0.4936` | `0.4000` | `0.4444` | `0.6364` |
| `constructed_in_domain` | 30 | `0.25` | `0.5000` | `0.4899` | `0.3333` | `0.5000` | `0.6364` |
| `constructed_in_domain` | 30 | `0.30` | `0.5000` | `0.4749` | `0.2667` | `0.5217` | `0.6364` |
| `constructed_in_domain` | 30 | `0.35` | `0.4667` | `0.4298` | `0.1429` | `0.4800` | `0.6667` |
| `constructed_in_domain` | 30 | `0.40` | `0.4667` | `0.3889` | `0.0000` | `0.5000` | `0.6667` |
| `constructed_in_domain` | 30 | `0.45` | `0.4667` | `0.3889` | `0.0000` | `0.5000` | `0.6667` |
| `constructed_in_domain` | 30 | `0.50` | `0.5000` | `0.4061` | `0.0000` | `0.5517` | `0.6667` |
| `clinc150` | 133 | `0.20` | `0.8647` | `0.3091` | `0.0000` | `0.9274` | `0.0000` |
| `clinc150` | 133 | `0.25` | `0.9098` | `0.3176` | `0.0000` | `0.9528` | `0.0000` |
| `clinc150` | 133 | `0.30` | `0.9474` | `0.3243` | `0.0000` | `0.9730` | `0.0000` |
| `clinc150` | 133 | `0.35` | `0.9474` | `0.3243` | `0.0000` | `0.9730` | `0.0000` |
| `clinc150` | 133 | `0.40` | `0.9474` | `0.3243` | `0.0000` | `0.9730` | `0.0000` |
| `clinc150` | 133 | `0.45` | `0.9474` | `0.3243` | `0.0000` | `0.9730` | `0.0000` |
| `clinc150` | 133 | `0.50` | `0.9549` | `0.3256` | `0.0000` | `0.9769` | `0.0000` |
