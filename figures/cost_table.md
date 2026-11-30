| Method | Channels / pixel | Per-pixel operations | Resolution (real sensor) | Runtime / frame (ms, this laptop) |
|---|---|---|---|---|
| A: DoFP per-pixel | 4 | Stokes, sqrt, Schechner | 1024x1224 (mosaic halves it) | 33.5 |
| B: torsion | 1 | none | 2048x2448 (no mosaic) | 0.00 |
| C: torsion + opponent | 2 | add, subtract, divide | 2048x2448 (no mosaic) | 26.7 |

B and C runtimes exclude the rotation itself (mechanical, done by the servo).
