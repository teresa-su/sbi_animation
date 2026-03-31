# SBI Animation

A [Manim](https://www.manim.community/) animation of a diagram from Benjamin Wandelt's review talk at the CCA KITP Joint Workshop, visualising Simulation-Based Inference (SBI) / likelihood-free Bayesian inference.
 
**Reference:** Benjamin Wandelt, *Review Talk*, CCA KITP Joint Workshop.
[Watch on YouTube](https://www.youtube.com/watch?v=mSoGwaxalp0&list=PLnDhpdyuOToDGACiQ0eEOAKOOvdo1VW59&index=7&t=1049s)

## What it shows

The animation walks through the key steps of SBI:

1. **Prior** — samples from the prior distribution over parameters θ
2. **Simulated data** — draws from the joint distribution p(d, θ)
3. **Conditioning** — highlights data points near the observed value
4. **Posterior** — projects the accepted samples onto the θ-axis as a histogram of p(θ | d_obs)

## Requirements

- Python >= 3.12
- [uv](https://github.com/astral-sh/uv)

## Installation

```bash
uv sync
```

## Usage

```bash
manim -pql sbi_animation.py SBIScene
```

This renders the animation at low quality (`-ql`) and opens a preview (`-p`). Replace `-ql` with `-qh` for high quality.
