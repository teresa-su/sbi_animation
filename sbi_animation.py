from manim import *
import numpy as np

# Reproducibility
np.random.seed(42)

# ── palette ──────────────────────────────────────────────────────────────────
# Dark mode
# PRIOR_COL   = "#F5C842"
# DATA_COL    = "#5B9BD5"
# OBS_COL     = "#4CAF50"
# POST_COL    = "#F0A830"
# AXIS_COL    = "#CCCCCC"
# LABEL_COL   = WHITE

# Light mode
PRIOR_COL   = "#D4A017"  
DATA_COL    = "#2A6DB5"  
OBS_COL     = "#2E7D32"  
POST_COL    = "#C47A00"   
AXIS_COL    = "#555555"  
LABEL_COL   = BLACK

# ── Parameters ────────────────────────────────────────────────────────────────
N_THETA          = 45
N_SIMS           = 600
D_OBS            = 4.5
D_NOISE          = 0.8
LIKELIHOOD_SCALE = 0.6
SPEED            = 2.0
 
 
def sim_d(theta):
    return 1.0 / (theta + 0.05) + np.random.normal(0, LIKELIHOOD_SCALE) + 2.0
 
 
class SBIScene(Scene):
    def construct(self):
        self.camera.background_color = WHITE
 
        # ── 1. Pre-compute data ───────────────────────────────────────────────
        theta_samples = np.sort(np.random.uniform(0.05, 0.98, N_THETA))
        all_theta     = np.repeat(theta_samples, N_SIMS // N_THETA)
        all_d         = np.array([sim_d(t) for t in all_theta])
 
        valid     = (all_d >= 0) & (all_d <= 20)
        all_theta = all_theta[valid]
        all_d     = all_d[valid]
 
        post_mask  = np.abs(all_d - D_OBS) < D_NOISE
        post_theta = all_theta[post_mask]
 
        # ── 2. Build axes ─────────────────────────────────────────────────────
        ax = Axes(
            x_range=[0, 1, 0.2],
            y_range=[0, 20, 5],
            x_length=7,
            y_length=5,
            axis_config={"color": AXIS_COL, "include_ticks": True},
            tips=False,
        ).to_edge(DOWN, buff=0.7)
 
        labels = ax.get_axis_labels(
            x_label=Text("θ", font_size=24, color=BLACK),
            y_label=Text("d", font_size=24, color=BLACK),
        )
 
        title = Text("Likelihood-free Inference", font_size=32, color=BLACK).to_edge(UP)
        self.add(ax, labels, title)
 
        # ── 3. Prior lines and joint scatter ──────────────────────────────────
        v_lines = VGroup(*[
            Line(
                ax.c2p(th, 0), ax.c2p(th, 20),
                color=PRIOR_COL, stroke_width=3, stroke_opacity=0.5,
            )
            for th in theta_samples
        ])
 
        dots = VGroup(*[
            Dot(ax.c2p(th, d), radius=0.03, color=DATA_COL, fill_opacity=0.6)
            for th, d in zip(all_theta, all_d)
        ])
 
        self.play(Create(v_lines), run_time=SPEED)
        self.wait(2)
        self.play(FadeIn(dots, lag_ratio=0.01), run_time=2 * SPEED)
 
        joint_label = (
            Text("Joint distribution p(d, θ)", font_size=26, color=DATA_COL)
            .to_edge(UP).shift(DOWN * 4.5)
        )
        self.wait()
        self.play(FadeOut(v_lines), run_time=0.8 * SPEED)
        self.play(Write(joint_label))
        self.play(FadeOut(joint_label), run_time=0.8 * SPEED)
 
        # ── 4. Observed-data band and slice ───────────────────────────────────
        obs_line = Line(
            ax.c2p(0, D_OBS), ax.c2p(1, D_OBS),
            color=OBS_COL, stroke_width=4,
        )
        obs_label = (
            Text("observed data", font_size=22, color=OBS_COL)
            .next_to(obs_line, RIGHT, buff=0.15)
        )
        band_height = abs(
            ax.c2p(0, D_OBS + D_NOISE)[1] - ax.c2p(0, D_OBS - D_NOISE)[1]
        )
        band = Rectangle(
            width=ax.x_axis.get_length(),
            height=band_height,
            fill_color=OBS_COL,
            fill_opacity=0.2,
            stroke_width=0,
        ).move_to(ax.c2p(0.5, D_OBS))
 
        self.play(Create(obs_line), FadeIn(band), Write(obs_label))
 
        dots_in  = VGroup(*[dot for i, dot in enumerate(dots) if     post_mask[i]])
        dots_out = VGroup(*[dot for i, dot in enumerate(dots) if not post_mask[i]])
 
        self.play(
            dots_out.animate.set_opacity(0.05),
            dots_in.animate.set_color(POST_COL).set_opacity(1),
            run_time=1.5 * SPEED,
        )
        self.wait()
 
        # ── 5. Project and rotate posterior onto the x-axis ───────────────────
        # (a) Slide in-band dots left to the y-axis (collapse θ, keep d fixed)
        # (b) Drop each dot down to the x-axis at its θ value
        # (c) Grow histogram bars from the x-axis
 
        in_indices = [i for i, m in enumerate(post_mask) if m]
 
        y_axis_x = ax.c2p(0, 0)[0]
        d_obs_y  = ax.c2p(0, D_OBS)[1]
        origin_y = ax.c2p(0, 0)[1]
 
        # (a) Collapse to y-axis
        self.play(
            FadeOut(obs_line, band, dots_out, obs_label),
            *[dots[i].animate.move_to([y_axis_x, d_obs_y, 0]) for i in in_indices],
            run_time=1.5 * SPEED,
            rate_func=smooth,
        )
        self.wait(0.3)
 
        # (b) Drop to x-axis
        self.play(
            *[
                dots[i].animate.move_to([ax.c2p(all_theta[i], 0)[0], origin_y, 0])
                for i in in_indices
            ],
            run_time=1.5 * SPEED,
            rate_func=smooth,
        )
        self.wait(0.3)
 
        # (c) Histogram
        bins           = np.linspace(0.1, 0.9, 15)
        counts, edges  = np.histogram(post_theta, bins=bins)
        scale_factor   = (15 / max(counts)) if max(counts) > 0 else 1
 
        bars = VGroup()
        for count, left, right in zip(counts, edges[:-1], edges[1:]):
            p1  = ax.c2p(left, 0)
            p2  = ax.c2p(right, count * scale_factor)
            bar = Rectangle(
                width=p2[0] - p1[0],
                height=p2[1] - p1[1],
                fill_color=POST_COL,
                fill_opacity=0.8,
                stroke_width=1,
                stroke_color=BLACK,
            ).move_to(ax.c2p((left + right) / 2, (count * scale_factor) / 2))
            bars.add(bar)
 
        self.play(
            LaggedStart(*[GrowFromEdge(b, DOWN) for b in bars], lag_ratio=0.05),
            FadeOut(dots_in),
            ReplacementTransform(labels[1], Text("p(θ | d_obs)", font_size=24, color=POST_COL).move_to(labels[1])),
            ReplacementTransform(labels[0], Text("θ",            font_size=24, color=BLACK   ).move_to(labels[0])),
            run_time=1.5 * SPEED,
        )
        self.wait(2)