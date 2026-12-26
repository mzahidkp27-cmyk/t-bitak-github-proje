from __future__ import annotations

import json
import math
import time
import tkinter as tk
from pathlib import Path
from tkinter import ttk
from typing import List, Optional, Tuple

import joblib
import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageTk

from src.models.features import MAX_N, extract_tabular_features, warmup_feature_kernels
from src.physics.config import PhysicsConfig, load_config
from src.physics.engine import (
    SimulationResult,
    generate_stable_board,
    simulate_system,
    static_t0_diagnostic,
    warmup_engine,
)


CANVAS_SIZE = 640
HEATMAP_GRID_SIZE = 44
HEATMAP_ORIENTATIONS = 4

BG_COLOR = "#0f172a"
PANEL_BG = "#1e293b"
CARD_BG = "#0f172a"
TEXT_COLOR = "#f1f5f9"
MUTED_TEXT = "#94a3b8"


def _render_heatmap_rgba(
    heatmap: np.ndarray,
    r_eff: float,
    scale_px_per_m: float,
) -> Image.Image:
    """Convert a (G, G) probability array (with NaN outside arena) to a crisp masked RGBA image."""
    cmap = matplotlib.colormaps["RdYlGn_r"]
    valid = ~np.isnan(heatmap)
    rgba = np.zeros((heatmap.shape[0], heatmap.shape[1], 4), dtype=np.uint8)
    norm_vals = np.where(valid, np.clip(heatmap, 0.0, 1.0), 0.0)
    colors = (cmap(norm_vals) * 255.0).astype(np.uint8)
    rgba[..., :3] = colors[..., :3]
    rgba[..., 3] = np.where(valid, 145, 0).astype(np.uint8)

    img_px = max(16, int(round(2.0 * r_eff * scale_px_per_m)))
    pil_img = Image.fromarray(rgba, mode="RGBA").resize(
        (img_px, img_px), resample=Image.Resampling.BILINEAR
    )

    mask = Image.new("L", (img_px, img_px), 0)
    draw = ImageDraw.Draw(mask)
    draw.ellipse((0, 0, img_px - 1, img_px - 1), fill=145)
    alpha_ch = pil_img.getchannel("A")
    combined_alpha = np.minimum(np.array(alpha_ch), np.array(mask))
    pil_img.putalpha(Image.fromarray(combined_alpha, mode="L"))
    return pil_img


def compute_heatmap_image(
    pos: np.ndarray,
    theta: np.ndarray,
    radii: np.ndarray,
    cand_radius: float,
    cfg: PhysicsConfig,
    scale_px_per_m: float,
    grid_size: int = HEATMAP_GRID_SIZE,
    n_orientations: int = HEATMAP_ORIENTATIONS,
) -> Tuple[Image.Image, float, int]:
    """Compute an exact physics-based risk heatmap and return (PIL image, elapsed_ms, n_sims)."""
    n = pos.shape[0]
    r_eff = (cfg.arena_radius - cand_radius) * 0.995
    xs = np.linspace(-r_eff, r_eff, grid_size)
    ys = np.linspace(-r_eff, r_eff, grid_size)
    angles = np.linspace(0.0, 2.0 * math.pi, n_orientations, endpoint=False)

    heatmap = np.full((grid_size, grid_size), np.nan, dtype=np.float64)
    min_seps2 = (1.03 * (radii + cand_radius)) ** 2 if n > 0 else np.zeros(0, dtype=np.float64)

    cand_pos = np.zeros((n + 1, 2), dtype=np.float64)
    cand_theta = np.zeros(n + 1, dtype=np.float64)
    cand_radii = np.zeros(n + 1, dtype=np.float64)
    if n > 0:
        cand_pos[:n] = pos
        cand_theta[:n] = theta
        cand_radii[:n] = radii
    cand_radii[n] = cand_radius

    n_sims = 0
    t0 = time.perf_counter()
    for iy, y in enumerate(ys):
        row = grid_size - 1 - iy
        for ix, x in enumerate(xs):
            if x * x + y * y > r_eff * r_eff:
                continue
            if n > 0:
                dx = pos[:, 0] - x
                dy = pos[:, 1] - y
                if np.any(dx * dx + dy * dy <= min_seps2):
                    heatmap[row, ix] = 1.0
                    continue
            cand_pos[n, 0] = x
            cand_pos[n, 1] = y
            hits = 0
            for ang in angles:
                cand_theta[n] = ang
                res = simulate_system(
                    cand_pos, cand_theta, cfg, radii=cand_radii, record_trajectory=False
                )
                hits += int(res.exploded)
                n_sims += 1
            heatmap[row, ix] = hits / float(n_orientations)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    pil_img = _render_heatmap_rgba(heatmap, r_eff, scale_px_per_m)
    return pil_img, elapsed_ms, n_sims


def compute_ai_heatmap_image(
    pos: np.ndarray,
    theta: np.ndarray,
    radii: np.ndarray,
    cand_radius: float,
    cfg: PhysicsConfig,
    lgbm_model,
    scale_px_per_m: float,
    grid_size: int = HEATMAP_GRID_SIZE,
    n_orientations: int = HEATMAP_ORIENTATIONS,
) -> Tuple[Image.Image, float, int]:
    """Compute a fast LightGBM surrogate risk heatmap on the exact same grid as physics."""
    n = pos.shape[0]
    if n >= MAX_N:
        raise ValueError(f"AI model supports at most {MAX_N - 1} existing stones (got {n}).")

    r_eff = (cfg.arena_radius - cand_radius) * 0.995
    xs = np.linspace(-r_eff, r_eff, grid_size)
    ys = np.linspace(-r_eff, r_eff, grid_size)
    angles = np.linspace(0.0, 2.0 * math.pi, n_orientations, endpoint=False, dtype=np.float32)

    heatmap = np.full((grid_size, grid_size), np.nan, dtype=np.float64)
    min_seps2 = (1.03 * (radii + cand_radius)) ** 2 if n > 0 else np.zeros(0, dtype=np.float64)

    valid_cells: List[Tuple[int, int, float, float]] = []
    for iy, y in enumerate(ys):
        row = grid_size - 1 - iy
        for ix, x in enumerate(xs):
            if x * x + y * y > r_eff * r_eff:
                continue
            if n > 0:
                dx = pos[:, 0] - x
                dy = pos[:, 1] - y
                if np.any(dx * dx + dy * dy <= min_seps2):
                    heatmap[row, ix] = 1.0
                    continue
            valid_cells.append((row, ix, float(x), float(y)))

    n_valid = len(valid_cells)
    n_evals = n_valid * n_orientations
    if n_evals == 0:
        return _render_heatmap_rgba(heatmap, r_eff, scale_px_per_m), 0.0, 0

    n_tot = n + 1
    batch_pos = np.zeros((n_evals, MAX_N, 2), dtype=np.float32)
    batch_th = np.zeros((n_evals, MAX_N), dtype=np.float32)
    batch_rd = np.zeros((n_evals, MAX_N), dtype=np.float32)
    batch_ns = np.full(n_evals, n_tot, dtype=np.int16)

    if n > 0:
        batch_pos[:, :n, :] = pos.astype(np.float32)
        batch_th[:, :n] = theta.astype(np.float32)
        batch_rd[:, :n] = radii.astype(np.float32)
    batch_rd[:, n] = cand_radius

    xy_arr = np.array([[c[2], c[3]] for c in valid_cells], dtype=np.float32)
    batch_pos[:, n, :] = np.repeat(xy_arr, n_orientations, axis=0)
    batch_th[:, n] = np.tile(angles, n_valid)

    # Honest end-to-end timing: feature extraction + model prediction
    t0 = time.perf_counter()
    X_grid, _ = extract_tabular_features(batch_pos, batch_th, batch_rd, batch_ns, cfg)
    probs = lgbm_model.predict_proba(X_grid)[:, 1]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    probs_cell = probs.reshape(n_valid, n_orientations).mean(axis=1)
    for k, (row, ix, _x, _y) in enumerate(valid_cells):
        heatmap[row, ix] = float(probs_cell[k])

    pil_img = _render_heatmap_rgba(heatmap, r_eff, scale_px_per_m)
    return pil_img, elapsed_ms, n_evals


def predict_single_ai_risk(
    pos: np.ndarray,
    theta: np.ndarray,
    radii: np.ndarray,
    x: float,
    y: float,
    th_c: float,
    r_c: float,
    cfg: PhysicsConfig,
    lgbm_model,
) -> float:
    """Predict explosion probability for a single candidate stone placement in < 1 ms."""
    n = pos.shape[0]
    if n >= MAX_N:
        return 1.0
    n_tot = n + 1
    b_pos = np.zeros((1, MAX_N, 2), dtype=np.float32)
    b_th = np.zeros((1, MAX_N), dtype=np.float32)
    b_rd = np.zeros((1, MAX_N), dtype=np.float32)
    b_ns = np.array([n_tot], dtype=np.int16)
    if n > 0:
        b_pos[0, :n, :] = pos.astype(np.float32)
        b_th[0, :n] = theta.astype(np.float32)
        b_rd[0, :n] = radii.astype(np.float32)
    b_pos[0, n, 0] = x
    b_pos[0, n, 1] = y
    b_th[0, n] = th_c
    b_rd[0, n] = r_c

    X_one, _ = extract_tabular_features(b_pos, b_th, b_rd, b_ns, cfg)
    return float(lgbm_model.predict_proba(X_one)[0, 1])


def _load_lgbm_model() -> Tuple[Optional[object], float]:
    model_path = Path("outputs/models/lightgbm.joblib")
    meta_path = Path("outputs/models/tabular_results.json")
    if not model_path.exists():
        return None, 0.5
    model = joblib.load(model_path)
    threshold = 0.5
    if meta_path.exists():
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            threshold = float(meta.get("thresholds", {}).get("LightGBM", 0.5))
        except Exception:
            threshold = 0.5
    return model, threshold


class MaglySimulatorApp:
    """Interactive desktop GUI for MAGLY physics & instant LightGBM AI surrogate comparison."""

    def __init__(self, root: tk.Tk, cfg: PhysicsConfig, initial_stones: int = 8) -> None:
        self.root = root
        self.cfg = cfg
        self.rng = np.random.default_rng()

        self.lgbm_model, self.ai_threshold = _load_lgbm_model()

        self.root.title("MAGLY Fizik vs Yapay Zeka — TÜBİTAK 2204-A")
        self.root.configure(bg=PANEL_BG)
        self.root.resizable(False, False)

        self.center_px = CANVAS_SIZE / 2.0
        self.arena_px = CANVAS_SIZE * 0.445
        self.scale = self.arena_px / cfg.arena_radius

        # Board state
        self.pos = np.zeros((0, 2), dtype=np.float64)
        self.theta = np.zeros((0,), dtype=np.float64)
        self.radii = np.zeros((0,), dtype=np.float64)
        self.undo_stack: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []

        # Interaction state
        self.hover_world: Optional[Tuple[float, float]] = None
        self.is_animating = False
        self.anim_traj: Optional[np.ndarray] = None
        self.anim_radii: Optional[np.ndarray] = None
        self.anim_frame = 0
        self.anim_step_inc = 1
        self.anim_res: Optional[SimulationResult] = None
        self.anim_naive_pred = False
        self.anim_ai_prob: Optional[float] = None
        self.last_colliding_pair: Tuple[int, int] = (-1, -1)
        self.last_exploded = False
        self.last_trails: Optional[np.ndarray] = None
        self.after_id: Optional[str] = None

        # Heatmap overlay cache & timing comparison
        self.heatmap_photo: Optional[ImageTk.PhotoImage] = None
        self.heatmap_mode: Optional[str] = None  # None | "ai" | "physics"
        self.last_phys_hm_ms: Optional[float] = None
        self.last_ai_hm_ms: Optional[float] = None

        # Tk variables
        self.radius_cm_var = tk.DoubleVar(value=round(cfg.magnet_radius * 100.0, 2))
        self.angle_deg_var = tk.DoubleVar(value=0.0)
        self.randomize_var = tk.BooleanVar(value=True)
        self.status_text_var = tk.StringVar(value="HAZIR")
        self.status_sub_var = tk.StringVar(value="Fareyi gezdirin, tıklayarak taş bırakın")
        self.ai_hover_title_var = tk.StringVar(value="Yapay Zeka Canlı Tahmin")
        self.ai_hover_val_var = tk.StringVar(
            value="Fareyi çember içine getirin" if self.lgbm_model is not None else "Model bulunamadı"
        )
        self.telemetry_var = tk.StringVar(value="")

        self._build_ui()
        self._bind_events()

        # Warm up both Numba kernels so first click & hover are instantaneous
        warmup_engine(self.cfg)
        warmup_feature_kernels(self.cfg)

        self.generate_random_board(n_stones=initial_stones)

    def _build_ui(self) -> None:
        container = tk.Frame(self.root, bg=PANEL_BG, padx=10, pady=10)
        container.pack(fill=tk.BOTH, expand=True)

        self.canvas = tk.Canvas(
            container,
            width=CANVAS_SIZE,
            height=CANVAS_SIZE,
            bg=BG_COLOR,
            highlightthickness=2,
            highlightbackground="#334155",
            cursor="crosshair",
        )
        self.canvas.grid(row=0, column=0, padx=(0, 12))

        panel = tk.Frame(container, bg=PANEL_BG, width=305)
        panel.grid(row=0, column=1, sticky="ns")
        panel.grid_propagate(False)

        tk.Label(
            panel,
            text="MAGLY: Fizik vs Yapay Zeka",
            font=("Segoe UI", 14, "bold"),
            fg=TEXT_COLOR,
            bg=PANEL_BG,
            anchor="w",
        ).pack(fill=tk.X)
        tk.Label(
            panel,
            text="TÜBİTAK 2204-A • Canlı Karşılaştırma Demosu",
            font=("Segoe UI", 9),
            fg=MUTED_TEXT,
            bg=PANEL_BG,
            anchor="w",
        ).pack(fill=tk.X, pady=(0, 8))

        # Status badge card
        self.status_frame = tk.Frame(panel, bg="#1e3a5f", padx=10, pady=8)
        self.status_frame.pack(fill=tk.X, pady=(0, 8))
        self.status_label = tk.Label(
            self.status_frame,
            textvariable=self.status_text_var,
            font=("Segoe UI", 12, "bold"),
            fg="#f8fafc",
            bg="#1e3a5f",
        )
        self.status_label.pack(anchor="center")
        self.status_sub_label = tk.Label(
            self.status_frame,
            textvariable=self.status_sub_var,
            font=("Segoe UI", 9),
            fg="#cbd5e1",
            bg="#1e3a5f",
            wraplength=275,
        )
        self.status_sub_label.pack(anchor="center", pady=(2, 0))

        # Live AI Hover Prediction Card
        self.ai_card = tk.Frame(panel, bg="#0f291e", padx=10, pady=8, bd=1, relief=tk.SOLID)
        self.ai_card.pack(fill=tk.X, pady=(0, 8))
        self.ai_card_title = tk.Label(
            self.ai_card,
            textvariable=self.ai_hover_title_var,
            font=("Segoe UI", 9, "bold"),
            fg="#94a3b8",
            bg="#0f291e",
        )
        self.ai_card_title.pack(anchor="center")
        self.ai_card_val = tk.Label(
            self.ai_card,
            textvariable=self.ai_hover_val_var,
            font=("Segoe UI", 13, "bold"),
            fg="#4ade80",
            bg="#0f291e",
        )
        self.ai_card_val.pack(anchor="center", pady=(2, 0))

        # Candidate stone controls
        ctrl_frame = tk.LabelFrame(
            panel,
            text=" Sıradaki Taş ",
            font=("Segoe UI", 9, "bold"),
            fg="#cbd5e1",
            bg=PANEL_BG,
            padx=10,
            pady=6,
            bd=1,
            relief=tk.GROOVE,
        )
        ctrl_frame.pack(fill=tk.X, pady=(0, 8))

        r_min_cm = self.cfg.radius_min * 100.0
        r_max_cm = self.cfg.radius_max * 100.0
        self.r_label = tk.Label(
            ctrl_frame,
            text=f"Yarıçap: {self.radius_cm_var.get():.2f} cm  (Q / E)",
            font=("Segoe UI", 9),
            fg=TEXT_COLOR,
            bg=PANEL_BG,
            anchor="w",
        )
        self.r_label.pack(fill=tk.X)
        ttk.Scale(
            ctrl_frame,
            from_=r_min_cm,
            to=r_max_cm,
            variable=self.radius_cm_var,
            command=lambda _v: self._on_slider_change(),
        ).pack(fill=tk.X, pady=(2, 6))

        self.ang_label = tk.Label(
            ctrl_frame,
            text=f"Kutup Açısı: {self.angle_deg_var.get():.0f}°  (Tekerlek / A-D)",
            font=("Segoe UI", 9),
            fg=TEXT_COLOR,
            bg=PANEL_BG,
            anchor="w",
        )
        self.ang_label.pack(fill=tk.X)
        ttk.Scale(
            ctrl_frame,
            from_=0.0,
            to=360.0,
            variable=self.angle_deg_var,
            command=lambda _v: self._on_slider_change(),
        ).pack(fill=tk.X, pady=(2, 6))

        tk.Checkbutton(
            ctrl_frame,
            text="Her hamlede rastgele boyut & açı",
            variable=self.randomize_var,
            bg=PANEL_BG,
            fg=TEXT_COLOR,
            selectcolor=CARD_BG,
            activebackground=PANEL_BG,
            activeforeground=TEXT_COLOR,
            font=("Segoe UI", 9),
        ).pack(anchor="w")

        # Action buttons
        btn_style = dict(
            font=("Segoe UI", 10, "bold"),
            fg="#f8fafc",
            bd=0,
            pady=6,
            cursor="hand2",
            activeforeground="#ffffff",
        )

        tk.Button(
            panel,
            text="Yapay Zeka Isı Haritası (Y)  ⚡",
            bg="#059669",
            activebackground="#047857",
            command=self.toggle_ai_heatmap,
            **btn_style,
        ).pack(fill=tk.X, pady=(0, 5))

        tk.Button(
            panel,
            text="Gerçek Fizik Haritası (H)",
            bg="#7c3aed",
            activebackground="#6d28d9",
            command=self.toggle_physics_heatmap,
            **btn_style,
        ).pack(fill=tk.X, pady=(0, 5))

        tk.Button(
            panel,
            text="Rastgele Tahta — 10 Taş (G)",
            bg="#0284c7",
            activebackground="#0369a1",
            command=lambda: self.generate_random_board(10),
            **btn_style,
        ).pack(fill=tk.X, pady=(0, 5))

        row_btns = tk.Frame(panel, bg=PANEL_BG)
        row_btns.pack(fill=tk.X, pady=(0, 8))
        tk.Button(
            row_btns,
            text="Geri Al (Z)",
            bg="#475569",
            activebackground="#334155",
            command=self.undo_move,
            **btn_style,
        ).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 3))
        tk.Button(
            row_btns,
            text="Temizle (R)",
            bg="#b91c1c",
            activebackground="#991b1b",
            command=self.clear_board,
            **btn_style,
        ).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(3, 0))

        # Telemetry card
        tele_frame = tk.LabelFrame(
            panel,
            text=" Hız ve Doğruluk Karşılaştırması ",
            font=("Segoe UI", 9, "bold"),
            fg="#cbd5e1",
            bg=CARD_BG,
            padx=10,
            pady=7,
            bd=1,
            relief=tk.GROOVE,
        )
        tele_frame.pack(fill=tk.X, pady=(0, 6))
        tk.Label(
            tele_frame,
            textvariable=self.telemetry_var,
            font=("Consolas", 9),
            fg="#e2e8f0",
            bg=CARD_BG,
            justify=tk.LEFT,
            anchor="w",
        ).pack(fill=tk.X)

        # Simple Turkish controls hint
        legend_frame = tk.Frame(panel, bg=PANEL_BG)
        legend_frame.pack(fill=tk.X, side=tk.BOTTOM)
        tk.Label(
            legend_frame,
            text=(
                "Kırmızı = N kutbu  |  Mavi = S kutbu\n"
                "Y: Anlık Yapay Zeka Haritası  •  H: Gerçek Fizik\n"
                "Sol Tık: Taş bırak  •  Tekerlek / ← →: Döndür\n"
                "Q / E: Boyut  •  Z: Geri al  •  G: Yeni tahta"
            ),
            font=("Segoe UI", 8),
            fg=MUTED_TEXT,
            bg=PANEL_BG,
            justify=tk.LEFT,
        ).pack(anchor="w")

    def _bind_events(self) -> None:
        self.canvas.bind("<Motion>", self._on_mouse_move)
        self.canvas.bind("<Leave>", self._on_mouse_leave)
        self.canvas.bind("<Button-1>", self._on_canvas_click)
        self.canvas.bind("<MouseWheel>", self._on_mouse_wheel)
        self.root.bind("<a>", lambda _e: self.adjust_angle(15.0))
        self.root.bind("<A>", lambda _e: self.adjust_angle(15.0))
        self.root.bind("<d>", lambda _e: self.adjust_angle(-15.0))
        self.root.bind("<D>", lambda _e: self.adjust_angle(-15.0))
        self.root.bind("<Left>", lambda _e: self.adjust_angle(15.0))
        self.root.bind("<Right>", lambda _e: self.adjust_angle(-15.0))
        self.root.bind("<q>", lambda _e: self.adjust_radius(-0.05))
        self.root.bind("<Q>", lambda _e: self.adjust_radius(-0.05))
        self.root.bind("<e>", lambda _e: self.adjust_radius(0.05))
        self.root.bind("<E>", lambda _e: self.adjust_radius(0.05))
        self.root.bind("<z>", lambda _e: self.undo_move())
        self.root.bind("<Z>", lambda _e: self.undo_move())
        self.root.bind("<g>", lambda _e: self.generate_random_board(10))
        self.root.bind("<G>", lambda _e: self.generate_random_board(10))
        self.root.bind("<y>", lambda _e: self.toggle_ai_heatmap())
        self.root.bind("<Y>", lambda _e: self.toggle_ai_heatmap())
        self.root.bind("<h>", lambda _e: self.toggle_physics_heatmap())
        self.root.bind("<H>", lambda _e: self.toggle_physics_heatmap())
        self.root.bind("<r>", lambda _e: self.clear_board())
        self.root.bind("<R>", lambda _e: self.clear_board())

    def _world_to_canvas(self, x: float, y: float) -> Tuple[float, float]:
        return self.center_px + x * self.scale, self.center_px - y * self.scale

    def _canvas_to_world(self, cx: float, cy: float) -> Tuple[float, float]:
        return (cx - self.center_px) / self.scale, (self.center_px - cy) / self.scale

    def _set_status(self, text: str, sub: str, bg: str) -> None:
        self.status_text_var.set(text)
        self.status_sub_var.set(sub)
        self.status_frame.configure(bg=bg)
        self.status_label.configure(bg=bg)
        self.status_sub_label.configure(bg=bg)

    def _set_ai_card(self, text: str, fg: str, bg: str) -> None:
        self.ai_hover_val_var.set(text)
        self.ai_card.configure(bg=bg)
        self.ai_card_title.configure(bg=bg)
        self.ai_card_val.configure(bg=bg, fg=fg)

    def _format_heatmap_comparison(self) -> str:
        lines = []
        if self.last_phys_hm_ms is not None:
            lines.append(f"Fizik harita : {self.last_phys_hm_ms:6.0f} ms")
        if self.last_ai_hm_ms is not None:
            lines.append(f"YZ harita    : {self.last_ai_hm_ms:6.1f} ms")
        if self.last_phys_hm_ms is not None and self.last_ai_hm_ms is not None and self.last_ai_hm_ms > 0:
            sp = self.last_phys_hm_ms / self.last_ai_hm_ms
            lines.append(f"Hız farkı    : {sp:.1f}× DAHA HIZLI!")
        return "\n".join(lines)

    def _update_telemetry(
        self,
        res: Optional[SimulationResult] = None,
        naive_pred: Optional[bool] = None,
        ai_prob: Optional[float] = None,
    ) -> None:
        n_stones = self.pos.shape[0]
        hm_cmp = self._format_heatmap_comparison()

        if res is None:
            lines = [
                f"Taş sayısı   : {n_stones}",
                f"Izgara       : {HEATMAP_GRID_SIZE}×{HEATMAP_GRID_SIZE} × {HEATMAP_ORIENTATIONS} açı",
            ]
            if hm_cmp:
                lines.append("-" * 28)
                lines.append(hm_cmp)
            else:
                lines.append("Y ve H tuşlarına basıp hızı")
                lines.append("gözünle karşılaştır!")
            self.telemetry_var.set("\n".join(lines))
            return

        actual_str = "PATLADI" if res.exploded else "GÜVENLİ"
        naive_str = "PATLAR" if naive_pred else "GÜVENLİ"
        lines = [
            f"Taş sayısı   : {n_stones}",
            f"Fizik süre   : {res.wall_time_ms:.2f} ms ({res.steps} adım)",
            f"Gerçek sonuç : {actual_str}",
        ]
        if ai_prob is not None:
            ai_cls = "PATLAR" if ai_prob >= self.ai_threshold else "GÜVENLİ"
            ok = "✓" if ((ai_prob >= self.ai_threshold) == res.exploded) else "✗"
            lines.append(f"YZ tahmini   : %{ai_prob*100:.0f} {ai_cls} {ok}")
        n_ok = "✓" if (bool(naive_pred) == res.exploded) else "✗ (YANILDI!)"
        lines.append(f"Basit kural  : {naive_str} {n_ok}")
        if hm_cmp:
            lines.append("-" * 28)
            lines.append(hm_cmp)
        self.telemetry_var.set("\n".join(lines))

    def _update_hover_ai(self) -> None:
        if self.lgbm_model is None:
            self._set_ai_card("Model yüklü değil", "#94a3b8", "#1e293b")
            return
        if self.hover_world is None or self.is_animating:
            self._set_ai_card("Fareyi çember içine getirin", "#cbd5e1", "#1e293b")
            return
        hx, hy = self.hover_world
        r_c = float(self.radius_cm_var.get()) / 100.0
        th_c = math.radians(float(self.angle_deg_var.get()))
        if not self._is_legal_placement(hx, hy, r_c):
            self._set_ai_card("GEÇERSİZ KONUM", "#fca5a5", "#450a0a")
            return
        if self.pos.shape[0] >= MAX_N:
            self._set_ai_card("Maks. taş sınırında (19)", "#fcd34d", "#451a03")
            return

        prob = predict_single_ai_risk(
            self.pos, self.theta, self.radii, hx, hy, th_c, r_c, self.cfg, self.lgbm_model
        )
        pct = prob * 100.0
        if prob >= 0.70:
            self._set_ai_card(f"%{pct:.0f}  PATLAR!", "#fca5a5", "#7f1d1d")
        elif prob >= 0.30:
            self._set_ai_card(f"%{pct:.0f}  SINIRDA (RİSKLİ)", "#fde68a", "#78350f")
        else:
            self._set_ai_card(f"%{pct:.0f}  GÜVENLİ", "#86efac", "#14532d")

    def _on_slider_change(self) -> None:
        self.r_label.configure(text=f"Yarıçap: {self.radius_cm_var.get():.2f} cm  (Q / E)")
        ang = self.angle_deg_var.get() % 360.0
        self.ang_label.configure(text=f"Kutup Açısı: {ang:.0f}°  (Tekerlek / A-D)")
        if self.heatmap_mode is not None:
            self._clear_heatmap()
        self._update_hover_ai()
        self.redraw()

    def adjust_angle(self, delta_deg: float) -> None:
        self.angle_deg_var.set((self.angle_deg_var.get() + delta_deg) % 360.0)
        self._on_slider_change()

    def adjust_radius(self, delta_cm: float) -> None:
        r_min = self.cfg.radius_min * 100.0
        r_max = self.cfg.radius_max * 100.0
        new_r = max(r_min, min(r_max, self.radius_cm_var.get() + delta_cm))
        self.radius_cm_var.set(round(new_r, 2))
        self._on_slider_change()

    def _on_mouse_move(self, event: tk.Event) -> None:
        self.hover_world = self._canvas_to_world(event.x, event.y)
        if not self.is_animating:
            self._update_hover_ai()
            self.redraw()

    def _on_mouse_leave(self, _event: tk.Event) -> None:
        self.hover_world = None
        if not self.is_animating:
            self._update_hover_ai()
            self.redraw()

    def _on_mouse_wheel(self, event: tk.Event) -> None:
        delta = 15.0 if event.delta > 0 else -15.0
        self.adjust_angle(delta)

    def _is_legal_placement(self, x: float, y: float, r_c: float) -> bool:
        r_max = self.cfg.arena_radius - r_c
        if x * x + y * y > r_max * r_max:
            return False
        if self.pos.shape[0] > 0:
            dx = self.pos[:, 0] - x
            dy = self.pos[:, 1] - y
            min_seps = (self.radii + r_c) * 1.03
            if np.any(dx * dx + dy * dy <= min_seps * min_seps):
                return False
        return True

    def _cancel_animation(self) -> None:
        if self.after_id is not None:
            self.root.after_cancel(self.after_id)
            self.after_id = None
        self.is_animating = False

    def _clear_heatmap(self, reset_timings: bool = False) -> None:
        self.heatmap_mode = None
        self.heatmap_photo = None
        if reset_timings:
            self.last_phys_hm_ms = None
            self.last_ai_hm_ms = None

    def _on_canvas_click(self, event: tk.Event) -> None:
        if self.is_animating:
            return

        x, y = self._canvas_to_world(event.x, event.y)
        r_c = float(self.radius_cm_var.get()) / 100.0
        th_c = math.radians(float(self.angle_deg_var.get()))

        if not self._is_legal_placement(x, y, r_c):
            self._set_status("GEÇERSİZ KONUM", "Taş sınır içinde ve diğer taşlardan ayrı olmalı", "#9a3412")
            return

        ai_prob: Optional[float] = None
        if self.lgbm_model is not None and self.pos.shape[0] < MAX_N:
            ai_prob = predict_single_ai_risk(
                self.pos, self.theta, self.radii, x, y, th_c, r_c, self.cfg, self.lgbm_model
            )

        self.undo_stack.append((self.pos.copy(), self.theta.copy(), self.radii.copy()))
        self._clear_heatmap(reset_timings=True)

        if self.pos.shape[0] == 0:
            cand_pos = np.array([[x, y]], dtype=np.float64)
            cand_theta = np.array([th_c], dtype=np.float64)
            cand_radii = np.array([r_c], dtype=np.float64)
        else:
            cand_pos = np.vstack([self.pos, [[x, y]]])
            cand_theta = np.concatenate([self.theta, [th_c]])
            cand_radii = np.concatenate([self.radii, [r_c]])

        _, _, naive_pred = static_t0_diagnostic(cand_pos, cand_theta, self.cfg, radii=cand_radii)
        res = simulate_system(
            cand_pos, cand_theta, self.cfg, radii=cand_radii, record_trajectory=True, record_stride=4
        )

        self.anim_traj = res.trajectory
        self.anim_radii = cand_radii
        self.anim_res = res
        self.anim_naive_pred = naive_pred
        self.anim_ai_prob = ai_prob
        self.anim_frame = 0
        self.last_exploded = False
        self.last_colliding_pair = (-1, -1)
        self.last_trails = None

        n_frames = self.anim_traj.shape[0] if self.anim_traj is not None else 0
        self.anim_step_inc = max(1, n_frames // 55)
        self.is_animating = True
        self._set_status("SİMÜLASYON...", f"{res.steps} fizik adımı oynatılıyor", "#0369a1")
        self._step_animation()

    def _step_animation(self) -> None:
        assert self.anim_traj is not None and self.anim_radii is not None and self.anim_res is not None
        n_frames = self.anim_traj.shape[0]
        idx = min(self.anim_frame, n_frames - 1)
        frame = self.anim_traj[idx]

        self.pos = frame[:, :2].copy()
        self.theta = frame[:, 2].copy()
        self.radii = self.anim_radii.copy()
        self.last_trails = self.anim_traj[: idx + 1, :, :2]
        self.redraw()

        if idx >= n_frames - 1:
            self.is_animating = False
            self.after_id = None
            res = self.anim_res
            self.last_exploded = res.exploded
            self.last_colliding_pair = res.colliding_pair

            if res.exploded:
                self._set_status(
                    "PATLADI (KLUSTER)!",
                    f"#{res.colliding_pair[0]} ve #{res.colliding_pair[1]} yapıştı • Geri almak için Z",
                    "#b91c1c",
                )
            elif res.any_moved:
                self._set_status(
                    "GÜVENLİ (KAYDI)",
                    f"Taşlar {res.max_displacement*100:.2f} cm kaydı ama patlamadı!",
                    "#b45309",
                )
            else:
                self._set_status(
                    "GÜVENLİ (STATİK)",
                    "Sistem sürtünme dengesinde sabit kaldı",
                    "#15803d",
                )

            self._update_telemetry(
                res=res, naive_pred=self.anim_naive_pred, ai_prob=self.anim_ai_prob
            )
            if self.randomize_var.get():
                self._randomize_candidate()
            self._update_hover_ai()
            self.redraw()
            return

        self.anim_frame += self.anim_step_inc
        self.after_id = self.root.after(16, self._step_animation)

    def _randomize_candidate(self) -> None:
        r_cm = float(self.rng.uniform(self.cfg.radius_min * 100.0, self.cfg.radius_max * 100.0))
        ang = float(self.rng.uniform(0.0, 360.0))
        self.radius_cm_var.set(round(r_cm, 2))
        self.angle_deg_var.set(round(ang, 1))
        self.r_label.configure(text=f"Yarıçap: {self.radius_cm_var.get():.2f} cm  (Q / E)")
        self.ang_label.configure(text=f"Kutup Açısı: {self.angle_deg_var.get():.0f}°  (Tekerlek / A-D)")

    def undo_move(self) -> None:
        self._cancel_animation()
        if not self.undo_stack:
            return
        self.pos, self.theta, self.radii = self.undo_stack.pop()
        self.last_exploded = False
        self.last_colliding_pair = (-1, -1)
        self.last_trails = None
        self._clear_heatmap(reset_timings=True)
        self._set_status("GERİ ALINDI", "Önceki dengeli tahtaya dönüldü", "#1e3a5f")
        self._update_telemetry()
        self._update_hover_ai()
        self.redraw()

    def clear_board(self) -> None:
        self._cancel_animation()
        self.undo_stack.clear()
        self.pos = np.zeros((0, 2), dtype=np.float64)
        self.theta = np.zeros((0,), dtype=np.float64)
        self.radii = np.zeros((0,), dtype=np.float64)
        self.last_exploded = False
        self.last_colliding_pair = (-1, -1)
        self.last_trails = None
        self._clear_heatmap(reset_timings=True)
        self._set_status("TAHTA TEMİZ", "Yeni taş koymak için çember içine tıklayın", "#1e3a5f")
        self._update_telemetry()
        self._update_hover_ai()
        self.redraw()

    def generate_random_board(self, n_stones: int = 10) -> None:
        self._cancel_animation()
        self.undo_stack.clear()
        self._clear_heatmap(reset_timings=True)
        self.last_exploded = False
        self.last_colliding_pair = (-1, -1)
        self.last_trails = None
        self.pos, self.theta, self.radii = generate_stable_board(
            n_stones, self.cfg, self.rng, heterogeneous=True
        )
        self._set_status(
            "HAZIR",
            f"{n_stones} taşlı tahta hazır • Y (YZ) veya H (Fizik) dene!",
            "#15803d",
        )
        self._update_telemetry()
        self._update_hover_ai()
        self.redraw()

    def toggle_ai_heatmap(self) -> None:
        if self.is_animating:
            return
        if self.lgbm_model is None:
            self._set_status("MODEL YOK", "outputs/models/lightgbm.joblib bulunamadı", "#9a3412")
            return
        if self.heatmap_mode == "ai":
            self._clear_heatmap()
            self._set_status("HARİTA KAPALI", "Y (YZ) veya H (Fizik) ile tekrar açın", "#1e3a5f")
            self.redraw()
            return
        if self.pos.shape[0] >= MAX_N:
            self._set_status("SINIR AŞILDI", "YZ modeli en fazla 19 taşlı tahtayı destekler", "#9a3412")
            return

        cand_r = float(self.radius_cm_var.get()) / 100.0
        pil_img, elapsed_ms, n_evals = compute_ai_heatmap_image(
            self.pos, self.theta, self.radii, cand_r, self.cfg, self.lgbm_model, self.scale
        )
        self.heatmap_photo = ImageTk.PhotoImage(pil_img)
        self.heatmap_mode = "ai"
        self.last_ai_hm_ms = elapsed_ms
        self._set_status(
            f"YAPAY ZEKA HARİTASI ({elapsed_ms:.1f} ms!)",
            f"{n_evals:,} tahmin • Şimdi H tuşuna basıp fizikle kıyasla!",
            "#059669",
        )
        self._update_telemetry()
        self.redraw()

    def toggle_physics_heatmap(self) -> None:
        if self.is_animating:
            return
        if self.heatmap_mode == "physics":
            self._clear_heatmap()
            self._set_status("HARİTA KAPALI", "Y (YZ) veya H (Fizik) ile tekrar açın", "#1e3a5f")
            self.redraw()
            return

        self._set_status("FİZİK HESAPLANIYOR...", "Gerçek simülasyonlar çalışıyor, bekleyin", "#6d28d9")
        self.root.update_idletasks()

        cand_r = float(self.radius_cm_var.get()) / 100.0
        pil_img, elapsed_ms, n_sims = compute_heatmap_image(
            self.pos, self.theta, self.radii, cand_r, self.cfg, self.scale
        )
        self.heatmap_photo = ImageTk.PhotoImage(pil_img)
        self.heatmap_mode = "physics"
        self.last_phys_hm_ms = elapsed_ms
        sub = f"{n_sims:,} simülasyon • Şimdi Y tuşuna basıp YZ hızını gör!"
        if self.last_ai_hm_ms is not None and self.last_ai_hm_ms > 0:
            sub = f"{n_sims:,} sim • YZ bundan {elapsed_ms / self.last_ai_hm_ms:.1f}× daha hızlıydı!"
        self._set_status(f"GERÇEK FİZİK HARİTASI ({elapsed_ms:.0f} ms)", sub, "#6d28d9")
        self._update_telemetry()
        self.redraw()

    def _draw_stone(
        self,
        x: float,
        y: float,
        th: float,
        r_m: float,
        outline: str = "#f8fafc",
        outline_w: float = 1.6,
        label: Optional[str] = None,
        dashed: bool = False,
        ghost: bool = False,
    ) -> None:
        cx, cy = self._world_to_canvas(x, y)
        rp = r_m * self.scale
        bbox = (cx - rp, cy - rp, cx + rp, cy + rp)
        deg = math.degrees(th)
        dash_opt = (4, 3) if dashed else ()

        if ghost:
            self.canvas.create_arc(
                bbox, start=deg - 90.0, extent=180.0,
                fill="#e11d48", outline="", stipple="gray50"
            )
            self.canvas.create_arc(
                bbox, start=deg + 90.0, extent=180.0,
                fill="#2563eb", outline="", stipple="gray50"
            )
        else:
            self.canvas.create_arc(bbox, start=deg - 90.0, extent=180.0, fill="#e11d48", outline="")
            self.canvas.create_arc(bbox, start=deg + 90.0, extent=180.0, fill="#2563eb", outline="")

        self.canvas.create_oval(bbox, outline=outline, width=outline_w, dash=dash_opt)

        ax0 = cx - math.cos(th) * rp * 0.25
        ay0 = cy + math.sin(th) * rp * 0.25
        ax1 = cx + math.cos(th) * rp * 0.75
        ay1 = cy - math.sin(th) * rp * 0.75
        self.canvas.create_line(ax0, ay0, ax1, ay1, fill="#ffffff", width=1.8, arrow=tk.LAST)

        if label is not None:
            self.canvas.create_text(
                cx, cy - rp - 9, text=label, fill="#cbd5e1", font=("Consolas", 8)
            )

    def redraw(self) -> None:
        self.canvas.delete("all")
        c = self.center_px
        r = self.arena_px

        self.canvas.create_oval(c - r, c - r, c + r, c + r, fill="#162032", outline="")

        for step_cm in (-10, -5, 0, 5, 10):
            val_m = step_cm / 100.0
            half = math.sqrt(max(self.cfg.arena_radius ** 2 - val_m ** 2, 0.0))
            x0, y0 = self._world_to_canvas(val_m, -half)
            x1, y1 = self._world_to_canvas(val_m, half)
            self.canvas.create_line(x0, y0, x1, y1, fill="#233047", width=1)
            x0, y0 = self._world_to_canvas(-half, val_m)
            x1, y1 = self._world_to_canvas(half, val_m)
            self.canvas.create_line(x0, y0, x1, y1, fill="#233047", width=1)

        if self.heatmap_mode is not None and self.heatmap_photo is not None:
            self.canvas.create_image(c, c, image=self.heatmap_photo)

        self.canvas.create_oval(c - r, c - r, c + r, c + r, outline="#a3e635", width=3.0)

        badge_text = f"MAGLY İp Çemberi (Çap: {self.cfg.arena_radius*200:.0f} cm)"
        badge_color = MUTED_TEXT
        if self.heatmap_mode == "ai" and self.last_ai_hm_ms is not None:
            badge_text = f"AKTİF: YAPAY ZEKA HARİTASI  ({self.last_ai_hm_ms:.1f} ms)"
            badge_color = "#4ade80"
        elif self.heatmap_mode == "physics" and self.last_phys_hm_ms is not None:
            badge_text = f"AKTİF: GERÇEK FİZİK HARİTASI  ({self.last_phys_hm_ms:.0f} ms)"
            badge_color = "#c4b5fd"
        self.canvas.create_text(c, c + r + 15, text=badge_text, fill=badge_color, font=("Segoe UI", 9, "bold"))

        if self.last_trails is not None and self.last_trails.shape[0] > 1:
            n_t = self.last_trails.shape[1]
            for i in range(n_t):
                pts = []
                for k in range(self.last_trails.shape[0]):
                    px, py = self._world_to_canvas(
                        float(self.last_trails[k, i, 0]), float(self.last_trails[k, i, 1])
                    )
                    pts.extend((px, py))
                if len(pts) >= 4:
                    col = "#facc15" if (self.last_exploded and i in self.last_colliding_pair) else "#38bdf8"
                    self.canvas.create_line(*pts, fill=col, width=2.0, capstyle=tk.ROUND, smooth=True)

        for i in range(self.pos.shape[0]):
            is_hit = self.last_exploded and (i in self.last_colliding_pair)
            outline = "#facc15" if is_hit else "#f8fafc"
            ow = 3.2 if is_hit else 1.5
            self._draw_stone(
                float(self.pos[i, 0]),
                float(self.pos[i, 1]),
                float(self.theta[i]),
                float(self.radii[i]),
                outline=outline,
                outline_w=ow,
                label=f"#{i}",
            )

        if not self.is_animating and self.hover_world is not None:
            hx, hy = self.hover_world
            r_c = float(self.radius_cm_var.get()) / 100.0
            th_c = math.radians(float(self.angle_deg_var.get()))
            legal = self._is_legal_placement(hx, hy, r_c)
            self._draw_stone(
                hx, hy, th_c, r_c,
                outline="#4ade80" if legal else "#ef4444",
                outline_w=2.0,
                dashed=True,
                ghost=True,
            )


def main() -> None:
    cfg = load_config()
    root = tk.Tk()
    MaglySimulatorApp(root, cfg, initial_stones=8)
    root.mainloop()


if __name__ == "__main__":
    main()
