from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

try:
    import ultralytics
    from ultralytics import YOLO
except ImportError:
    raise SystemExit(
        "Ultralytics is not installed. Run:\n"
        "    pip install -U ultralytics\n"
        "Then re-run this script."
    )

_REPO_ROOT = Path(__file__).resolve().parent
_MIN_ULTRALYTICS = (8, 4, 48)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _parse_version(v: str) -> tuple[int, ...]:
    return tuple(int(p) for p in v.split(".") if p.isdigit())


def _warn_old_ultralytics() -> None:
    cur = _parse_version(ultralytics.__version__)
    if cur < _MIN_ULTRALYTICS:
        print(
            f"WARNING: ultralytics=={ultralytics.__version__} detected. "
            f"Versions < {'.'.join(map(str, _MIN_ULTRALYTICS))} have known "
            f"arg-propagation bugs that can silently drop your optimizer / "
            f"scheduler / patience overrides. Strongly recommended:\n"
            f"    pip install -U ultralytics\n",
            file=sys.stderr,
        )


def _build_override_cfg(args: argparse.Namespace, data_yaml: Path) -> dict[str, Any]:
    """Resolved kwargs dict. Anything we want to be authoritative for this
    run goes here — it'll be written to yaml and passed via `cfg=`."""
    cfg: dict[str, Any] = {
        # core
        "data": str(data_yaml),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "device": args.device,
        "workers": args.workers,
        "project": str(args.project),
        "name": args.name,
        "exist_ok": args.exist_ok,
        "seed": args.seed,
        "deterministic": True,
        # optimizer & schedule (stability fixes)
        "optimizer": args.optimizer,
        "lr0": args.lr0,
        "lrf": args.lrf,
        "momentum": args.momentum,
        "weight_decay": args.weight_decay,
        "warmup_epochs": args.warmup_epochs,
        "warmup_momentum": args.warmup_momentum,
        "warmup_bias_lr": args.warmup_bias_lr,
        "cos_lr": args.cos_lr,
        # early stop / checkpointing
        "patience": args.patience,
        "save_period": args.save_period,
        # loss weights — v3 defaults:
        #   box bumped 7.5 -> 9.0  (P2 head emits many more positive anchors
        #                           per tiny GT; localisation needs more pull)
        #   dfl forced to 0        (yolo26 reg_max=1, DFL is effectively off;
        #                           non-zero weight just adds a constant)
        "box": args.box_gain,
        "cls": args.cls_gain,
        "dfl": args.dfl_gain,
        # augmentation — v3 defaults tuned for camouflage / partial occlusion:
        #   hsv_h 0.015 -> 0.03    (hue jitter forces invariance to colour-
        #                           blend backgrounds)
        #   hsv_s 0.7   -> 0.8     (a touch more saturation jitter)
        #   mixup 0.0   -> 0.1     (synthetic partial-overlap signal mimics
        #                           tree-cover occlusion patterns)
        "hsv_h": args.hsv_h,
        "hsv_s": args.hsv_s,
        "hsv_v": args.hsv_v,
        "degrees": 0.0,
        "translate": 0.1,
        "scale": 0.5,
        "shear": 0.0,
        "perspective": 0.0,
        "flipud": 0.0,
        "fliplr": 0.5,
        "mosaic": args.mosaic,
        "mixup": args.mixup,
        "copy_paste": 0.0,
        "close_mosaic": args.close_mosaic,
        # AMP & misc
        "amp": True,
        "plots": True,
        "save": True,
        "val": True,
        "verbose": True,
    }

    if args.freeze > 0:
        cfg["freeze"] = args.freeze
    if args.fraction < 1.0:
        cfg["fraction"] = args.fraction
    if args.resume:
        cfg["resume"] = True
    return cfg


def _write_override_yaml(cfg: dict[str, Any], out_dir: Path) -> Path:
    """Emit the resolved cfg to YAML. Passing this via `cfg=` to
    `model.train()` makes Ultralytics read these values AFTER the
    checkpoint's bundled args.yaml, so they cannot be silently shadowed."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = out_dir / "_run_overrides.yaml"
    lines: list[str] = []
    for k, v in cfg.items():
        if isinstance(v, bool):
            lines.append(f"{k}: {str(v).lower()}")
        elif isinstance(v, (int, float)):
            lines.append(f"{k}: {v}")
        elif v is None:
            lines.append(f"{k}: null")
        else:
            sv = str(v)
            if any(ch in sv for ch in (":", "#", "\\", " ")):
                sv = sv.replace("\\", "/")
                sv = f'"{sv}"'
            lines.append(f"{k}: {sv}")
    cfg_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return cfg_path


def _print_resolved(label: str, cfg: dict[str, Any]) -> None:
    print(f"\n========== {label} ==========")
    for k in sorted(cfg.keys()):
        print(f"  {k:>18} = {cfg[k]}")
    print("=" * (22 + len(label)))
    print()


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Train YOLO on final_drone_dataset — stable recipe, "
        "A100-friendly defaults (batch/workers/lr0), arg-propagation guarded, "
        "v3-architecture aware. On 8 GB GPUs pass --batch 8 --workers 2 --lr0 0.003.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # --- IO ---
    ap.add_argument(
        "--data",
        type=Path,
        default=Path(r"D:\drone_det\final_drone_dataset\data.yaml"),
    )
    ap.add_argument(
        "--model",
        type=str,
        default="yolo26s-drone-640-v3.yaml",
        help="Either a .pt (loads weights directly) or a .yaml (builds the "
        "arch; combine with --warmstart to transfer matching tensors from a "
        ".pt). Default is our v3 custom arch.",
    )
    ap.add_argument(
        "--warmstart",
        type=str,
        default="yolo26s.pt",
        help="Optional .pt to transfer matching weights from after building "
        "--model. Only used when --model is a .yaml. Use a public "
        "yolo26s.pt for a cold start, or a previous run's best.pt to "
        "iterate. Set to '' (empty) to disable.",
    )
    ap.add_argument(
        "--project",
        type=Path,
        default=_REPO_ROOT / "runs" / "detect",
    )
    ap.add_argument("--name", type=str, default="final_drone_v3_heavy")
    ap.add_argument("--exist-ok", action="store_true", dest="exist_ok")

    # --- core training (A100 defaults; override for small GPUs) ---
    ap.add_argument(
        "--epochs",
        type=int,
        default=200,
        help="v3 has deeper attention + larger param count; it genuinely "
        "benefits from 200 epochs whereas stock yolo26 plateaus near 100.",
    )
    ap.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="640 keeps the resolution drones need. --lite drops this to 512.",
    )
    ap.add_argument(
        "--batch",
        type=int,
        default=32,
        help="Mini-batch size. Default 32 targets A100 40 GB + yolo26s-drone-640-v3 "
        "@ imgsz=640 (AMP on). A100 80 GB often fits 48–64. OOM: try 24, 16, or "
        "--lite. 8 GB desktop: use --batch 8 (or 6).",
    )
    ap.add_argument(
        "--lite",
        action="store_true",
        help="Lite profile: imgsz=512 and doubles the default batch (32→64) "
        "when you have not changed --batch from the A100 default.",
    )
    ap.add_argument(
        "--auto-batch",
        action="store_true",
        dest="auto_batch",
        help="Override --batch with -1 (AutoBatch). Use only as a deliberate "
        "fallback if explicit batch values keep OOMing.",
    )
    ap.add_argument("--device", default="0")
    ap.add_argument(
        "--workers",
        type=int,
        default=8,
        help="DataLoader workers. Default 8 suits A100 Linux/Colab. Windows / "
        "low CPU: try 2–4.",
    )

    # --- optimizer & schedule ---
    ap.add_argument(
        "--optimizer",
        type=str,
        default="SGD",
        choices=["SGD", "Adam", "AdamW", "RMSProp"],
        help="DO NOT use 'auto'. Auto resolved to MuSGD last time and was "
        "the proximate cause of the mAP collapse at batch=6.",
    )
    ap.add_argument(
        "--lr0",
        type=float,
        default=0.004,
        help="Base LR. Default 0.004 pairs with batch=32 on A100 (slightly up "
        "from 0.003 @ batch 8). If you drop to --batch 8 on a small GPU, use "
        "--lr0 0.003 again.",
    )
    ap.add_argument("--lrf", type=float, default=0.01)
    ap.add_argument("--momentum", type=float, default=0.937)
    ap.add_argument(
        "--weight-decay", type=float, default=0.0005, dest="weight_decay"
    )
    ap.add_argument(
        "--warmup-epochs",
        type=float,
        default=10.0,
        dest="warmup_epochs",
        help="v3 default 10 (was 5). v3 has ~10 freshly-initialised C2PSA "
        "blocks; 5-epoch warmup is too short for the softmax to find a "
        "useful attention pattern.",
    )
    ap.add_argument(
        "--warmup-momentum", type=float, default=0.8, dest="warmup_momentum"
    )
    ap.add_argument(
        "--warmup-bias-lr",
        type=float,
        default=0.05,
        dest="warmup_bias_lr",
        help="Default 0.1 is too hot for a freshly-initialised single-class "
        "head bias. 0.05 calms the cls-bias drift behind the last collapse.",
    )
    _cos = ap.add_mutually_exclusive_group()
    _cos.add_argument("--cos-lr", dest="cos_lr", action="store_true")
    _cos.add_argument("--no-cos-lr", dest="cos_lr", action="store_false")
    ap.set_defaults(cos_lr=True)

    # --- loss weights (v3 tuned) ---
    ap.add_argument(
        "--box-gain",
        type=float,
        default=9.0,
        dest="box_gain",
        help="v3 default 9.0 (stock 7.5). P2 head emits many more positive "
        "anchors per tiny ground truth; localisation needs more weight.",
    )
    ap.add_argument(
        "--cls-gain",
        type=float,
        default=0.5,
        dest="cls_gain",
    )
    ap.add_argument(
        "--dfl-gain",
        type=float,
        default=0.0,
        dest="dfl_gain",
        help="v3 default 0.0 (stock 1.5). YOLO26 sets reg_max=1, so DFL is "
        "effectively off; non-zero weight just adds a constant to the loss.",
    )

    # --- augmentation (v3 tuned for camouflage + partial occlusion) ---
    ap.add_argument(
        "--hsv-h",
        type=float,
        default=0.03,
        dest="hsv_h",
        help="v3 default 0.03 (stock 0.015). More hue jitter -> invariance "
        "to color-blending backgrounds (tree canopy, urban clutter).",
    )
    ap.add_argument(
        "--hsv-s",
        type=float,
        default=0.8,
        dest="hsv_s",
    )
    ap.add_argument(
        "--hsv-v",
        type=float,
        default=0.4,
        dest="hsv_v",
    )
    ap.add_argument(
        "--mosaic",
        type=float,
        default=0.6,
        help="Mosaic probability. Default 1.0 is brutal for small aerial "
        "drones and also spikes VRAM. 0.6 keeps the benefit, calmer memory.",
    )
    ap.add_argument(
        "--mixup",
        type=float,
        default=0.1,
        help="v3 default 0.1 (stock 0.0). Synthetic two-sample overlay "
        "mimics tree-cover occlusion patterns the model needs to learn.",
    )
    ap.add_argument(
        "--close-mosaic", type=int, default=20, dest="close_mosaic"
    )

    # --- early stop / checkpointing ---
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument(
        "--save-period", type=int, default=1, dest="save_period",
        help="Save every N epochs. 1 = every epoch = full recovery granularity.",
    )

    # --- two-stage / fine-tune controls ---
    ap.add_argument("--freeze", type=int, default=0)
    ap.add_argument(
        "--stage1-epochs",
        type=int,
        default=0,
        dest="stage1_epochs",
        help="If >0, run a frozen-backbone (freeze=10) stage 1 for this many "
        "epochs at a slightly higher LR, then resume unfrozen for the rest. "
        "Only meaningful when there's a warm-started backbone — auto-skipped "
        "with a warning otherwise.",
    )

    # --- smoke test ---
    ap.add_argument(
        "--smoke",
        action="store_true",
        help="~30-min pipeline smoke test: 5 epochs, 5%% of data, mosaic off.",
    )
    ap.add_argument("--fraction", type=float, default=1.0)

    # --- misc ---
    ap.add_argument(
        "--resume",
        action="store_true",
        help="Resume a previous run from a checkpoint. --model MUST be a .pt "
        "(typically <run_dir>/weights/last.pt). All hyperparameters (batch, "
        "lr0, augs, scheduler position, ...) are read from the prior run's "
        "args.yaml — the script's own argparse defaults are intentionally "
        "skipped on resume so they cannot silently clobber the saved "
        "optimizer/scheduler state.",
    )
    ap.add_argument("--seed", type=int, default=0)

    args = ap.parse_args()

    if args.lite:
        if args.imgsz == 640:
            args.imgsz = 512
        if args.batch == 32:
            args.batch = 64
        elif args.batch == 8:
            args.batch = 16
        print(f"--- LITE PROFILE: imgsz={args.imgsz} batch={args.batch} ---")

    if args.auto_batch:
        args.batch = -1

    if args.smoke:
        print("--- SMOKE MODE: 5 epochs, 5% of data, mosaic off ---")
        args.epochs = 5
        args.fraction = 0.05
        args.mosaic = 0.0
        args.close_mosaic = 0
        args.warmup_epochs = min(args.warmup_epochs, 2.0)
        args.mixup = 0.0
        args.patience = 5
        args.name = args.name + "_smoke"

    if args.warmstart == "":
        args.warmstart = None

    data_yaml = args.data.resolve()
    if not data_yaml.is_file():
        raise SystemExit(f"Missing data yaml: {data_yaml}")

    _warn_old_ultralytics()

    project_dir = args.project.resolve()
    args.project = project_dir
    run_dir = project_dir / args.name

    is_yaml_arch = args.model.lower().endswith((".yaml", ".yml"))
    will_warmstart = is_yaml_arch and bool(args.warmstart)

    if args.warmstart and not is_yaml_arch:
        print(
            f"NOTE: --warmstart is set but --model is a .pt; ignoring "
            f"--warmstart (the .pt already carries weights).",
            file=sys.stderr,
        )
        args.warmstart = None

    if args.resume:
        if is_yaml_arch:
            raise SystemExit(
                "--resume requires --model to point at a .pt checkpoint "
                "(typically <run_dir>/weights/last.pt). You passed a .yaml "
                "architecture file, which has no optimizer/scheduler state "
                "to resume from."
            )
        if not Path(args.model).is_file():
            raise SystemExit(
                f"--resume specified but checkpoint not found: {args.model}"
            )
        if args.stage1_epochs > 0:
            print(
                "NOTE: --stage1-epochs is ignored when --resume is set "
                "(can't re-run a frozen warmup on a mid-training checkpoint).",
                file=sys.stderr,
            )

    print(f"Data:       {data_yaml}")
    print(f"Model:      {args.model}"
          f"{'  (custom arch)' if is_yaml_arch else '  (pretrained .pt)'}")
    if will_warmstart:
        print(f"Warm-start: {args.warmstart}")
    print(f"Project:    {project_dir}")
    print(f"Run:        {run_dir}")
    print(f"Ultralytics version: {ultralytics.__version__}")

    base_cfg = _build_override_cfg(args, data_yaml)

    if args.stage1_epochs > 0 and not args.resume:
        if is_yaml_arch and not args.warmstart:
            print(
                "WARNING: --stage1-epochs requested but --model is a .yaml "
                "with no --warmstart. Freezing a random-initialised backbone "
                "is meaningless; skipping stage 1.",
                file=sys.stderr,
            )
            _run_train(args.model, base_cfg, run_dir,
                       label="TRAIN", warmstart=args.warmstart)
        else:
            stage1_cfg = dict(base_cfg)
            stage1_cfg["epochs"] = args.stage1_epochs
            stage1_cfg["freeze"] = 10
            stage1_cfg["lr0"] = max(args.lr0 * 2.0, 0.005)
            stage1_cfg["warmup_epochs"] = min(args.warmup_epochs, 2.0)
            stage1_cfg["close_mosaic"] = 0
            _run_train(args.model, stage1_cfg, run_dir,
                       label="STAGE 1 — frozen body",
                       warmstart=args.warmstart)

            last_pt = run_dir / "weights" / "last.pt"
            if not last_pt.is_file():
                raise SystemExit(
                    f"Stage 1 finished but {last_pt} is missing. Cannot "
                    "start stage 2."
                )
            stage2_cfg = dict(base_cfg)
            stage2_cfg["resume"] = True
            stage2_cfg["freeze"] = 0
            _run_train(str(last_pt), stage2_cfg, run_dir,
                       label="STAGE 2 — unfrozen")
    else:
        _run_train(args.model, base_cfg, run_dir,
                   label="TRAIN", warmstart=args.warmstart)

    best_pt = run_dir / "weights" / "best.pt"
    print(f"\nDone. Best weights typically at: {best_pt}")


def _run_train(weights: str, cfg: dict[str, Any], run_dir: Path,
               label: str, warmstart: str | None = None) -> None:
    is_resume = bool(cfg.get("resume"))

    if is_resume:
        # Native Ultralytics resume: load the .pt checkpoint and let
        # Ultralytics read the saved args.yaml from the prior run dir.
        # We intentionally do NOT pass cfg= here — passing this script's
        # argparse-resolved values would silently clobber the saved
        # batch / lr0 / scheduler-position / aug state and effectively
        # re-hyperparameterize the run. The only override allowed is the
        # data path (common Colab case: dataset re-extracted to a new
        # path between sessions).
        print(f"\n========== {label} (RESUME) ==========")
        print(f"Resuming from:    {weights}")
        print( "Hyperparameters:  read from prior run's args.yaml "
               "(script overrides intentionally skipped on resume).")
        print(f"Data override:    {cfg['data']}")
        print("=" * (24 + len(label)))
        print()

        model = YOLO(weights)
        results = model.train(resume=True, data=cfg["data"])
    else:
        _print_resolved(f"{label} (resolved cfg before train)", cfg)
        cfg_path = _write_override_yaml(cfg, run_dir)
        print(f"Wrote override cfg: {cfg_path}")

        model = YOLO(weights)

        if warmstart:
            wp = Path(warmstart)
            if not wp.is_file():
                print(
                    f"NOTE: warm-start file '{wp}' not found locally; "
                    "Ultralytics will try to download a matching public "
                    "checkpoint.",
                    file=sys.stderr,
                )
            print(f"Warm-starting matching tensors from: {warmstart}")
            try:
                model.load(str(warmstart))
            except Exception as exc:
                print(
                    f"WARNING: warm-start failed ({exc}). Continuing with "
                    "random initialisation for the entire model.",
                    file=sys.stderr,
                )

        results = model.train(cfg=str(cfg_path))

    try:
        resolved_args = getattr(model.trainer, "args", None)
        if resolved_args is not None:
            (run_dir / "_resolved_trainer_args.json").write_text(
                json.dumps(vars(resolved_args), indent=2, default=str),
                encoding="utf-8",
            )
    except Exception as exc:
        print(f"(note: could not snapshot trainer args: {exc})")

    if results is not None:
        print(
            f"{label} finished. Metrics: "
            f"{getattr(results, 'results_dict', '<n/a>')}"
        )


if __name__ == "__main__":
    main()
