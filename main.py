from __future__ import annotations

import sys
import random
from pathlib import Path

import click

STRATEGY_NAMES = [
    "body_horror", "reality_melt", "impossible_geometry",
    "surreal_addition", "texture_corruption", "dreamlike_blend",
]


def _import_heavy():
    from pipeline.sampler import ModelSampler
    from pipeline.segmenter import Segmenter
    from pipeline.generator import Generator
    from pipeline.critic import Critic
    from pipeline.strategies import StrategyPack, get_strategies
    return ModelSampler, Segmenter, Generator, Critic, StrategyPack, get_strategies


def _import_utils():
    from config import Config
    from utils.seed_utils import set_seed
    from utils.image_utils import load_image, save_image, composite_with_mask
    from utils.logging_utils import IterationLog
    return Config, set_seed, load_image, save_image, composite_with_mask, IterationLog


def _print_strategies(ctx, param, value):
    if not value:
        return
    click.echo("Available strategies:")
    for name in STRATEGY_NAMES:
        click.echo(f"  - {name}")
    ctx.exit()

@click.command()
@click.argument("input_image", type=click.Path(exists=True))
@click.option("--output", "-o", default=None)
@click.option("--iterations", "-i", default=6)
@click.option("--min-iterations", "-m", default=2)
@click.option("--seed", "-s", default=None, type=int)
@click.option("--strategy", "-t", default=None, multiple=True,
              help="Strategies (repeatable): " + ", ".join(STRATEGY_NAMES))
@click.option("--threshold", default=0.02, type=float)
@click.option("--width", default=512, type=int)
@click.option("--height", default=512, type=int)
@click.option("--steps", default=30, type=int)
@click.option("--guidance", default=8.0, type=float)
@click.option("--list-strategies", is_flag=True, is_eager=True, expose_value=False,
              callback=_print_strategies, help="List available strategies and exit")
@click.option("--skip-load", is_flag=True)
@click.option("--no-sam", is_flag=True, help="Skip SAM segmentation (use fallback masks)")
def main(
    input_image, output, iterations, min_iterations, seed,
    strategy, threshold, width, height, steps, guidance,
    skip_load, no_sam,
):

    # lazy imports (avoid torch/numpy at module level)
    Config, set_seed, load_image, save_image, composite_with_mask, IterationLog = _import_utils()

    cfg = Config()
    cfg.max_iterations = iterations
    cfg.min_iterations = min_iterations
    cfg.seed = seed
    cfg.improvement_threshold = threshold
    cfg.width = width
    cfg.height = height
    cfg.num_inference_steps = steps
    cfg.guidance_scale = guidance
    if strategy:
        cfg.strategies = list(strategy)

    cfg.output_dir.mkdir(parents=True, exist_ok=True)

    rng_seed = seed if seed is not None else random.randint(0, 2**31 - 1)
    set_seed(rng_seed)
    click.echo(f"Seed: {rng_seed}")

    click.echo(f"Loading {input_image}...")
    image = load_image(input_image, (cfg.width, cfg.height))
    working = image.copy()

    input_name = Path(input_image).stem
    log = IterationLog(cfg.log_dir)

    ModelSampler, Segmenter, Generator, Critic, StrategyPack, get_strategies = _import_heavy()
    sampler = ModelSampler(cfg)
    click.echo(f"Device: {sampler.device} | Dtype: {sampler.dtype}")

    if skip_load:
        click.echo("Skip-load mode: models not loaded, simulating loop.")
        for i in range(cfg.min_iterations):
            click.echo(f"  Iteration {i+1}/{cfg.max_iterations} (simulated)")
        return

    click.echo("Loading SD inpainting pipeline (may take a while)...")
    pipe = sampler.load_sd_pipeline()
    generator = Generator(pipe, cfg)

    if no_sam:
        click.echo("SAM disabled by --no-sam. Using fallback masks.")
        segmenter = None
    else:
        click.echo("Loading segmenter...")
        segmenter = Segmenter(sampler.device, cfg.sam_model_type)
        try:
            segmenter.load()
        except RuntimeError as e:
            click.echo(f"Warning: SAM not loaded ({e}). Using fallback masks.")
            segmenter = None

    click.echo("Loading CLIP critic...")
    clip_model, clip_processor = sampler.load_clip()
    critic = Critic(
        clip_model=clip_model,
        clip_processor=clip_processor,
        target_prompt=cfg.target_prompt,
        device=sampler.device,
    )

    strategy_pack = StrategyPack(segmenter, generator)
    all_strategies = get_strategies(strategy_pack)
    active_strategies = [s for s in cfg.strategies if s in all_strategies]
    if not active_strategies:
        active_strategies = list(all_strategies.keys())

    click.echo(f"Using strategies: {', '.join(active_strategies)}")
    click.echo(f"Target: '{cfg.target_prompt}'")

    if segmenter is not None:
        click.echo("Segmenting initial image...")
        segmenter.segment_image(working)

    initial_score = critic.score(working)
    click.echo(f"Initial madness score: {initial_score:.4f}")
    best_score = initial_score
    best_image = working
    no_improve = 0

    click.echo(f"Starting madness loop ({cfg.max_iterations} max iterations)...\n")
    for iteration in range(1, cfg.max_iterations + 1):
        strategy_name = random.choice(active_strategies)
        strategy_fn = all_strategies[strategy_name]
        current_seed = random.randint(0, 2**31 - 1)

        click.echo(f"--- Iter {iteration}/{cfg.max_iterations} [{strategy_name}] ---")

        params = strategy_fn(working, current_seed)
        prompt = params["prompt"]
        negative = params.get("negative", "")
        mask = params["mask"]
        control = params.get("control", None)
        mask_type = params.get("mask_type", "unknown")

        score_before = critic.score(working)

        result = generator.generate(
            image=working,
            mask=mask,
            prompt=prompt,
            negative_prompt=negative,
            control_image=control,
            strength=0.85,
            seed=current_seed,
        )

        result = composite_with_mask(working, result, mask)

        score_after = critic.score(result)
        improvement = score_after - score_before

        click.echo(f"  Score: {score_before:.4f} -> {score_after:.4f} ({improvement:+.4f})")

        iter_path = cfg.output_dir / f"{input_name}_iter{iteration:02d}_{strategy_name}.png"
        save_image(result, str(iter_path))

        log.log({
            "iter": iteration,
            "strategy": strategy_name,
            "prompt": prompt,
            "seed": current_seed,
            "mask_type": mask_type,
            "score_before": round(score_before, 6),
            "score_after": round(score_after, 6),
            "score_diff": round(improvement, 6),
            "output_path": str(iter_path),
        })

        if improvement > 0:
            working = result
            no_improve = 0
        else:
            no_improve += 1
            click.echo(f"  No improvement ({no_improve}/{cfg.patience})")

        if score_after > best_score:
            best_score = score_after
            best_image = result

        if iteration >= cfg.min_iterations and no_improve >= cfg.patience:
            click.echo(f"Early stop: no improvement for {cfg.patience} iterations.")
            break

    output_path = output or str(cfg.output_dir / f"{input_name}_madness.png")
    save_image(best_image, output_path)
    click.echo(f"\nDone! Best score: {best_score:.4f}")
    click.echo(f"Saved to: {output_path}")
    click.echo(f"Log: {log.log_dir / f'session_{log.session_id}.csv'}")

    sampler.unload_all()


if __name__ == "__main__":
    main()
