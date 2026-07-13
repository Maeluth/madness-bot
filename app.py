from __future__ import annotations

import sys
from pathlib import Path


def _import_heavy():
    import gradio as gr
    from PIL import Image
    from config import Config
    from utils.image_utils import load_image, save_image, composite_with_mask
    from pipeline.sampler import ModelSampler
    from pipeline.segmenter import Segmenter
    from pipeline.generator import Generator
    from pipeline.critic import Critic
    from pipeline.strategies import StrategyPack, get_strategies
    from editor import Timeline
    return gr, Image, Config, load_image, save_image, composite_with_mask, ModelSampler, Segmenter, Generator, Critic, StrategyPack, get_strategies, Timeline


def create_ui():
    print("Loading models (30-60s on first launch)...", flush=True)
    gr, Image, Config, load_image, save_image, composite_with_mask, ModelSampler, Segmenter, Generator, Critic, StrategyPack, get_strategies, Timeline = _import_heavy()

    cfg = Config()
    cfg.num_inference_steps = 10

    sampler = ModelSampler(cfg)
    print(f"Device: {sampler.device}", flush=True)
    pipe = sampler.load_sd_pipeline()
    generator = Generator(pipe, cfg)

    segmenter = None
    try:
        segmenter = Segmenter(sampler.device, cfg.sam_model_type)
        segmenter.load()
    except Exception as e:
        print(f"SAM unavailable: {e}", flush=True)

    clip_model, clip_processor = sampler.load_clip()
    critic = Critic(
        clip_model=clip_model,
        clip_processor=clip_processor,
        target_prompt=cfg.target_prompt,
        device=sampler.device,
    )

    strategy_pack = StrategyPack(segmenter, generator)
    all_strategies = get_strategies(strategy_pack)
    strategy_names = list(all_strategies.keys())

    timeline = None

    def _rebuild_gallery():
        if timeline is None:
            return []
        items = []
        for n in _get_flat_nodes():
            if n.image is not None:
                items.append((n.image, f"{n.strategy} ({n.strength:.2f})"))
        return items

    def _get_flat_nodes():
        if timeline is None:
            return []
        seen = set()
        flat = []
        for br in timeline.get_all_branches():
            for n in br:
                if n.id not in seen:
                    seen.add(n.id)
                    flat.append(n)
        return flat

    def _get_history_choices():
        nodes = _get_flat_nodes()
        return [(f"{n.strategy} ({n.strength:.2f}) [{n.id[:6]}]", n.id) for n in nodes]

    def _update_dropdown():
        choices = _get_history_choices()
        if timeline:
            val = timeline.current.id
        else:
            val = None
        return gr.update(choices=choices, value=val)

    def on_load(image_path: str):
        nonlocal timeline
        img = load_image(image_path, (cfg.width, cfg.height))
        timeline = Timeline(img)
        return img, _rebuild_gallery(), _update_dropdown(), "", 0.0, 0.3

    def on_goto(node_id: str):
        nonlocal timeline
        if node_id and timeline and timeline.goto(node_id):
            img = timeline.current_image
            return img, _rebuild_gallery(), _update_dropdown(), f"Restored: {timeline.current.strategy}", timeline.current.score, timeline.current.strength
        return None, _rebuild_gallery(), _update_dropdown(), "", 0.0, 0.3

    def on_apply(strategy: str, strength: float, seed_input: str):
        nonlocal timeline
        if timeline is None:
            return None, _rebuild_gallery(), _update_dropdown(), "Load an image first!", 0.0, 0.3
        node = timeline.add_node(
            strategy=strategy,
            strength=strength,
            seed=int(seed_input) if seed_input.strip() else None,
        )
        parent_img = timeline.nodes[node.parent_id].image
        strategy_fn = all_strategies[strategy]
        params = strategy_fn(parent_img, node.seed)
        prompt = params["prompt"]
        negative = params.get("negative", "")
        mask = params["mask"]

        score_before = critic.score(parent_img)
        result = generator.generate(
            image=parent_img, mask=mask,
            prompt=prompt, negative_prompt=negative,
            strength=strength, seed=node.seed,
        )
        result = composite_with_mask(parent_img, result, mask)
        score_after = critic.score(result)
        timeline.set_node_image(node.id, result, score_after)
        timeline.save_current_snapshot(node)

        return result, _rebuild_gallery(), _update_dropdown(), f"Score: {score_before:.3f} -> {score_after:.3f}", score_after, strength

    def on_random_seed():
        import random
        return str(random.randint(0, 2**31 - 1))

    with gr.Blocks(title="Madness Editor") as app:
        gr.Markdown("# Madness Editor")

        with gr.Row():
            with gr.Column(scale=1):
                image_input = gr.Image(type="filepath", label="Load Image", height=200)
                load_btn = gr.Button("Load", variant="primary")
                strategy_drop = gr.Dropdown(choices=strategy_names, value=strategy_names[0], label="Strategy")
                strength_slider = gr.Slider(minimum=0.05, maximum=0.6, value=0.3, step=0.05, label="Distortion Strength")
                with gr.Row():
                    seed_input = gr.Textbox(label="Seed (empty = random)", value="", scale=2)
                    random_seed_btn = gr.Button("Rnd", scale=0)
                apply_btn = gr.Button("Apply Madness", variant="primary")

            with gr.Column(scale=2):
                current_image = gr.Image(label="Current", height=400, interactive=False)
                score_display = gr.Textbox(label="Score", value="", interactive=False)

        gr.Markdown("### History & Timeline")
        with gr.Row():
            history_drop = gr.Dropdown(label="Restore point", choices=[], value=None, interactive=True, scale=3)
            goto_btn = gr.Button("Restore", scale=1)

        timeline_gallery = gr.Gallery(label="Timeline preview", columns=8, rows=1, height=120, object_fit="contain", allow_preview=False)

        hid_score = gr.Number(value=0.0, visible=False)
        hid_strength = gr.Number(value=0.3, visible=False)

        load_btn.click(on_load, inputs=[image_input], outputs=[current_image, timeline_gallery, history_drop, score_display, hid_score, strength_slider])
        apply_btn.click(on_apply, inputs=[strategy_drop, strength_slider, seed_input], outputs=[current_image, timeline_gallery, history_drop, score_display, hid_score, strength_slider])
        goto_btn.click(on_goto, inputs=[history_drop], outputs=[current_image, timeline_gallery, history_drop, score_display, hid_score, strength_slider])
        random_seed_btn.click(on_random_seed, outputs=[seed_input])

        app.queue(default_concurrency_limit=1)

    return app


if __name__ == "__main__":
    app = create_ui()
    app.queue(default_concurrency_limit=1).launch(share=False, server_name="127.0.0.1", server_port=7860)
