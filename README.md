# Multi-Modal Machine Learning Project

This repository contains the code for our empirical study on image diffusion
models. The scope is intentionally image-only: ImageNet 512x512 with
LightningDiT. The main question is whether sub-quadratic attention can match
full attention without hurting image quality.

## Key Takeaways

- Linear attention is not sufficient for high-quality image diffusion.
- NlogNAttn compresses keys and values while keeping full-resolution queries,
  giving O(N log N) attention.
- On ImageNet 512x512, NlogNAttn reaches image quality comparable to full
  attention while improving inference efficiency.
- 2D RoPE is important for compressed key-value attention.

## Results

The main empirical result is that full attention and NlogNAttn are both strong
on ImageNet 512x512, while linear attention degrades image quality. The sample
figures below show representative outputs from our runs.

<table>
  <tr>
    <td align="center">
      <img src="images/ourspretrain.png" alt="Our pretraining samples" width="100%">
      <br><strong>Ours, pretraining</strong>
    </td>
    <td align="center">
      <img src="images/finetune.png" alt="Our fine-tuning samples" width="100%">
      <br><strong>Ours, fine-tuning</strong>
    </td>
    <td align="center">
      <img src="images/baselinepretrain.png" alt="Baseline pretraining samples" width="100%">
      <br><strong>Baseline, pretraining</strong>
    </td>
  </tr>
</table>

## Repository Layout

- `train.py`: training entrypoint.
- `inference.py`: sampling and evaluation entrypoint.
- `models/attention.py`: full attention, linear attention, and NlogNAttn
  variants.
- `models/lightningdit.py`: model wiring and attention dispatch.
- `tokenizer/`: image tokenizer implementation used by LightningDiT.
- `tools/`: FID and latent utilities.

## Environment

Install dependencies:

```bash
pip install -r requirements.txt
```

For distributed training or inference, make sure `torchrun` is available in the
active environment.

## Data and Checkpoints

Set the paths before running training or inference:

```bash
export DATA_PATH=/path/to/imagenet_latents
export CKPT_PATH=/path/to/lightningdit_checkpoint.pt
export DEMO_CKPT_PATH=/path/to/lightningdit_checkpoint.pt
```

`DATA_PATH` should point to the extracted ImageNet latent dataset. The tokenizer
checkpoint path is configured in `tokenizer/configs/vavae_f16d32.yaml`.

## Training

Pre-training:

```bash
DATA_PATH=/path/to/imagenet_latents bash pretrain.sh
```

Fine-tuning:

```bash
DATA_PATH=/path/to/imagenet_latents bash finetune.sh
```

## Inference

Demo sampling:

```bash
DATA_PATH=/path/to/imagenet_latents \
DEMO_CKPT_PATH=/path/to/lightningdit_checkpoint.pt \
bash inference.sh --demo
```

Evaluation sampling:

```bash
DATA_PATH=/path/to/imagenet_latents \
CKPT_PATH=/path/to/lightningdit_checkpoint.pt \
bash inference.sh
```

## Attention Variants

The codebase exposes several attention implementations:

- `vanilla`: full attention.
- `linear`: linear attention baseline.
- `NlogNd_avg_rope_first`: the main NlogNAttn variant used in the paper.
- `NlogNd_dynamic`: exploratory dynamic variant kept for ablations.

The main study focuses on full attention, linear attention, and NlogNAttn with
2D RoPE.

## License

This project is released under the MIT License. See [LICENSE](LICENSE).
