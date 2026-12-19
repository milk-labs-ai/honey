# Honey 30B 🍯

Honey is Milk Labs’ text-only build of Meta Muse-Glimmer-1.5-30B. It combines RHT-512, 16-dimensional E8×E8 weight packing, and a rank-16 adapter trained on FineSwarms-Math.

The packed build takes **12.50 GiB on disk**, down from **28.84 GiB** for the unpacked E8 build. All **417 quantized matrices** round-trip bit-for-bit. This repo contains the reference code; model weights are packaged separately.

## Reference runtime

The reference code uses PyTorch. Install Python 3.12, PyTorch for your device, and the packages in `requirements.txt`. For an unpacked checkpoint, run a CPU smoke test:

```sh
python -m pip install -r requirements.txt
python mac_m5_mlx/run_muse_e8_swarm.py --ckpt-dir /path/to/checkpoint --streaming --device cpu --prompt 'The capital of France is'
```

This command runs one next-token prediction. See the [format notes](docs/FORMAT.md) and [research report](docs/muse-glimmer-30b-compression-and-swarm-report.md) for the reference format and rebuild details.

## License and credits

Milk Labs code is Apache-2.0. Honey uses [Meta Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) at revision `4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa`. The adapter was trained on [FineSwarms-Math](https://huggingface.co/datasets/HuggingFaceSwarms/FineSwarms-Math), which includes CC BY 4.0 AoPS samples from [NVIDIA Nemotron-SFT-Math-v4](https://huggingface.co/datasets/nvidia/Nemotron-SFT-Math-v4). See [LICENSE](LICENSE) and [NOTICE](NOTICE).
