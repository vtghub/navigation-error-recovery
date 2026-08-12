# Submission checklist

- [ ] Generate 30+ pairs: `python generate_dataset.py --architecture both --num-pairs 40 --output-dir data/synthetic --seed 2026`
- [ ] Validate: `python validate_dataset.py --dataset-dir data/synthetic`
- [ ] Train: `python train_reranker.py --model mlp --dataset-dir data/synthetic --output-weights models/reranker.json`
- [ ] Benchmark fresh held-out data: `python benchmark.py --dataset-dir data/heldout --weights models/reranker.json --output results/heldout.json`
- [ ] Create one success and one honest-failure slide visual with `make_visual_report.py`.
- [ ] Test `infer.py` on a fresh virtual environment using `requirements.txt`.
- [ ] Run `python verify_submission.py` before publishing; it checks the evaluator-facing generator, validator, trained inference path, and repository files.
- [ ] Do not submit the experimental `siamese-cnn-balanced.pt` until it beats the MLP on the hard-profile benchmark.
- [ ] Include `references.md`, model weights, README, generator, inference script, and results in the public repository.
- [ ] Put the observed accuracy, latency, model size, and the exact commit hash in the PDF.
