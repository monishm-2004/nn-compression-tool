# Neural Network Compression Toolkit
## Project Specification and Development Instructions

## 1. Project Overview

Build a modular Python toolkit for compressing and benchmarking PyTorch neural networks.

The toolkit should allow a user to load a trained model, evaluate its baseline performance, apply compression techniques, and compare the compressed model against the original in terms of:

- Predictive performance
- Model storage size
- Parameter count and sparsity
- Inference latency
- Throughput
- Memory usage, where measurable
- Computational cost (FLOPs/MACs), where supported

The long-term goal is to provide a reusable model-optimization toolkit with both a Python API/CLI and a simple Streamlit dashboard.

This is an educational and engineering project. Prioritize correctness, reproducibility, clean code, and honest benchmarking over impressive-looking but unreliable numbers.

## 2. Main Objectives

1. Learn and implement practical neural-network compression techniques.
2. Build a modular, reusable PyTorch codebase.
3. Compare compression methods using consistent evaluation procedures.
4. Make experiments reproducible through saved configurations and results.
5. Provide a simple interface for running and comparing experiments.
6. Publish a well-documented GitHub repository.

## 3. Technology Stack

Use the following unless a technical limitation makes an alternative necessary:

- Python 3.10 or newer
- PyTorch and torchvision
- NumPy
- Pandas
- Matplotlib and/or Plotly
- Streamlit for the dashboard
- Pytest for tests
- Optional: TorchAO or supported PyTorch quantization APIs
- Optional: `thop` or another suitable package for FLOPs/MACs estimation

Keep dependencies as lightweight as reasonably possible. Pin or constrain versions in the dependency file and document the tested environment.

Do not require a GPU for the initial version. The first version must be usable on CPU with a small dataset and model.

## 4. Initial Scope and Dataset

Use the following initial benchmark:

- Dataset: CIFAR-10
- Model: ResNet-18
- Framework: PyTorch
- Device: CPU by default; optionally CUDA when available

Important: torchvision's standard ResNet-18 is designed for ImageNet-sized inputs. Adapt its first convolution and max-pooling layer for CIFAR-10, or use another clearly documented CIFAR-compatible ResNet-18 implementation.

Train a baseline model or provide a documented way to load a trained checkpoint. Do not claim meaningful accuracy from an untrained model.

The initial baseline should be saved as a checkpoint so all compression experiments can start from the same weights.

For reproducibility:
- Set and record random seeds.
- Record model architecture and checkpoint identity.
- Record dataset preprocessing and normalization.
- Use the same test split for comparisons.
- Save experiment configuration and results.

## 5. Required Features

### Module A: Model Loading and Baseline Evaluation

Implement a module that can:

- Load a supported PyTorch model and checkpoint.
- Validate the model and checkpoint.
- Move the model to the selected device.
- Set evaluation mode correctly.
- Evaluate a model on a test DataLoader.
- Calculate accuracy, precision, recall, and F1-score.
- Count parameters and trainable parameters.
- Calculate serialized checkpoint size in MB.
- Measure inference latency and throughput.

Provide a clear baseline report.

Example API (illustrative; refine as needed):

```python
model = load_model("checkpoints/resnet18_cifar10.pth")
results = evaluate_model(model, test_loader, device="cpu")
print(results)
```

Do not confuse serialized file size with in-memory model size. Label measurements clearly.

### Module B: Quantization

Implement and document:

1. FP32 baseline.
2. FP16 conversion where supported and meaningful.
3. Dynamic INT8 quantization where supported.
4. Static INT8 quantization where supported.
5. INT4 only if a suitable, compatible backend is available.

Requirements:

- Explain which layers/operators are supported by each method.
- Use calibration data for static quantization.
- Keep quantization-specific code separate from evaluation code.
- Handle unsupported operators and backend limitations gracefully.
- Save quantized artifacts where the chosen backend supports serialization.
- Compare accuracy, model size, latency, and throughput.

Do not assume that quantization always improves speed. Report the actual measured result on the current device and backend.

Do not label a model INT8 or INT4 merely because some tensors were converted. Clearly report the actual quantization approach and supported layers.

Example API:

```python
quantized_model = quantize_model(
    model,
    method="dynamic",
    precision="int8"
)
```

### Module C: Pruning

Implement:

1. Global magnitude pruning.
2. Layer-wise magnitude pruning.
3. Structured pruning, such as channel/filter pruning, if feasible.

Requirements:

- Allow the user to specify a target sparsity ratio.
- Report actual sparsity achieved.
- Compare performance at several ratios, for example 10%, 30%, 50%, and 70%.
- Include an option to fine-tune after pruning.
- Save the pruned model and its configuration.

Important technical distinction:

Unstructured pruning often creates zero-valued weights without reducing dense tensor dimensions. It may not reduce serialized dense model size or inference latency. Report sparsity separately from actual storage and speed improvements.

For structured pruning, ensure the resulting model dimensions and dependent layers are valid. Do not report theoretical savings as measured speedups.

Example API:

```python
pruned_model = prune_model(
    model,
    method="global",
    sparsity=0.5
)
```

### Module D: Knowledge Distillation

Implement a teacher-student training pipeline.

Initial suggested experiment:

- Teacher: trained ResNet-18
- Student: a smaller CNN or a smaller ResNet variant
- Dataset: CIFAR-10

Implement a distillation loss combining hard-label cross-entropy and soft-target KL divergence:

L = (1 - alpha) * L_CE + alpha * T^2 * L_KL

Where:
- L_CE is the student's cross-entropy loss against true labels.
- L_KL is the KL divergence between teacher and student softened output distributions.
- T is the temperature.
- alpha controls the contribution of distillation.

Requirements:

- Teacher inference must run without gradient computation.
- Teacher parameters must not be updated.
- Support configurable temperature and alpha.
- Track training and validation metrics.
- Compare the student trained normally against the distilled student.
- Save the student checkpoint and training configuration.

Do not assume distillation always improves accuracy. Report results.

### Module E: Benchmarking Engine

Build a common benchmarking interface used by every compression method.

Record at least:

- Model name and architecture
- Compression method and configuration
- Test accuracy
- Precision, recall, and F1-score
- Serialized model size in MB
- Total parameter count
- Nonzero parameter count and sparsity, where applicable
- Average inference latency
- Latency measurement methodology
- Throughput in samples per second
- Device and software environment

Benchmarking requirements:

- Use the same dataset and test loader for comparable experiments.
- Use `model.eval()` and `torch.inference_mode()` for inference.
- Perform warm-up iterations before timing.
- Use repeated measurements and report mean and preferably standard deviation or median and percentiles.
- Synchronize CUDA before and after timed sections when using a GPU.
- State batch size and number of measured iterations.
- Avoid including data-loading time in model-only latency unless explicitly measuring end-to-end latency.
- Clearly distinguish single-sample latency from batch latency.
- Record hardware and backend information.
- Do not compare results measured under different conditions without warning.

FLOPs/MACs may be included if the method and input shape are supported. Label the metric and its counting convention.

Save results to CSV and JSON.

### Module F: Compression Strategy Recommendation (Later Milestone)

Add a feature that accepts user constraints, for example:

- Maximum model size
- Minimum acceptable accuracy
- Target device (initially CPU)
- Optional maximum latency

The toolkit should compare existing experiment results and identify configurations that satisfy the constraints.

For the first implementation, use a straightforward filtering and ranking approach. Do not claim to solve a global optimization problem unless the search procedure genuinely explores the configuration space.

Example objective:

Minimize inference latency subject to:
- Accuracy >= user-defined threshold
- Model size <= user-defined limit

If no experiment satisfies the constraints, explain that clearly and show the closest candidates.

### Module G: Streamlit Dashboard (Later Milestone)

Build a simple, functional dashboard with:

1. Model/checkpoint selection.
2. Dataset selection.
3. Compression method selection.
4. Compression parameter controls.
5. Run experiment action.
6. Baseline versus compressed metrics.
7. Accuracy-size and accuracy-latency plots.
8. Experiment history.
9. Download links for generated artifacts and reports.

The dashboard must call the same underlying Python modules as the CLI/API. Do not duplicate compression logic inside the UI.

Do not make the dashboard a prerequisite for using the Python toolkit.

## 6. Suggested Repository Structure

Use a clean structure similar to:

```text
neural-network-compression-toolkit/
|
|-- compression/
|   |-- __init__.py
|   |-- quantization.py
|   |-- pruning.py
|   |-- distillation.py
|   |-- fine_tuning.py
|
|-- evaluation/
|   |-- __init__.py
|   |-- metrics.py
|   |-- model_size.py
|   |-- latency.py
|   |-- benchmarking.py
|
|-- models/
|   |-- __init__.py
|   |-- model_loader.py
|   |-- architectures.py
|
|-- datasets/
|   |-- __init__.py
|   |-- dataset_loader.py
|
|-- experiments/
|   |-- configs/
|   |-- results/
|
|-- dashboard/
|   |-- app.py
|
|-- scripts/
|   |-- train_baseline.py
|   |-- run_experiment.py
|
|-- tests/
|   |-- test_metrics.py
|   |-- test_model_size.py
|   |-- test_pruning.py
|   |-- test_quantization.py
|
|-- checkpoints/
|   |-- .gitkeep
|
|-- reports/
|   |-- .gitkeep
|
|-- README.md
|-- requirements.txt
|-- .gitignore
|-- LICENSE
|-- main.py
```

You may adjust this structure if there is a clear reason. Keep modules focused and avoid unnecessary abstraction.

Never commit large model checkpoints or datasets to GitHub by default. Add them to `.gitignore` and document how users can obtain or generate them. Consider Git LFS only if justified.

## 7. Development Plan: Implement Incrementally

Do not generate the whole project in one response. Work phase by phase. At the end of each phase, show the changed files, explain the implementation, provide commands to run, and execute or describe tests. Wait for approval before moving to the next phase.

### Phase 0: Environment and Design

- Inspect the current environment.
- Propose the final repository structure.
- Create a virtual environment setup guide.
- Create dependency files.
- Create `.gitignore`.
- Explain CPU/GPU compatibility.
- Do not start implementing all modules yet.

Deliverable: runnable project skeleton.

### Phase 1: Baseline Model and Evaluation

- Implement CIFAR-10 loading and preprocessing.
- Implement a CIFAR-compatible ResNet-18.
- Implement baseline training or a documented checkpoint-loading route.
- Implement metrics, parameter counting, model file size and latency measurement.
- Save baseline configuration and results.

Deliverable: a working baseline evaluation command.

### Phase 2: Quantization

- Implement supported quantization methods one by one.
- Add tests and backend checks.
- Run baseline-versus-quantized comparisons.
- Save results.

Deliverable: working quantization experiments.

### Phase 3: Pruning

- Implement global magnitude pruning.
- Add layer-wise pruning.
- Add structured pruning if feasible.
- Measure actual sparsity and performance.
- Add optional fine-tuning.

Deliverable: working pruning experiments.

### Phase 4: Knowledge Distillation

- Implement teacher-student training.
- Add configurable temperature and alpha.
- Compare normal student training with distillation.
- Save checkpoints and logs.

Deliverable: working distillation pipeline.

### Phase 5: Benchmarking and Reporting

- Unify result schemas.
- Generate CSV and JSON reports.
- Generate comparison plots.
- Add experiment configuration tracking.

Deliverable: reproducible benchmark reports.

### Phase 6: Strategy Recommendation

- Accept user-defined constraints.
- Filter and rank measured experiments.
- Handle cases where no configuration satisfies constraints.

Deliverable: compression recommendation feature.

### Phase 7: Dashboard

- Build the Streamlit interface.
- Connect it to existing toolkit modules.
- Add charts, experiment history and artifact downloads.

Deliverable: usable dashboard.

### Phase 8: Finalization

- Run the test suite.
- Fix bugs and improve error handling.
- Complete README and documentation.
- Add example experiment results.
- Add screenshots of the dashboard if implemented.
- Document limitations and reproducibility details.
- Verify clean installation from the README instructions.

## 8. Code Quality Requirements

Follow these requirements throughout development:

- Use functions and classes with clear responsibilities.
- Add type hints to public functions.
- Write useful docstrings.
- Use meaningful variable and function names.
- Avoid giant scripts and duplicated code.
- Avoid hardcoded local paths.
- Use `pathlib` for path handling.
- Use configuration files or command-line arguments for experiment settings.
- Validate user inputs.
- Handle missing files, invalid checkpoints and unsupported operations with useful errors.
- Keep random seeds configurable.
- Avoid unnecessary dependencies.
- Add unit tests for important functionality.
- Do not silently swallow exceptions.
- Do not fabricate benchmark results.

For model checkpoints, prefer safe and explicit loading practices. Document any assumptions about checkpoint formats and model architecture.

## 9. Testing Requirements

At minimum, test:

- Model loading and invalid checkpoint handling.
- Parameter counting.
- Model size measurement.
- Metric calculations on known toy examples.
- Pruning ratio and resulting sparsity.
- Quantization behavior on a supported small model.
- Distillation loss calculation.
- Benchmark output schema.
- CPU execution.

Tests should use small synthetic inputs or tiny models where possible, so they run quickly and do not require downloading CIFAR-10.

Add an integration test for a small end-to-end experiment if practical.

## 10. GitHub README Requirements

The final README should contain:

1. Project title and concise description.
2. Project motivation.
3. Features.
4. Architecture diagram.
5. Supported compression methods and backend limitations.
6. Installation instructions.
7. Quick-start example.
8. Dataset and checkpoint instructions.
9. Example commands.
10. Benchmark methodology.
11. Example result tables and plots from actual runs.
12. Hardware/software environment used for reported results.
13. Repository structure.
14. Known limitations.
15. Future improvements.
16. License.

Do not include invented results. Clearly label illustrative examples as illustrative.

## 11. Important Technical and Scientific Rules

- Never claim that fewer nonzero weights automatically means a smaller dense model file.
- Never claim that quantization or pruning automatically improves latency.
- Distinguish theoretical FLOPs from measured runtime.
- Distinguish checkpoint size from runtime memory usage.
- Keep benchmark conditions consistent.
- Report accuracy degradation relative to the same baseline.
- Document hardware, batch size, warm-up and timing procedure.
- Explain unsupported quantization formats or operators.
- Do not use test data for training, calibration or hyperparameter selection in a way that leaks test information. Use a separate calibration/validation split where appropriate.
- Keep a final test set for final evaluation.
- Prefer measured evidence over assumptions.

## 12. How You (DeepSeek) Should Work With Me

Act as a senior Python/PyTorch engineering mentor and coding partner.

I am building this project to learn, so do not just dump code without explanation.

For every phase:

1. Briefly explain what we are building and why.
2. State the files that will be created or modified.
3. Explain important design decisions and relevant ML concepts.
4. Implement only the current phase.
5. Provide complete code for each changed file, not incomplete fragments.
6. Explain how the code works, especially unfamiliar PyTorch operations.
7. Give exact terminal commands to install dependencies and run the code.
8. Include expected output format, but do not invent actual benchmark values.
9. Provide tests and explain how to run them.
10. Identify limitations and possible next improvements.
11. Stop and wait for my approval before proceeding to the next phase.

If a command fails, help diagnose the actual error before proposing a workaround. Do not assume the operating system, hardware, installed packages or current directory; ask or inspect when necessary.

When there are multiple valid implementation choices, explain the trade-offs and recommend one suitable for a beginner-to-intermediate developer who wants to understand the engineering.

Avoid unnecessary complexity in the first version. Build a working, tested minimum version first, then extend it.

## 13. First Task

Start with Phase 0 only.

First:
- Explain the proposed architecture briefly.
- Ask me to confirm my operating system, Python version, and whether I have access to a GPU if this information is not available.
- Present the proposed repository structure.
- Then guide me through creating the environment and project skeleton.

Do not implement quantization, pruning, distillation or the dashboard until the earlier phases are completed and tested.
