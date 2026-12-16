# GPU preflight for typed-choice repair

The final replay was executed in the host environment with the following direct PyTorch check:

```text
torch.version.cuda = 12.8
torch.cuda.is_available() = True
torch.cuda.device_count() = 1
torch.cuda.get_device_name(0) = NVIDIA GeForce RTX 5060 Ti
```

The process emitted an NVML userspace/kernel mismatch warning (`595.99` userspace versus `595.84` kernel), but CUDA device visibility and model generation succeeded. This warning is retained as an environment caveat; it did not cause the replay to fall back to CPU.
