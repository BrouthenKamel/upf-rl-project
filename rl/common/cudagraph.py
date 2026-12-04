import torch


def capture(fn, warmup: int = 3):
    """Record `fn()` (which must only touch static tensors) as a CUDA graph; returns a callable that replays
    it and returns fn's static outputs. Removes per-kernel launch overhead (~4x faster small-MLP updates).
    Optimizers must be built with capturable=True and zero_grad(set_to_none=False) used inside fn."""
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(warmup):
            fn()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = fn()

    def replay():
        graph.replay()
        return out

    return replay
