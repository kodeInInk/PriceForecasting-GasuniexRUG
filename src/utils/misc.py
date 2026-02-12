from torch.cuda import is_available


def get_device() -> str:
    """Returns 'cuda' if a GPU is available, otherwise 'cpu'."""
    return "cuda" if is_available() else "cpu"
