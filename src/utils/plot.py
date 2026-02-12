import matplotlib.pyplot as plt
from pathlib import Path
import regex


def plot_loss(log_file: Path):
    """
    Plots the loss function from a log file made by the NNTrainer class.

    Args:
        log_file (Path): path to a log file where the loss can be found in lines of text following 'Loss: {loss}'.
    """
    losses = []
    with open(log_file, "r") as file:
        lines = file.readlines()
        for line in lines:
            match = regex.search(r"Loss: ([+-]?([0-9]*[.])?[0-9]+)", line)
            if match is None:  # Log without training loss
                continue

            losses.append(float(match.group(1)))

    plt.figure()
    plt.plot(losses)
    plt.xlabel("Batch")
    plt.ylabel("Loss")
