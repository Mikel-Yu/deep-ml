import numpy as np

class EarlyStopping:
    def __init__(self, patience: int, mode: str = 'min'):
        # TODO: store patience, mode, best (initialized to +/-inf), and a bad-step counter
        self.patience = patience
        self.mode = mode
        self.best = np.inf if mode == 'min' else -np.inf
        self.counter = 0

    def step(self, metric: float) -> bool:
        # TODO: update best/counter, return True iff should stop
        if self.mode == 'min':
            if metric < self.best:
                self.best = metric
                self.counter = 0
            else:
                self.counter += 1
        else:
            if metric > self.best:
                self.best = metric
                self.counter = 0
            else:
                self.counter +=1
        if self.counter >= self.patience:
            return True
        else:
            return False
