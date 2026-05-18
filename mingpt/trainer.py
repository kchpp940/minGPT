"""
Simple training loop; Boilerplate that could apply to any arbitrary neural network,
so nothing in this file really has anything to do with GPT specifically.
"""

import os
import random
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import torch
from torch.utils.data.dataloader import DataLoader
from mingpt.utils import CfgNode as CN


@dataclass
class TrainingState:
    iter_num: int = 0
    iter_time: float = 0.0
    iter_dt: float = 0.0
    loss: Optional[torch.Tensor] = None
    best_metric: Optional[float] = None
    callbacks: Dict[str, List[Callable]] = field(default_factory=lambda: defaultdict(list))
    _completed_iterations: int = 0  # 内部使用：已完成的迭代数，用于恢复时跳 batch

    def reset(self) -> None:
        self.iter_num = 0
        self.iter_time = time.time()
        self.iter_dt = 0.0
        self.loss = None
        self._completed_iterations = 0

    def reset_loss(self) -> None:
        self.loss = 0.0

    def accumulate_loss(self, loss: torch.Tensor, grad_accum_steps: int) -> None:
        self.loss += loss.detach() * grad_accum_steps

    def average_loss(self, micro_step_count: int) -> None:
        self.loss = self.loss / micro_step_count

    def advance_iteration(self) -> None:
        self.iter_num += 1
        tnow = time.time()
        self.iter_dt = tnow - self.iter_time
        self.iter_time = tnow

    def add_callback(self, onevent: str, callback: Callable) -> None:
        self.callbacks[onevent].append(callback)

    def set_callback(self, onevent: str, callback: Callable) -> None:
        self.callbacks[onevent] = [callback]

    def trigger_callbacks(self, onevent: str, trainer: Any) -> None:
        for callback in self.callbacks.get(onevent, []):
            callback(trainer)

    def update_best_metric(self, metric: float, higher_is_better: bool = True) -> bool:
        if self.best_metric is None:
            self.best_metric = metric
            return True
        if higher_is_better:
            if metric > self.best_metric:
                self.best_metric = metric
                return True
        else:
            if metric < self.best_metric:
                self.best_metric = metric
                return True
        return False

    def save_checkpoint(
        self,
        model: torch.nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        path: str = 'checkpoint.pt',
        extra: Optional[Dict] = None,
    ) -> None:
        checkpoint = {
            'model_state_dict': model.state_dict(),
            'iter_num': self.iter_num,
            'completed_iterations': self._completed_iterations,
            'best_metric': self.best_metric,
            'rng_state': {
                'torch': torch.get_rng_state(),
                'torch_cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                'numpy': np.random.get_state(),
                'python': random.getstate(),
            },
        }
        if optimizer is not None:
            checkpoint['optimizer_state_dict'] = optimizer.state_dict()
        if extra:
            checkpoint.update(extra)
        torch.save(checkpoint, path)

    def load_checkpoint(
        self,
        model: torch.nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        path: str = 'checkpoint.pt',
        restore_rng: bool = True,
    ) -> Dict:
        checkpoint = torch.load(path, map_location='cpu', weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        if optimizer is not None and 'optimizer_state_dict' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.iter_num = checkpoint.get('iter_num', 0)
        self._completed_iterations = checkpoint.get('completed_iterations', self.iter_num)
        # Ensure iter_num reflects completed count for correct callback sequence
        self.iter_num = self._completed_iterations
        self.best_metric = checkpoint.get('best_metric', None)
        if restore_rng and 'rng_state' in checkpoint:
            rng_state = checkpoint['rng_state']
            torch.set_rng_state(rng_state['torch'])
            if torch.cuda.is_available() and rng_state['torch_cuda']:
                torch.cuda.set_rng_state_all(rng_state['torch_cuda'])
            np.random.set_state(rng_state['numpy'])
            random.setstate(rng_state['python'])
        return checkpoint


class Trainer:

    @staticmethod
    def get_default_config():
        C = CN()
        # device to train on
        C.device = 'auto'
        # dataloder parameters
        C.num_workers = 4
        # optimizer parameters
        C.max_iters = None
        C.batch_size = 64
        C.learning_rate = 3e-4
        C.betas = (0.9, 0.95)
        C.weight_decay = 0.1 # only applied on matmul weights
        C.grad_norm_clip = 1.0
        C.gradient_accumulation_steps = 1
        # checkpointing
        C.resume_from = None  # path to checkpoint to resume from
        C.restore_rng = True  # whether to restore RNG state when resuming
        return C

    def __init__(self, config, model, train_dataset):
        self.config = config
        self.model = model
        self.optimizer = None
        self.train_dataset = train_dataset
        self.state = TrainingState()

        # validate gradient_accumulation_steps
        if not isinstance(config.gradient_accumulation_steps, int) or config.gradient_accumulation_steps < 1:
            raise ValueError(f"gradient_accumulation_steps must be a positive integer, got {config.gradient_accumulation_steps}")

        # determine the device we'll train on
        if config.device == 'auto':
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = config.device
        self.model = self.model.to(self.device)
        print("running on device", self.device)

    @property
    def iter_num(self):
        return self.state.iter_num

    @iter_num.setter
    def iter_num(self, value):
        self.state.iter_num = value

    @property
    def iter_time(self):
        return self.state.iter_time

    @iter_time.setter
    def iter_time(self, value):
        self.state.iter_time = value

    @property
    def iter_dt(self):
        return self.state.iter_dt

    @iter_dt.setter
    def iter_dt(self, value):
        self.state.iter_dt = value

    @property
    def loss(self):
        return self.state.loss

    @loss.setter
    def loss(self, value):
        self.state.loss = value

    @property
    def best_metric(self):
        return self.state.best_metric

    @best_metric.setter
    def best_metric(self, value):
        self.state.best_metric = value

    @property
    def callbacks(self):
        return self.state.callbacks

    def add_callback(self, onevent: str, callback):
        self.state.add_callback(onevent, callback)

    def set_callback(self, onevent: str, callback):
        self.state.set_callback(onevent, callback)

    def trigger_callbacks(self, onevent: str):
        self.state.trigger_callbacks(onevent, self)

    def save_checkpoint(self, path: str, extra: Optional[Dict] = None) -> None:
        self.state.save_checkpoint(
            model=self.model,
            optimizer=self.optimizer,
            path=path,
            extra=extra,
        )

    def load_checkpoint(self, path: str, restore_rng: bool = True) -> Dict:
        return self.state.load_checkpoint(
            model=self.model,
            optimizer=self.optimizer,
            path=path,
            restore_rng=restore_rng,
        )

    def run(self):
        model, config = self.model, self.config

        # setup the optimizer
        self.optimizer = model.configure_optimizers(config)

        # resume from checkpoint if specified
        if config.resume_from is not None:
            self.load_checkpoint(config.resume_from, restore_rng=config.restore_rng)
            print(f"resumed from checkpoint {config.resume_from} at iter {self.iter_num}")

        # setup the dataloader
        train_loader = DataLoader(
            self.train_dataset,
            sampler=torch.utils.data.RandomSampler(self.train_dataset, replacement=True, num_samples=int(1e10)),
            shuffle=False,
            pin_memory=True,
            batch_size=config.batch_size,
            num_workers=config.num_workers,
        )

        model.train()
        if config.resume_from is None:
            self.state.reset()
        data_iter = iter(train_loader)
        grad_accum_steps = config.gradient_accumulation_steps

        # skip batches if resuming to catch up to current completed_iterations
        if config.resume_from is not None and self.state._completed_iterations > 0:
            total_batches_to_skip = self.state._completed_iterations * grad_accum_steps
            print(f"skipping {total_batches_to_skip} micro-batches to catch up to completed iter {self.state._completed_iterations}")
            for _ in range(total_batches_to_skip):
                try:
                    next(data_iter)
                except StopIteration:
                    data_iter = iter(train_loader)
                    next(data_iter)

        while True:

            # reset accumulators for this iteration
            micro_step_count = 0
            self.state.reset_loss()

            # accumulate gradients over up to grad_accum_steps micro-batches
            for micro_step in range(grad_accum_steps):

                # fetch the next batch (x, y) and re-init iterator if needed
                try:
                    batch = next(data_iter)
                except StopIteration:
                    data_iter = iter(train_loader)
                    try:
                        batch = next(data_iter)
                    except StopIteration:
                        # dataset is empty, cannot proceed
                        break

                batch = [t.to(self.device) for t in batch]
                x, y = batch

                # forward the model
                logits, loss = model(x, y)

                # scale loss by gradient accumulation steps for mathematical equivalence
                # with a single large batch. Always divide by grad_accum_steps
                # regardless of actual micro_step_count to maintain correct gradient scaling.
                loss = loss / grad_accum_steps

                # backprop
                loss.backward()

                # accumulate unscaled loss for logging
                self.state.accumulate_loss(loss, grad_accum_steps)
                micro_step_count += 1

            # if no batches were processed, try to restart the iterator
            if micro_step_count == 0:
                data_iter = iter(train_loader)
                continue

            # average loss over actual micro-steps for logging
            self.state.average_loss(micro_step_count)

            # clip gradients and update parameters
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_norm_clip)
            self.optimizer.step()
            model.zero_grad(set_to_none=True)

            # mark iteration as completed internally before callback
            self.state._completed_iterations += 1
            self.trigger_callbacks('on_batch_end')
            self.state.advance_iteration()

            # termination conditions
            if config.max_iters is not None and self.state.iter_num >= config.max_iters:
                break
